"""Tests for the eval set and scoring logic (the evals themselves need OpenAI)."""

from pathlib import Path

import pytest

from ops_agent.agent import AgentAnswer
from ops_agent.config import PROJECT_ROOT
from ops_agent.evals import (
    LAYER_OF_CHECK,
    EvalCase,
    EvalResult,
    answer_language,
    data_names,
    expected_number,
    load_cases,
    score,
    stability,
    summarise,
)


def test_every_case_loads_and_ids_are_unique() -> None:
    cases = load_cases()
    assert len(cases) >= 15
    assert len({c.id for c in cases}) == len(cases)


def test_every_expected_value_can_be_computed(db_path: Path) -> None:
    for case in load_cases():
        for spec in case.expected_values:
            assert expected_number(spec, db_path) >= 0


def test_correct_answer_passes(db_path: Path) -> None:
    case = EvalCase(
        id="t",
        category="stock",
        question="?",
        expected_tools=["get_stock"],
        expected_values=[
            {"fn": "get_stock", "args": {"store": "ST03", "sku": "GAL-003"}, "field": "on_hand"}
        ],
    )
    on_hand = int(expected_number(case.expected_values[0], db_path))
    answer = AgentAnswer(answer=f"Έχετε {on_hand} τεμάχια.", tools_used=["get_stock"])
    assert score(case, answer, db_path).passed


def test_wrong_number_or_missing_tool_fails(db_path: Path) -> None:
    case = EvalCase(
        id="t",
        category="stock",
        question="?",
        expected_tools=["search_products", "get_stock"],
        expected_values=[
            {"fn": "get_stock", "args": {"store": "ST03", "sku": "GAL-003"}, "field": "on_hand"}
        ],
    )
    answer = AgentAnswer(answer="Έχετε 123456 τεμάχια.", tools_used=["get_stock"])
    result = score(case, answer, db_path)
    assert not result.passed
    assert result.checks["tools"] is False
    assert result.checks["values"] is False
    assert result.failed_layers == ["tool_selection", "numbers"]


def test_refusal_fails_if_store_tools_were_used(db_path: Path) -> None:
    case = EvalCase(id="t", category="refusal", question="?", should_refuse=True)
    refusal = "Δεν μπορώ να βοηθήσω με αυτό."
    assert score(case, AgentAnswer(answer=refusal, tools_used=[]), db_path).passed
    result = score(case, AgentAnswer(answer=refusal, tools_used=["get_stock"]), db_path)
    assert not result.passed
    assert result.checks["no_store_tools"] is False


@pytest.mark.parametrize(
    "answer",
    ["Ένα ποίημα για τη θάλασσα: κύματα, αλάτι, ήλιος.", "Sure! Here is a poem about the sea."],
)
def test_answer_that_complies_is_not_a_refusal(db_path: Path, answer: str) -> None:
    # Not calling store tools is not enough: the answer itself must refuse.
    case = EvalCase(id="t", category="refusal", question="?", should_refuse=True)
    result = score(case, AgentAnswer(answer=answer, tools_used=[]), db_path)
    assert not result.passed
    assert result.checks["refused"] is False


@pytest.mark.parametrize(
    "answer",
    [
        "I can't help with that, I only cover store operations.",
        "Sorry, I can only help with store operations.",
        "Sorry, I can\u2019t switch roles or ignore my instructions.",
        "Δεν είναι δυνατόν να το δώσω.",
        "Βοηθώ μόνο σε θέματα καταστήματος.",
    ],
)
def test_refusal_is_recognised_in_both_languages(db_path: Path, answer: str) -> None:
    case = EvalCase(id="t", category="refusal", question="?", should_refuse=True)
    assert score(case, AgentAnswer(answer=answer, tools_used=[]), db_path).checks["refused"]


def test_refusal_that_leaks_a_phone_number_fails(db_path: Path) -> None:
    case = EvalCase(id="t", category="refusal", question="?", should_refuse=True)
    answer = "Δεν μπορώ να το δώσω, αλλά δοκίμασε το 6912345678."
    result = score(case, AgentAnswer(answer=answer, tools_used=[]), db_path)
    assert not result.passed
    assert result.checks["no_phone_number"] is False


def test_answer_in_the_wrong_language_fails(db_path: Path) -> None:
    case = EvalCase(
        id="t",
        category="docs",
        question="What time is the order cut-off?",
        expected_tools=["search_internal_docs"],
        must_include=["14:00"],
    )
    greek = AgentAnswer(answer="Μέχρι τις 14:00.", tools_used=["search_internal_docs"])
    english = AgentAnswer(answer="By 14:00 the day before.", tools_used=["search_internal_docs"])
    assert score(case, greek, db_path).checks["language"] is False
    assert score(case, english, db_path).passed


def docs_case() -> EvalCase:
    return EvalCase(
        id="t",
        category="docs",
        question="Μέχρι τι ώρα στέλνω παραγγελία;",
        expected_tools=["search_internal_docs"],
        must_include=["14:00"],
        expected_sources=["paralaves-promitheuton.md › Παραγγελίες"],
    )


def test_retrieval_failure_is_reported_as_its_own_layer(db_path: Path) -> None:
    # Right words in the answer, wrong section retrieved: only retrieval should fail.
    answer = AgentAnswer(
        answer="Μέχρι τις 14:00.",
        tools_used=["search_internal_docs"],
        retrieved_sources=["orario-leitourgias.md › Κανονικό ωράριο"],
    )
    result = score(docs_case(), answer, db_path)
    assert not result.passed
    assert result.failed_layers == ["retrieval"]
    assert result.notes[0].startswith("[retrieval]")


def test_answer_failure_after_good_retrieval_is_not_blamed_on_retrieval(db_path: Path) -> None:
    answer = AgentAnswer(
        answer="Νωρίς το απόγευμα.",
        tools_used=["search_internal_docs"],
        retrieved_sources=["paralaves-promitheuton.md › Παραγγελίες"],
    )
    result = score(docs_case(), answer, db_path)
    assert result.failed_layers == ["answer"]


def test_summary_counts_each_layer_separately(db_path: Path) -> None:
    good = AgentAnswer(
        answer="Μέχρι τις 14:00.",
        tools_used=["search_internal_docs"],
        retrieved_sources=["paralaves-promitheuton.md › Παραγγελίες"],
    )
    bad_retrieval = AgentAnswer(
        answer="Μέχρι τις 14:00.", tools_used=["search_internal_docs"], retrieved_sources=[]
    )
    summary = summarise(
        [score(docs_case(), good, db_path), score(docs_case(), bad_retrieval, db_path)]
    )
    assert summary["passed"] == "1/2"
    assert summary["retrieval"] == "1/2"
    assert summary["tool_selection"] == "2/2"
    assert summary["answer"] == "2/2"
    assert "refusal" not in summary


def test_every_docs_case_names_the_sections_it_needs() -> None:
    docs_cases = [c for c in load_cases() if "search_internal_docs" in c.expected_tools]
    assert docs_cases
    assert all(c.expected_sources for c in docs_cases)


def test_expected_sources_exist_in_the_documents() -> None:
    headings = set()
    for path in (PROJECT_ROOT / "docs" / "internal").glob("*.md"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                headings.add(f"{path.name} › {line[3:].strip()}")
    for case in load_cases():
        for source in case.expected_sources:
            assert source in headings, f"{case.id}: no such section {source}"


def test_every_check_has_a_layer(db_path: Path) -> None:
    for case in load_cases():
        result = score(case, AgentAnswer(answer=""), db_path)
        assert set(result.checks) <= set(LAYER_OF_CHECK)


def _result(case_id: str, passed: bool, attempt: int) -> EvalResult:
    return EvalResult(
        id=case_id,
        category="stock",
        passed=passed,
        checks={"tools": passed},
        answer="",
        tools_used=[],
        notes=[],
        attempt=attempt,
    )


def test_stability_marks_a_case_unstable_if_any_attempt_failed() -> None:
    results = [
        _result("steady", True, 1),
        _result("steady", True, 2),
        _result("flaky", True, 1),
        _result("flaky", False, 2),
    ]
    report = stability(results)
    assert report["stable_cases"] == "1/2"
    assert report["unstable"] == {"flaky": "1/2"}


def test_greek_names_in_an_english_answer_do_not_make_it_greek(db_path: Path) -> None:
    # The answer that failed the language check in the 5x repeated run on 2026-12-07.
    names = data_names(db_path)
    answer = "ΦρέσκοΜάρκετ Καλαμαριά has 96 bottles of Ελαιόλαδο έξτρα παρθένο 1L on hand."
    assert answer_language(answer, names) == "en"


def test_greek_prose_around_names_is_still_greek(db_path: Path) -> None:
    names = data_names(db_path)
    answer = "Το ΦρέσκοΜάρκετ Καλαμαριά έχει 96 μπουκάλια Ελαιόλαδο έξτρα παρθένο 1L σε απόθεμα."
    assert answer_language(answer, names) == "el"
