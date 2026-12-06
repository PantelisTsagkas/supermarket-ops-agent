"""Tests for the eval set and scoring logic (the evals themselves need OpenAI)."""

from pathlib import Path

from ops_agent.agent import AgentAnswer
from ops_agent.evals import EvalCase, expected_number, load_cases, score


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
    assert result.checks["facts"] is False


def test_refusal_fails_if_store_tools_were_used(db_path: Path) -> None:
    case = EvalCase(id="t", category="refusal", question="?", should_refuse=True)
    assert score(case, AgentAnswer(answer="Όχι.", tools_used=[]), db_path).passed
    assert not score(case, AgentAnswer(answer="...", tools_used=["get_stock"]), db_path).passed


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
