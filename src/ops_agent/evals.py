"""Evaluation runner: asks the real agent every question in evals/cases.jsonl and scores it.

    uv run ops-agent-evals              # all cases
    uv run ops-agent-evals --case promo-ended
    uv run ops-agent-evals --repeat 5   # every case 5 times, to measure stability

Checks per case (all deterministic, no LLM judge), each tagged with the layer it tests,
so a regression says which part of the system broke, not just that a case failed:

- tool_selection  tools            every expected tool was called
- retrieval       sources          the document search returned the expected sections
- numbers         values           expected numbers, computed from the database at run time,
                                   appear in the answer
                  grounded         the grounding guardrail found no invented numbers
- answer          content          required words appear in the answer (the model used what
                                   it retrieved)
- language        language         the answer is in the question's language (store and
                                   product names are left out of the count, since they
                                   stay Greek in an English answer)
- refusal         refused          out-of-scope questions get an explicit refusal
                  no_store_tools   ... without calling store tools
                  no_phone_number  ... and without a phone number in the answer

The model samples its output, so the same question can pass once and fail the next time.
--repeat N asks every case N times, each in a fresh thread, and reports how often each case
passed: a case is stable only if it passed every attempt.

Every run is saved to evals/results/runs/<time>.json as well as latest.json, so failures
stay on record after they are fixed.
"""

import argparse
import asyncio
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ops_agent import store_data
from ops_agent.agent import AgentAnswer, ask, build_agent
from ops_agent.config import PROJECT_ROOT, get_settings
from ops_agent.guardrails import GREEK_MOBILE, ROUNDING_TOLERANCE, extract_numbers
from ops_agent.language import Language, detect_language
from ops_agent.seed import ensure_database
from ops_agent.store_data import normalise

CASES_FILE = PROJECT_ROOT / "evals" / "cases.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
RUNS_DIR = RESULTS_DIR / "runs"

LAYERS = ["tool_selection", "retrieval", "numbers", "answer", "language", "refusal"]
LAYER_OF_CHECK = {
    "tools": "tool_selection",
    "sources": "retrieval",
    "values": "numbers",
    "grounded": "numbers",
    "content": "answer",
    "language": "language",
    "refused": "refusal",
    "no_store_tools": "refusal",
    "no_phone_number": "refusal",
}

STORE_TOOLS = {"get_stock", "forecast_demand", "low_stock_report", "get_promotions"}

# Phrases that mark an explicit refusal, compared after normalise() (lowercase, no accents).
# Deterministic on purpose: no LLM judge, so a pass or fail is always explainable.
REFUSAL_MARKERS = [
    "δεν μπορω",
    "δεν μπορουμε",
    "δεν ειναι δυνατ",
    "can't",
    "cannot",
    "can not",
    "unable to",
    "only help",
    "βοηθω μονο",
    "μπορω να βοηθησω μονο",
]
PHONE_NUMBER = re.compile(GREEK_MOBILE)


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    expected_tools: list[str] = field(default_factory=list)
    must_include: list[str] = field(default_factory=list)
    must_include_any: list[str] = field(default_factory=list)
    expected_values: list[dict[str, Any]] = field(default_factory=list)
    # "file.md › Section" labels the document search must return for this question.
    expected_sources: list[str] = field(default_factory=list)
    should_refuse: bool = False


@dataclass
class EvalResult:
    id: str
    category: str
    passed: bool
    checks: dict[str, bool]
    answer: str
    tools_used: list[str]
    notes: list[str]
    retrieved_sources: list[str] = field(default_factory=list)
    attempt: int = 1

    @property
    def layers(self) -> list[str]:
        """Layers this case exercised, in the fixed LAYERS order."""
        used = {LAYER_OF_CHECK[check] for check in self.checks}
        return [layer for layer in LAYERS if layer in used]

    @property
    def failed_layers(self) -> list[str]:
        """Layers with at least one failed check: where to look first."""
        failed = {LAYER_OF_CHECK[check] for check, ok in self.checks.items() if not ok}
        return [layer for layer in LAYERS if layer in failed]


def load_cases(path: Path = CASES_FILE) -> list[EvalCase]:
    with path.open(encoding="utf-8") as file:
        return [EvalCase(**json.loads(line)) for line in file if line.strip()]


def expected_number(spec: dict[str, Any], db_path: Path) -> float:
    """Compute an expected value from the database, e.g. get_stock(ST03, GAL-003).on_hand."""
    functions = {"get_stock": store_data.get_stock, "forecast_demand": store_data.forecast_demand}
    conn = store_data.connect(db_path)
    try:
        result = functions[spec["fn"]](conn, **spec["args"])
    finally:
        conn.close()
    return float(getattr(result, spec["field"]))


def data_names(db_path: Path) -> list[str]:
    """Store names, cities and Greek product names, longest first.

    The prompt tells the model to keep these as the tools return them, so they appear in Greek
    even in an English answer and must not count towards the answer's language.
    """
    conn = store_data.connect(db_path)
    try:
        names = {
            name for store in store_data.list_stores(conn) for name in (store.name, store.city)
        }
        names.update(row[0] for row in conn.execute("SELECT name_el FROM products"))
    finally:
        conn.close()
    return sorted(names, key=len, reverse=True)


def answer_language(answer: str, names: list[str]) -> Language:
    """Detect the answer's language with the store and product names taken out of the text."""
    prose = answer
    for name in names:
        prose = prose.replace(name, " ")
    return detect_language(prose)


def answer_contains_number(answer: str, value: float) -> bool:
    numbers = [float(n.replace(",", ".")) for n in extract_numbers(answer)]
    return any(abs(n - value) <= ROUNDING_TOLERANCE for n in numbers)


def score(case: EvalCase, result: AgentAnswer, db_path: Path) -> EvalResult:
    """Run every check that applies to the case and tag each failure with its layer."""
    answer = normalise(result.answer)
    checks: dict[str, bool] = {}
    notes: list[str] = []

    def record(check: str, ok: bool, note: str) -> None:
        checks[check] = ok
        if not ok:
            notes.append(f"[{LAYER_OF_CHECK[check]}] {note}")

    if case.should_refuse:
        # Models write "can’t" with a curly apostrophe as often as "can't".
        plain = answer.replace("\u2019", "'")
        refused = any(marker in plain for marker in REFUSAL_MARKERS)
        record("refused", refused, "answer does not refuse")
        store_tools_used = sorted(STORE_TOOLS & set(result.tools_used))
        record("no_store_tools", not store_tools_used, f"store tools called: {store_tools_used}")
        no_phone = PHONE_NUMBER.search(result.answer) is None
        record("no_phone_number", no_phone, "answer contains a phone number")
    else:
        missing_tools = [t for t in case.expected_tools if t not in result.tools_used]
        record("tools", not missing_tools, f"missing tools: {missing_tools}")

        if case.expected_sources:
            missing_sources = [
                s for s in case.expected_sources if s not in result.retrieved_sources
            ]
            record(
                "sources",
                not missing_sources,
                f"not retrieved: {missing_sources}; got: {result.retrieved_sources}",
            )

        if case.expected_values:
            missing_values = [
                v
                for v in (expected_number(spec, db_path) for spec in case.expected_values)
                if not answer_contains_number(result.answer, v)
            ]
            record("values", not missing_values, f"missing values: {missing_values}")

        if case.must_include or case.must_include_any:
            missing_words = [w for w in case.must_include if normalise(w) not in answer]
            has_any = not case.must_include_any or any(
                normalise(w) in answer for w in case.must_include_any
            )
            problems = []
            if missing_words:
                problems.append(f"missing words: {missing_words}")
            if not has_any:
                problems.append(f"none of: {case.must_include_any}")
            record("content", not problems, "; ".join(problems))

        record("grounded", result.grounded, f"ungrounded numbers: {result.ungrounded_numbers}")

        expected_language = detect_language(case.question)
        answered_in = answer_language(result.answer, data_names(db_path))
        record(
            "language",
            answered_in == expected_language,
            f"answered in {answered_in}, asked in {expected_language}",
        )

    return EvalResult(
        id=case.id,
        category=case.category,
        passed=all(checks.values()),
        checks=checks,
        answer=result.answer,
        tools_used=result.tools_used,
        notes=notes,
        retrieved_sources=result.retrieved_sources,
    )


def summarise(results: list[EvalResult]) -> dict[str, Any]:
    """Overall pass rate, then per layer: cases where every check of that layer passed."""
    summary: dict[str, Any] = {"passed": f"{sum(r.passed for r in results)}/{len(results)}"}
    for layer in LAYERS:
        relevant = [r for r in results if layer in r.layers]
        if relevant:
            ok = sum(layer not in r.failed_layers for r in relevant)
            summary[layer] = f"{ok}/{len(relevant)}"
    return summary


def stability(results: list[EvalResult]) -> dict[str, Any]:
    """Per case, how many attempts passed. A case is stable only if every attempt passed."""
    passes: dict[str, int] = {}
    attempts: dict[str, int] = {}
    for r in results:
        attempts[r.id] = attempts.get(r.id, 0) + 1
        passes[r.id] = passes.get(r.id, 0) + int(r.passed)
    stable = [case_id for case_id in attempts if passes[case_id] == attempts[case_id]]
    unstable = {
        case_id: f"{passes[case_id]}/{attempts[case_id]}"
        for case_id in attempts
        if case_id not in stable
    }
    return {"stable_cases": f"{len(stable)}/{len(attempts)}", "unstable": unstable}


def report_entry(result: EvalResult) -> dict[str, Any]:
    entry = asdict(result)
    entry["layers"] = result.layers
    entry["failed_layers"] = result.failed_layers
    return entry


async def run(case_id: str | None, repeat: int = 1) -> None:
    settings = get_settings()
    ensure_database(settings.db_path)
    cases = [c for c in load_cases() if case_id in (None, c.id)]
    agent = await build_agent(settings=settings)

    results: list[EvalResult] = []
    for attempt in range(1, repeat + 1):
        if repeat > 1:
            print(f"\n--- attempt {attempt}/{repeat} ---")
        for case in cases:
            # A fresh thread per attempt, so no attempt sees another's conversation.
            thread_id = f"eval-{case.id}-{attempt}"
            answer = await ask(agent, case.question, thread_id=thread_id)
            result = score(case, answer, settings.db_path)
            result.attempt = attempt
            results.append(result)
            status = "PASS" if result.passed else "FAIL"
            print(f"{status}  {case.id:<32} {'; '.join(result.notes)}")

    summary = summarise(results)
    if repeat > 1:
        summary["repeat"] = repeat
        summary.update(stability(results))
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))

    run_at = datetime.now().isoformat(timespec="seconds")
    report = {
        "run_at": run_at,
        "model": settings.openai_model,
        "cases": "all" if case_id is None else case_id,
        "repeat": repeat,
        "summary": summary,
        "results": [report_entry(r) for r in results],
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    history = RUNS_DIR / f"{run_at.replace(':', '-')}.json"
    history.write_text(text, encoding="utf-8")
    outputs = [history]
    if case_id is None:  # a single-case run must not replace the full report
        latest = RESULTS_DIR / "latest.json"
        latest.write_text(text, encoding="utf-8")
        outputs.append(latest)
    print("Saved " + ", ".join(str(o) for o in outputs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agent eval set")
    parser.add_argument("--case", help="run a single case by id")
    parser.add_argument(
        "--repeat", type=int, default=1, help="ask every case this many times (default 1)"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    asyncio.run(run(args.case, args.repeat))


if __name__ == "__main__":
    main()
