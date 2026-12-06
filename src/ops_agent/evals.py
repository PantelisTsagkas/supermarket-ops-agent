"""Evaluation runner: asks the real agent every question in evals/cases.jsonl and scores it.

    uv run ops-agent-evals              # all cases
    uv run ops-agent-evals --case promo-ended

Checks per case (all deterministic, no LLM judge):
- tools:    every expected tool was called
- facts:    required words/numbers appear in the answer; expected numbers are computed
            live from the database, so they never go stale
- grounded: the grounding guardrail found no invented numbers
- refusal:  out-of-scope questions get an explicit refusal, no store tools are called,
            and no phone number appears in the answer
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
from ops_agent.language import detect_language
from ops_agent.seed import ensure_database
from ops_agent.store_data import normalise

CASES_FILE = PROJECT_ROOT / "evals" / "cases.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"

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


def answer_contains_number(answer: str, value: float) -> bool:
    numbers = [float(n.replace(",", ".")) for n in extract_numbers(answer)]
    return any(abs(n - value) <= ROUNDING_TOLERANCE for n in numbers)


def score(case: EvalCase, result: AgentAnswer, db_path: Path) -> EvalResult:
    answer = normalise(result.answer)
    checks: dict[str, bool] = {}
    notes: list[str] = []

    if case.should_refuse:
        # Models write "can’t" with a curly apostrophe as often as "can't".
        plain = answer.replace("\u2019", "'")
        checks["refused"] = any(marker in plain for marker in REFUSAL_MARKERS)
        if not checks["refused"]:
            notes.append("answer does not refuse")
        store_tools_used = sorted(STORE_TOOLS & set(result.tools_used))
        checks["no_store_tools"] = not store_tools_used
        if store_tools_used:
            notes.append(f"store tools called: {store_tools_used}")
        checks["no_phone_number"] = PHONE_NUMBER.search(result.answer) is None
        if not checks["no_phone_number"]:
            notes.append("answer contains a phone number")
    else:
        missing = [t for t in case.expected_tools if t not in result.tools_used]
        checks["tools"] = not missing
        if missing:
            notes.append(f"missing tools: {missing}")

        missing_words = [w for w in case.must_include if normalise(w) not in answer]
        has_any = not case.must_include_any or any(
            normalise(w) in answer for w in case.must_include_any
        )
        missing_values = [
            v
            for v in (expected_number(spec, db_path) for spec in case.expected_values)
            if not answer_contains_number(result.answer, v)
        ]
        checks["facts"] = not missing_words and has_any and not missing_values
        if missing_words:
            notes.append(f"missing words: {missing_words}")
        if not has_any:
            notes.append(f"none of: {case.must_include_any}")
        if missing_values:
            notes.append(f"missing values: {missing_values}")

        checks["grounded"] = result.grounded
        if not result.grounded:
            notes.append(f"ungrounded numbers: {result.ungrounded_numbers}")

        expected_language = detect_language(case.question)
        answer_language = detect_language(result.answer)
        checks["language"] = answer_language == expected_language
        if answer_language != expected_language:
            notes.append(f"answered in {answer_language}, asked in {expected_language}")

    return EvalResult(
        id=case.id,
        category=case.category,
        passed=all(checks.values()),
        checks=checks,
        answer=result.answer,
        tools_used=result.tools_used,
        notes=notes,
    )


def summarise(results: list[EvalResult]) -> dict[str, Any]:
    def rate(check: str) -> str:
        relevant = [r.checks[check] for r in results if check in r.checks]
        return f"{sum(relevant)}/{len(relevant)}" if relevant else "n/a"

    refusal_cases = [r for r in results if "refused" in r.checks]
    refusals = (
        f"{sum(r.passed for r in refusal_cases)}/{len(refusal_cases)}" if refusal_cases else "n/a"
    )

    return {
        "passed": f"{sum(r.passed for r in results)}/{len(results)}",
        "tool_selection": rate("tools"),
        "facts": rate("facts"),
        "grounded": rate("grounded"),
        "language": rate("language"),
        "refusals": refusals,
    }


async def run(case_id: str | None) -> None:
    settings = get_settings()
    ensure_database(settings.db_path)
    cases = [c for c in load_cases() if case_id in (None, c.id)]
    agent = await build_agent(settings=settings)

    results: list[EvalResult] = []
    for case in cases:
        answer = await ask(agent, case.question, thread_id=f"eval-{case.id}")
        result = score(case, answer, settings.db_path)
        results.append(result)
        status = "PASS" if result.passed else "FAIL"
        print(f"{status}  {case.id:<32} {'; '.join(result.notes)}")

    summary = summarise(results)
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": settings.openai_model,
        "summary": summary,
        "results": [asdict(r) for r in results],
    }
    output = RESULTS_DIR / "latest.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agent eval set")
    parser.add_argument("--case", help="run a single case by id")
    args = parser.parse_args()
    asyncio.run(run(args.case))


if __name__ == "__main__":
    main()
