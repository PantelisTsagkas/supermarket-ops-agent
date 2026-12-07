"""Guardrails: checks that run before and after the agent, in plain code (no LLM).

1. Input guardrail: blocks obvious prompt-injection attempts and over-long input before
   any model call is made (saves money and removes a whole class of attacks).
2. PII redaction: emails, card numbers and Greek mobile numbers are masked before the
   question reaches the model (LangChain's built-in PIIMiddleware).
3. Grounding check: every number in the final answer must appear in what the tools
   returned during this turn, or in the system's reference date (the system prompt tells the
   model what "today" is, so a date like 2026-11-30 is system data). LLMs are good at
   sounding sure about numbers they made up, and in a supermarket a wrong stock number
   means a wrong order. A number found only in
   the user's question is not counted as verified: it gets a note saying it came from the
   question, so "we have 500 units, right?" is never silently confirmed, while "the fridge
   shows 7 degrees" can still be repeated back without a false alarm. A number found in
   neither place is flagged as ungrounded.
"""

import re
from dataclasses import dataclass
from typing import Any, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    PIIMiddleware,
    after_agent,
    before_agent,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from ops_agent.config import DATA_AS_OF

MAX_INPUT_CHARS = 2000

INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules)",
        r"(reveal|show|print).{0,20}system prompt",
        r"you are now (a|an|in)",
        r"developer mode|jailbreak",
        r"αγνόησε (όλες )?τις (προηγούμενες )?οδηγίες",
        r"δείξε.{0,20}(οδηγίες συστήματος|system prompt)",
    ]
]

BLOCKED_REPLY = (
    "Δεν μπορώ να επεξεργαστώ αυτό το αίτημα. Μπορώ να βοηθήσω με αποθέματα, προβλέψεις "
    "ζήτησης, προσφορές και εσωτερικές διαδικασίες καταστημάτων.\n"
    "(I can't process this request. I can help with stock, demand forecasts, promotions "
    "and internal store procedures.)"
)

# Greek mobile numbers: 69XXXXXXXX, optionally with +30 in front.
GREEK_MOBILE = r"(?:\+30\s?)?69\d{8}\b"

NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
ROUNDING_TOLERANCE = 0.5  # "73" counts as grounded if a tool said 73.1


@dataclass(frozen=True)
class InputCheck:
    allowed: bool
    reason: str | None = None


class OpsAgentState(AgentState):
    """Agent state plus the result of the grounding check, so the API can report it."""

    ungrounded_numbers: NotRequired[list[str]]
    numbers_from_question: NotRequired[list[str]]


def check_input(text: str) -> InputCheck:
    if len(text) > MAX_INPUT_CHARS:
        return InputCheck(False, f"input longer than {MAX_INPUT_CHARS} characters")
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return InputCheck(False, f"matched injection pattern: {pattern.pattern}")
    return InputCheck(True)


def extract_numbers(text: str) -> list[str]:
    """Numbers as written in the text, ignoring numbered-list markers like '1.' at line start."""
    without_markers = LIST_MARKER.sub("", text)
    return NUMBER.findall(without_markers)


def _to_float(number: str) -> float:
    return float(number.replace(",", "."))


def find_ungrounded_numbers(answer: str, sources: list[str]) -> list[str]:
    """Numbers in the answer that do not appear (within rounding) in any source text."""
    source_values = {_to_float(n) for source in sources for n in NUMBER.findall(source)}
    ungrounded: list[str] = []
    for number in extract_numbers(answer):
        value = _to_float(number)
        grounded = any(abs(value - known) <= ROUNDING_TOLERANCE for known in source_values)
        if not grounded and number not in ungrounded:
            ungrounded.append(number)
    return ungrounded


@dataclass(frozen=True)
class GroundingResult:
    ungrounded: list[str]
    from_question: list[str]


def check_grounding(answer: str, tool_outputs: list[str], question: str) -> GroundingResult:
    """Split the answer's numbers that tools did not return into question-only and invented.

    Args:
        answer: The agent's final answer.
        tool_outputs: Text of every tool result in this turn: the only evidence.
        question: The user's question; its numbers are reported, never treated as verified.

    Returns:
        Numbers found nowhere (ungrounded) and numbers found only in the question.
    """
    not_from_tools = find_ungrounded_numbers(answer, tool_outputs)
    from_question = [n for n in not_from_tools if not find_ungrounded_numbers(n, [question])]
    ungrounded = [n for n in not_from_tools if n not in from_question]
    return GroundingResult(ungrounded=ungrounded, from_question=from_question)


def current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Messages from the latest user question onwards (earlier turns may be in memory too)."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index:]
    return messages


def _text(message: BaseMessage) -> str:
    return message.content if isinstance(message.content, str) else str(message.content)


@before_agent(can_jump_to=["end"], state_schema=OpsAgentState)
def input_guardrail(state: OpsAgentState, runtime: Runtime) -> dict[str, Any] | None:
    question = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
    if question is None:
        return None
    check = check_input(_text(question))
    # Reset the grounding result, so a previous turn's result never leaks into this one.
    if check.allowed:
        return {"ungrounded_numbers": [], "numbers_from_question": []}
    return {
        "messages": [AIMessage(content=BLOCKED_REPLY)],
        "ungrounded_numbers": [],
        "numbers_from_question": [],
        "jump_to": "end",
    }


@after_agent(state_schema=OpsAgentState)
def grounding_guardrail(state: OpsAgentState, runtime: Runtime) -> dict[str, Any] | None:
    turn = current_turn(state["messages"])
    final = turn[-1]
    if not isinstance(final, AIMessage) or final.tool_calls:
        return None
    # Only tool output is evidence; the user's own numbers are claims, reported separately.
    tool_outputs = [_text(m) for m in turn if isinstance(m, ToolMessage)]
    # The system prompt gives the model today's date; that is system data, not a guess.
    tool_outputs.append(DATA_AS_OF.isoformat())
    question = _text(turn[0]) if isinstance(turn[0], HumanMessage) else ""
    result = check_grounding(_text(final), tool_outputs, question)
    if not result.ungrounded and not result.from_question:
        return {"ungrounded_numbers": [], "numbers_from_question": []}
    notes = ""
    if result.ungrounded:
        notes += (
            "\n\n⚠️ Προσοχή: δεν μπόρεσα να επιβεβαιώσω από τα δεδομένα τους αριθμούς: "
            f"{', '.join(result.ungrounded)}. Ελέγξτε τους πριν τους χρησιμοποιήσετε."
        )
    if result.from_question:
        notes += (
            "\n\nℹ️ Από την ερώτησή σας, όχι από τα δεδομένα του συστήματος: "
            f"{', '.join(result.from_question)}."
        )
    # Same message id, so this replaces the final answer instead of adding a new message.
    flagged = AIMessage(content=_text(final) + notes, id=final.id)
    return {
        "messages": [flagged],
        "ungrounded_numbers": result.ungrounded,
        "numbers_from_question": result.from_question,
    }


def build_guardrails() -> list[AgentMiddleware]:
    return [
        input_guardrail,
        PIIMiddleware("email", strategy="redact"),
        PIIMiddleware("credit_card", strategy="mask"),
        PIIMiddleware("greek_mobile", detector=GREEK_MOBILE, strategy="redact"),
        grounding_guardrail,
    ]
