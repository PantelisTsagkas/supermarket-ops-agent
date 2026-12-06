"""Answer in the language of the question, enforced in code.

The system prompt alone asked for this, and the model still answered English questions in
Greek (the rest of its context is Greek). So we detect the question's language with a plain
letter count and add an explicit instruction to the system prompt on every model call.
"""

from typing import Literal

from langchain.agents.middleware import AgentMiddleware, ModelRequest, dynamic_prompt
from langchain_core.messages import HumanMessage

type Language = Literal["el", "en"]

LANGUAGE_NAMES: dict[Language, str] = {"el": "Greek", "en": "English"}


def _is_greek_letter(char: str) -> bool:
    # Greek and Coptic block plus Greek Extended (accented capitals and polytonic forms).
    return "Ͱ" <= char <= "Ͽ" or "ἀ" <= char <= "῿"


def detect_language(text: str) -> Language:
    """Return "en" if the text has more Latin than Greek letters, otherwise "el".

    Args:
        text: The user's question.

    Returns:
        The language code. Greek is the default, as the chain's working language.
    """
    greek = 0
    latin = 0
    for char in text:
        if _is_greek_letter(char):
            greek += 1
        elif char.isascii() and char.isalpha():
            latin += 1
    return "en" if latin > greek else "el"


def answer_language_instruction(language: Language) -> str:
    name = LANGUAGE_NAMES[language]
    return (
        f"The user's latest question is in {name}. Answer in {name}, even though the tool "
        "results and documents are in Greek. Keep product names as the tools return them."
    )


@dynamic_prompt
def answer_in_question_language(request: ModelRequest) -> str:
    """Append the language instruction to the agent's system prompt for this model call."""
    base = request.system_message.content if request.system_message else ""
    question = next(
        (m for m in reversed(request.state["messages"]) if isinstance(m, HumanMessage)), None
    )
    if question is None or not isinstance(base, str):
        return base if isinstance(base, str) else ""
    language = detect_language(str(question.content))
    return f"{base}\n{answer_language_instruction(language)}"


def build_language_middleware() -> list[AgentMiddleware]:
    return [answer_in_question_language]
