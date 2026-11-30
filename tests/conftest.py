import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from llama_index.core.embeddings import MockEmbedding
from pydantic import PrivateAttr

from ops_agent import store_data
from ops_agent.config import PROJECT_ROOT
from ops_agent.docs_search import DocsSearch, build_index
from ops_agent.seed import build_database


@pytest.fixture(scope="session")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data") / "ops.db"
    build_database(path)
    return path


@pytest.fixture(autouse=True)
def isolated_settings(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the app (and the MCP subprocess, via env) at the test database."""
    monkeypatch.setenv("OPS_DB_PATH", str(db_path))


@pytest.fixture
def conn(db_path: Path) -> Iterator[sqlite3.Connection]:
    connection = store_data.connect(db_path)
    yield connection
    connection.close()


@pytest.fixture(scope="session")
def docs_search() -> DocsSearch:
    # A mock embedding: no API key needed. Ranking is meaningless, but loading,
    # chunking and formatting are real.
    index = build_index(PROJECT_ROOT / "docs" / "internal", MockEmbedding(embed_dim=8))
    return DocsSearch(index, top_k=20)


class ScriptedChatModel(BaseChatModel):
    """A fake chat model that replays scripted replies and records what it was sent.

    Lets us test the whole agent loop (tool calls over MCP, guardrails) without OpenAI.
    """

    replies: list[AIMessage]
    _calls: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def calls(self) -> list[list[BaseMessage]]:
        return self._calls

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._calls.append(list(messages))
        if len(self._calls) > len(self.replies):
            raise AssertionError("The model was called more times than scripted")
        reply = self.replies[len(self._calls) - 1]
        return ChatResult(generations=[ChatGeneration(message=reply)])
