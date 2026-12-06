from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from ops_agent import api
from ops_agent.agent import build_agent
from ops_agent.docs_search import DocsSearch, make_docs_tool
from tests.conftest import ScriptedChatModel


async def test_ask_endpoint_returns_answer_and_metadata(docs_search: DocsSearch) -> None:
    model = ScriptedChatModel(replies=[AIMessage(content="Καλημέρα! Πώς μπορώ να βοηθήσω;")])
    # Not using `with TestClient(...)`, so the real start-up (which needs OpenAI) is skipped.
    api.app.state.agent = await build_agent(model=model, docs_tool=make_docs_tool(docs_search))
    client = TestClient(api.app)

    response = client.post("/ask", json={"question": "Καλημέρα"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("Καλημέρα")
    assert body["grounded"] is True
    assert body["tools_used"] == []


def test_empty_question_is_rejected() -> None:
    response = TestClient(api.app).post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_root_serves_the_chat_page() -> None:
    response = TestClient(api.app).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'fetch("/ask"' in response.text
