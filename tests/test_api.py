from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from ops_agent import api
from ops_agent.agent import build_agent
from ops_agent.docs_search import DocsSearch, make_docs_tool
from ops_agent.rate_limit import RateLimiter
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
    assert body["numbers_from_question"] == []
    assert body["tools_used"] == []


def test_empty_question_is_rejected() -> None:
    response = TestClient(api.app).post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_root_serves_the_chat_page() -> None:
    response = TestClient(api.app).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'fetch("/ask"' in response.text


def test_catalog_lists_every_store_and_product() -> None:
    response = TestClient(api.app).get("/catalog")
    assert response.status_code == 200
    body = response.json()
    assert len(body["stores"]) == 4
    assert len(body["products"]) == 20
    assert {"store_id": "ST04", "name": "ΦρέσκοΜάρκετ Καλαμαριά", "city": "Θεσσαλονίκη"} in body[
        "stores"
    ]
    olive_oil = next(p for p in body["products"] if p["sku"] == "NTO-001")
    assert olive_oil["name_el"] == "Ελαιόλαδο έξτρα παρθένο 1L"


def test_chat_page_loads_the_catalog() -> None:
    assert 'fetch("/catalog")' in TestClient(api.app).get("/").text


def test_rate_limited_requests_get_429_with_retry_after() -> None:
    previous = api.app.state.limiter
    api.app.state.limiter = RateLimiter(per_client_per_hour=0, daily_total=1)
    api.app.state.limiter.check("someone-else")  # uses up the whole daily budget
    try:
        response = TestClient(api.app).post("/ask", json={"question": "Καλημέρα"})
    finally:
        api.app.state.limiter = previous
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) > 0
    assert "limit" in response.json()["detail"].lower()


def test_client_id_prefers_forwarded_for() -> None:
    assert api.client_id({"x-forwarded-for": "9.9.9.9, 10.0.0.1"}, "10.0.0.1") == "9.9.9.9"
    assert api.client_id({}, "127.0.0.1") == "127.0.0.1"
