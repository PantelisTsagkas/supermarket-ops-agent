"""REST API around the agent:  uv run uvicorn ops_agent.api:app --reload"""

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from ops_agent import store_data
from ops_agent.agent import ask, build_agent
from ops_agent.config import get_settings
from ops_agent.rate_limit import RateLimiter
from ops_agent.seed import ensure_database

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str = Field(default="default", max_length=100)


class AskResponse(BaseModel):
    answer: str
    tools_used: list[str]
    grounded: bool
    ungrounded_numbers: list[str]
    numbers_from_question: list[str]


class CatalogStore(BaseModel):
    store_id: str
    name: str
    city: str


class CatalogProduct(BaseModel):
    sku: str
    name_el: str
    name_en: str
    category: str


class Catalog(BaseModel):
    stores: list[CatalogStore]
    products: list[CatalogProduct]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Build the agent once at start-up, not on every request.
    app.state.agent = await build_agent(checkpointer=InMemorySaver())
    yield


app = FastAPI(title="Supermarket Ops Agent", lifespan=lifespan)
_settings = get_settings()
app.state.limiter = RateLimiter(
    per_client_per_hour=_settings.rate_limit_per_hour,
    daily_total=_settings.daily_question_limit,
)

LIMIT_MESSAGES = {
    "client": (
        "Έφτασες το όριο ερωτήσεων για αυτή την ώρα. Δοκίμασε ξανά αργότερα. "
        "(Hourly question limit reached for this demo, please try again later.)"
    ),
    "daily": (
        "Η demo έφτασε το ημερήσιο όριο ερωτήσεων. Δοκίμασε ξανά αύριο. "
        "(This demo has reached its daily question limit, please try again tomorrow.)"
    ),
}


def client_id(headers: Mapping[str, str], host: str | None) -> str:
    """Identify the visitor. Behind a proxy (Hugging Face, Fly) the real IP is forwarded.

    The header can be spoofed, which only weakens the per-client limit; the daily total
    still caps the cost.
    """
    forwarded = headers.get("x-forwarded-for", "")
    first = forwarded.split(",")[0].strip()
    return first or host or "unknown"


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """The chat UI: one static page that calls /ask."""
    return FileResponse(INDEX_PAGE)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/catalog", response_model=Catalog)
async def catalog() -> Catalog:
    """Stores and products in the demo database, for the UI's pickers.

    A plain read-only query, no model call, so it is not rate limited.
    """
    db_path = get_settings().db_path
    ensure_database(db_path)
    conn = store_data.connect(db_path)
    try:
        stores = store_data.list_stores(conn)
        products = store_data.list_products(conn)
    finally:
        conn.close()
    return Catalog(
        stores=[CatalogStore(store_id=s.store_id, name=s.name, city=s.city) for s in stores],
        products=[
            CatalogProduct(sku=p.sku, name_el=p.name_el, name_en=p.name_en, category=p.category)
            for p in products
        ],
    )


@app.post("/ask", response_model=AskResponse)
async def ask_endpoint(body: AskRequest, request: Request) -> AskResponse:
    host = request.client.host if request.client else None
    decision = app.state.limiter.check(client_id(request.headers, host))
    if not decision.allowed and decision.reason is not None:
        raise HTTPException(
            status_code=429,
            detail=LIMIT_MESSAGES[decision.reason],
            headers={"Retry-After": str(decision.retry_after_seconds)},
        )
    try:
        result = await ask(app.state.agent, body.question, thread_id=body.thread_id)
    except Exception as error:  # surface a clean 502 instead of a stack trace
        raise HTTPException(
            status_code=502, detail=f"Agent error: {type(error).__name__}"
        ) from error
    return AskResponse(
        answer=result.answer,
        tools_used=result.tools_used,
        grounded=result.grounded,
        ungrounded_numbers=result.ungrounded_numbers,
        numbers_from_question=result.numbers_from_question,
    )
