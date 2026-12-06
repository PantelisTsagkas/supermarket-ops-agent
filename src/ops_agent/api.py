"""REST API around the agent:  uv run uvicorn ops_agent.api:app --reload"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from ops_agent.agent import ask, build_agent

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str = Field(default="default", max_length=100)


class AskResponse(BaseModel):
    answer: str
    tools_used: list[str]
    grounded: bool
    ungrounded_numbers: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Build the agent once at start-up, not on every request.
    app.state.agent = await build_agent(checkpointer=InMemorySaver())
    yield


app = FastAPI(title="Supermarket Ops Agent", lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """The chat UI: one static page that calls /ask."""
    return FileResponse(INDEX_PAGE)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask_endpoint(request: AskRequest) -> AskResponse:
    try:
        result = await ask(app.state.agent, request.question, thread_id=request.thread_id)
    except Exception as error:  # surface a clean 502 instead of a stack trace
        raise HTTPException(
            status_code=502, detail=f"Agent error: {type(error).__name__}"
        ) from error
    return AskResponse(
        answer=result.answer,
        tools_used=result.tools_used,
        grounded=result.grounded,
        ungrounded_numbers=result.ungrounded_numbers,
    )
