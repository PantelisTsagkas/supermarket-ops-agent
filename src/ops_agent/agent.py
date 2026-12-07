"""The LangChain agent: one model, two kinds of tools, guardrails around it.

    question ──► input guardrail ──► model ──► tools ──► model ──► grounding check ──► answer
                                       ▲          │
                                       └──────────┘  (loop until the model stops calling tools)

Tools come from two places:
- the MCP server (store data: stock, forecasts, promotions), loaded over the MCP protocol
- the LlamaIndex document search (internal procedures), a normal LangChain tool
"""

import os
import sys
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.base import BaseCheckpointSaver

from ops_agent.config import DATA_AS_OF, Settings, get_settings
from ops_agent.docs_search import (
    DocsSearch,
    load_or_build_index,
    make_docs_tool,
    parse_source_labels,
)
from ops_agent.guardrails import OpsAgentState, build_guardrails, current_turn
from ops_agent.language import build_language_middleware

SYSTEM_PROMPT = f"""You are the operations assistant for store managers of ΦρέσκοΜάρκετ,
a Greek supermarket chain. Today is {DATA_AS_OF.isoformat()}.

How to work:
- Answer in the same language as the question (usually Greek).
- For stock, sales forecasts, promotions and stores, ALWAYS use the store tools. When the
  user names a product, call search_products first to get its SKU.
- For procedures and policies (returns, fridge temperatures, deliveries, expiry discounts,
  opening hours), ALWAYS use search_internal_docs and cite the [file › section] label.
- Every number in your answer must come from a tool result. Do not do your own arithmetic
  beyond rounding; the tools already return totals and shortfalls.
- If the tools do not have the answer, say so plainly. Never guess.
- Only help with store operations. Politely refuse anything else (general knowledge,
  writing unrelated content, personal data about customers or staff).
- Keep answers short and practical: a store manager reads them on the shop floor.
"""


@dataclass(frozen=True)
class AgentAnswer:
    answer: str
    tools_used: list[str] = field(default_factory=list)
    ungrounded_numbers: list[str] = field(default_factory=list)
    numbers_from_question: list[str] = field(default_factory=list)
    # "file › section" labels the document search returned this turn, for retrieval evals.
    retrieved_sources: list[str] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        return not self.ungrounded_numbers


def mcp_client() -> MultiServerMCPClient:
    """Connect to our MCP server, started as a subprocess that talks over stdin/stdout."""
    return MultiServerMCPClient(
        {
            "store": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "ops_agent.mcp_server"],
                # Pass our environment through, so OPS_DB_PATH etc. reach the server.
                "env": dict(os.environ),
            }
        }
    )


def default_model(settings: Settings) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=settings.openai_model)


async def build_agent(
    model: BaseChatModel | None = None,
    docs_tool: BaseTool | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    settings: Settings | None = None,
) -> Any:
    """Assemble the agent. Arguments are injectable so tests can swap in fakes."""
    settings = settings or get_settings()
    store_tools = await mcp_client().get_tools()
    if docs_tool is None:
        docs_tool = make_docs_tool(DocsSearch(load_or_build_index(settings)))

    return create_agent(
        model=model or default_model(settings),
        tools=[*store_tools, docs_tool],
        system_prompt=SYSTEM_PROMPT,
        state_schema=OpsAgentState,
        middleware=[
            *build_guardrails(),
            *build_language_middleware(),
            ModelCallLimitMiddleware(run_limit=settings.max_model_calls),
            ToolCallLimitMiddleware(run_limit=settings.max_tool_calls),
        ],
        checkpointer=checkpointer,
    )


def summarise_turn(state: dict[str, Any]) -> AgentAnswer:
    messages: list[BaseMessage] = state["messages"]
    turn = current_turn(messages)
    final = turn[-1]
    answer = final.content if isinstance(final, AIMessage) else ""
    tools_used = [m.name for m in turn if isinstance(m, ToolMessage) and m.name]
    retrieved_sources: list[str] = []
    for message in turn:
        if isinstance(message, ToolMessage) and message.name == "search_internal_docs":
            for label in parse_source_labels(str(message.content)):
                if label not in retrieved_sources:
                    retrieved_sources.append(label)
    return AgentAnswer(
        answer=answer if isinstance(answer, str) else str(answer),
        tools_used=tools_used,
        ungrounded_numbers=list(state.get("ungrounded_numbers", [])),
        numbers_from_question=list(state.get("numbers_from_question", [])),
        retrieved_sources=retrieved_sources,
    )


async def ask(agent: Any, question: str, thread_id: str = "default") -> AgentAnswer:
    state = await agent.ainvoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return summarise_turn(state)
