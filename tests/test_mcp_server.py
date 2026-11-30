"""Talk to the real MCP server over stdio, like any MCP client would."""

from langchain_mcp_adapters.client import MultiServerMCPClient

from ops_agent.agent import mcp_client

EXPECTED_TOOLS = {
    "list_stores",
    "search_products",
    "get_stock",
    "forecast_demand",
    "low_stock_report",
    "get_promotions",
    "today",
}


async def test_server_exposes_all_store_tools() -> None:
    client: MultiServerMCPClient = mcp_client()
    tools = await client.get_tools()
    assert {t.name for t in tools} == EXPECTED_TOOLS
    assert all(t.description for t in tools)


async def test_tool_call_returns_data_and_errors_are_readable() -> None:
    tools = {t.name: t for t in await mcp_client().get_tools()}

    stock = await tools["get_stock"].ainvoke({"store": "ST02", "sku": "GAL-001"})
    assert "on_hand" in str(stock)

    error = await tools["get_stock"].ainvoke({"store": "Λάρισα", "sku": "GAL-001"})
    assert "Unknown store" in str(error)
