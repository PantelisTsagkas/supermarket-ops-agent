"""MCP server that exposes the store database as tools.

This plays the role of "the company's internal systems". Any MCP client (our LangChain
agent, Claude Desktop, an IDE) can connect to it and use the same tools.

Run on its own with:  uv run ops-agent-mcp
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date
from typing import Any

from mcp.server.fastmcp import FastMCP

from ops_agent import store_data
from ops_agent.config import DATA_AS_OF, get_settings
from ops_agent.seed import ensure_database

mcp = FastMCP("supermarket-store-data")


@contextmanager
def _conn() -> Iterator[sqlite3.Connection]:
    """Open a read-only connection for one tool call and always close it afterwards."""
    settings = get_settings()
    ensure_database(settings.db_path)
    conn = store_data.connect(settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


@mcp.tool()
def list_stores() -> list[dict[str, Any]]:
    """List all stores with their store ID, name and city."""
    with _conn() as conn:
        return [asdict(s) for s in store_data.list_stores(conn)]


@mcp.tool()
def search_products(query: str) -> list[dict[str, Any]]:
    """Find products and their SKU codes by Greek or English name or category.

    Always use this first when the user names a product, to get the correct SKU.
    Example queries: "φέτα", "milk", "γαλακτοκομικά".
    """
    with _conn() as conn:
        return [asdict(p) for p in store_data.search_products(conn, query)]


@mcp.tool()
def get_stock(store: str, sku: str) -> dict[str, Any]:
    """Current units on hand and reorder point for one product in one store.

    store: store ID (e.g. "ST01") or store city/name (e.g. "Περιστέρι").
    sku: product SKU from search_products (e.g. "GAL-003").
    """
    with _conn() as conn:
        return asdict(store_data.get_stock(conn, store, sku))


@mcp.tool()
def forecast_demand(store: str, sku: str, days: int = 7) -> dict[str, Any]:
    """Forecast units sold per day for one product in one store, starting today (1-14 days).

    Stores are closed on Sundays, so Sunday forecasts are 0.
    """
    with _conn() as conn:
        return asdict(store_data.forecast_demand(conn, store, sku, days=days))


@mcp.tool()
def low_stock_report(store: str, days: int = 7) -> list[dict[str, Any]]:
    """Products in a store whose current stock will NOT cover forecast demand for the next `days`.

    Sorted by days of cover, most urgent first. Use for "what will run out", "what should I
    reorder" style questions.
    """
    with _conn() as conn:
        return [asdict(item) for item in store_data.low_stock_report(conn, store, days=days)]


@mcp.tool()
def get_promotions(store: str | None = None, on_date: str | None = None) -> list[dict[str, Any]]:
    """Promotions active on a date (YYYY-MM-DD, default today), for one store or the whole chain.

    When a store is given, chain-wide promotions are included as well.
    """
    day = date.fromisoformat(on_date) if on_date else DATA_AS_OF
    with _conn() as conn:
        return [asdict(p) for p in store_data.get_promotions(conn, store, on_date=day)]


@mcp.tool()
def today() -> str:
    """Today's date in the store system (YYYY-MM-DD) and the weekday."""
    return f"{DATA_AS_OF.isoformat()} ({store_data.GREEK_WEEKDAYS[DATA_AS_OF.weekday()]})"


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
