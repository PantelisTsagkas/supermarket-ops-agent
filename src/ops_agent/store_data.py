"""Read-only queries over the store database.

These are plain Python functions with no AI in them. The MCP server exposes them as
tools, and the tests call them directly. Keeping the business logic here (and not
inside the MCP layer) means it can be tested without starting any server.
"""

import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from ops_agent.config import DATA_AS_OF

FORECAST_WEEKS = 4  # how many past weeks the forecast averages over


@dataclass(frozen=True)
class Store:
    store_id: str
    name: str
    city: str


@dataclass(frozen=True)
class Product:
    sku: str
    name_el: str
    name_en: str
    category: str
    unit: str
    shelf_life_days: int
    price_eur: float


@dataclass(frozen=True)
class StockLevel:
    store_id: str
    store_name: str
    sku: str
    product_name: str
    on_hand: int
    reorder_point: int
    below_reorder_point: bool


@dataclass(frozen=True)
class DailyForecast:
    day: str
    weekday: str
    units: float


@dataclass(frozen=True)
class Forecast:
    store_id: str
    sku: str
    product_name: str
    method: str
    # Echoed in the output so "the next 7 days" in an answer is grounded by the tool,
    # not by the number the user typed.
    horizon_days: int
    days: list[DailyForecast]
    total_units: float


@dataclass(frozen=True)
class LowStockItem:
    sku: str
    product_name: str
    on_hand: int
    forecast_units: float
    shortfall_units: float
    days_of_cover: float
    horizon_days: int


@dataclass(frozen=True)
class Promotion:
    promo_id: str
    sku: str
    product_name: str
    store_scope: str
    discount_pct: int
    start_date: str
    end_date: str
    description_el: str


GREEK_WEEKDAYS = ["Δευτέρα", "Τρίτη", "Τετάρτη", "Πέμπτη", "Παρασκευή", "Σάββατο", "Κυριακή"]


def normalise(text: str) -> str:
    """Lowercase and strip Greek accents, so 'Φέτα', 'φετα' and 'ΦΈΤΑ' all match."""
    decomposed = unicodedata.normalize("NFD", text)
    without_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return without_accents.casefold().strip()


def connect(db_path: Path) -> sqlite3.Connection:
    # Open read-only: the agent must never be able to change store data.
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def list_stores(conn: sqlite3.Connection) -> list[Store]:
    rows = conn.execute("SELECT store_id, name, city FROM stores ORDER BY store_id").fetchall()
    return [Store(**dict(row)) for row in rows]


def list_products(conn: sqlite3.Connection) -> list[Product]:
    rows = conn.execute("SELECT * FROM products ORDER BY category, name_el").fetchall()
    return [Product(**dict(row)) for row in rows]


def resolve_store(conn: sqlite3.Connection, store: str) -> Store:
    """Find a store by ID ('ST01'), name or city ('Περιστέρι'). Latin spellings don't match."""
    wanted = normalise(store)
    stores = list_stores(conn)
    for candidate in stores:
        if wanted in {
            normalise(candidate.store_id),
            normalise(candidate.name),
            normalise(candidate.city),
        }:
            return candidate
    for candidate in stores:
        if wanted and (wanted in normalise(candidate.name) or wanted in normalise(candidate.city)):
            return candidate
    known = ", ".join(f"{s.store_id} ({s.city})" for s in stores)
    raise ValueError(f"Unknown store '{store}'. Known stores: {known}")


def get_product(conn: sqlite3.Connection, sku: str) -> Product:
    row = conn.execute("SELECT * FROM products WHERE sku = ?", (sku.strip().upper(),)).fetchone()
    if row is None:
        raise ValueError(f"Unknown SKU '{sku}'. Use search_products to find the right SKU.")
    return Product(**dict(row))


def search_products(conn: sqlite3.Connection, query: str, limit: int = 5) -> list[Product]:
    """Match the query against Greek name, English name, category and SKU."""
    wanted = normalise(query)
    if not wanted:
        return []
    rows = conn.execute("SELECT * FROM products ORDER BY sku").fetchall()
    matches: list[Product] = []
    for row in rows:
        product = Product(**dict(row))
        haystack = " ".join(
            normalise(value)
            for value in (product.sku, product.name_el, product.name_en, product.category)
        )
        if all(word in haystack for word in wanted.split()):
            matches.append(product)
    return matches[:limit]


def get_stock(conn: sqlite3.Connection, store: str, sku: str) -> StockLevel:
    resolved = resolve_store(conn, store)
    product = get_product(conn, sku)
    row = conn.execute(
        "SELECT on_hand, reorder_point FROM stock WHERE store_id = ? AND sku = ?",
        (resolved.store_id, product.sku),
    ).fetchone()
    return StockLevel(
        store_id=resolved.store_id,
        store_name=resolved.name,
        sku=product.sku,
        product_name=product.name_el,
        on_hand=row["on_hand"],
        reorder_point=row["reorder_point"],
        below_reorder_point=row["on_hand"] < row["reorder_point"],
    )


def forecast_demand(
    conn: sqlite3.Connection, store: str, sku: str, days: int = 7, start: date = DATA_AS_OF
) -> Forecast:
    """Seasonal-average baseline: each future day = mean of the same weekday over the last 4 weeks.

    Deliberately simple and explainable. A trained model (e.g. LightGBM on M5-style
    features) could replace this function without changing the tool interface.
    """
    if not 1 <= days <= 14:
        raise ValueError("days must be between 1 and 14")
    resolved = resolve_store(conn, store)
    product = get_product(conn, sku)

    history_start = start - timedelta(weeks=FORECAST_WEEKS)
    rows = conn.execute(
        """
        SELECT sale_date, units FROM daily_sales
        WHERE store_id = ? AND sku = ? AND sale_date >= ? AND sale_date < ?
        """,
        (resolved.store_id, product.sku, history_start.isoformat(), start.isoformat()),
    ).fetchall()

    units_by_weekday: dict[int, list[int]] = {weekday: [] for weekday in range(7)}
    for row in rows:
        units_by_weekday[date.fromisoformat(row["sale_date"]).weekday()].append(row["units"])

    daily: list[DailyForecast] = []
    for offset in range(days):
        day = start + timedelta(days=offset)
        history = units_by_weekday[day.weekday()]
        mean_units = round(sum(history) / len(history), 1) if history else 0.0
        daily.append(DailyForecast(day.isoformat(), GREEK_WEEKDAYS[day.weekday()], mean_units))

    return Forecast(
        store_id=resolved.store_id,
        sku=product.sku,
        product_name=product.name_el,
        method=f"same-weekday average over the last {FORECAST_WEEKS} weeks",
        horizon_days=days,
        days=daily,
        total_units=round(sum(d.units for d in daily), 1),
    )


def low_stock_report(conn: sqlite3.Connection, store: str, days: int = 7) -> list[LowStockItem]:
    """Products whose stock will not cover the forecast demand over the next `days` days."""
    resolved = resolve_store(conn, store)
    skus = [row["sku"] for row in conn.execute("SELECT sku FROM products ORDER BY sku")]
    items: list[LowStockItem] = []
    for sku in skus:
        stock = get_stock(conn, resolved.store_id, sku)
        forecast = forecast_demand(conn, resolved.store_id, sku, days=days)
        if stock.on_hand < forecast.total_units:
            average_daily = forecast.total_units / days
            items.append(
                LowStockItem(
                    sku=sku,
                    product_name=stock.product_name,
                    on_hand=stock.on_hand,
                    forecast_units=forecast.total_units,
                    shortfall_units=round(forecast.total_units - stock.on_hand, 1),
                    days_of_cover=round(stock.on_hand / average_daily, 1),
                    horizon_days=days,
                )
            )
    return sorted(items, key=lambda item: item.days_of_cover)


def get_promotions(
    conn: sqlite3.Connection, store: str | None = None, on_date: date = DATA_AS_OF
) -> list[Promotion]:
    """Promotions active on `on_date`, for one store (including chain-wide ones) or all stores."""
    params: list[str] = [on_date.isoformat(), on_date.isoformat()]
    store_filter = ""
    if store:
        resolved = resolve_store(conn, store)
        store_filter = "AND (pr.store_id IS NULL OR pr.store_id = ?)"
        params.append(resolved.store_id)
    rows = conn.execute(
        f"""
        SELECT pr.*, p.name_el AS product_name
        FROM promotions pr JOIN products p ON p.sku = pr.sku
        WHERE pr.start_date <= ? AND pr.end_date >= ? {store_filter}
        ORDER BY pr.promo_id
        """,
        params,
    ).fetchall()
    return [
        Promotion(
            promo_id=row["promo_id"],
            sku=row["sku"],
            product_name=row["product_name"],
            store_scope=row["store_id"] or "όλα τα καταστήματα",
            discount_pct=row["discount_pct"],
            start_date=row["start_date"],
            end_date=row["end_date"],
            description_el=row["description_el"],
        )
        for row in rows
    ]
