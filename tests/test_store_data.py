import sqlite3
from datetime import date

import pytest

from ops_agent import store_data
from ops_agent.store_data import normalise


def test_normalise_ignores_accents_and_case() -> None:
    assert normalise("ΦΈΤΑ") == normalise("φετα") == normalise("Φέτα")


@pytest.mark.parametrize("query", ["ST01", "Περιστέρι", "περιστερι", "ΦρέσκοΜάρκετ Περιστέρι"])
def test_resolve_store_accepts_id_city_or_name(conn: sqlite3.Connection, query: str) -> None:
    assert store_data.resolve_store(conn, query).store_id == "ST01"


def test_unknown_store_error_lists_known_stores(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="Known stores: ST01"):
        store_data.resolve_store(conn, "Λάρισα")


def test_search_products_matches_greek_and_english(conn: sqlite3.Connection) -> None:
    assert [p.sku for p in store_data.search_products(conn, "φετα")] == ["GAL-003"]
    assert [p.sku for p in store_data.search_products(conn, "olive oil")] == ["NTO-001"]
    assert len(store_data.search_products(conn, "γαλακτοκομικα")) == 4


def test_unknown_sku_points_to_search(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="search_products"):
        store_data.get_stock(conn, "ST01", "XXX-999")


def test_forecast_is_zero_on_sundays_and_totals_add_up(conn: sqlite3.Connection) -> None:
    forecast = store_data.forecast_demand(conn, "ST01", "GAL-001", days=7)
    assert len(forecast.days) == 7
    assert forecast.horizon_days == 7
    sunday = next(d for d in forecast.days if d.weekday == "Κυριακή")
    assert sunday.units == 0.0
    assert forecast.total_units == pytest.approx(sum(d.units for d in forecast.days), abs=0.1)


def test_forecast_rejects_out_of_range_days(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="between 1 and 14"):
        store_data.forecast_demand(conn, "ST01", "GAL-001", days=30)


def test_low_stock_report_only_lists_items_that_run_out(conn: sqlite3.Connection) -> None:
    report = store_data.low_stock_report(conn, "ST01", days=7)
    assert report, "the seeded data should contain low-stock items"
    for item in report:
        assert item.on_hand < item.forecast_units
        assert item.horizon_days == 7
    assert [i.days_of_cover for i in report] == sorted(i.days_of_cover for i in report)


def test_promotions_respect_dates_and_store_scope(conn: sqlite3.Connection) -> None:
    peristeri = {p.promo_id for p in store_data.get_promotions(conn, "ST01")}
    assert peristeri == {"P-101", "P-102"}  # chain-wide feta + Peristeri-only olive oil

    piraeus = {p.promo_id for p in store_data.get_promotions(conn, "ST03")}
    assert "P-104" not in piraeus  # ended yesterday

    tomorrow = {p.promo_id for p in store_data.get_promotions(conn, on_date=date(2026, 12, 1))}
    assert "P-103" in tomorrow  # oranges start tomorrow


def test_database_is_opened_read_only(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM stock")
