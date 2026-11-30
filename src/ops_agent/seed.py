"""Builds the demo SQLite database for a fictional Greek supermarket chain, "ΦρέσκοΜάρκετ".

All data is invented. It is generated from a fixed random seed and a fixed date
(DATA_AS_OF), so every run produces exactly the same numbers. That matters for evals:
an expected answer of "142 units" must stay 142 units.
"""

import random
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from ops_agent.config import DATA_AS_OF

SEED = 42
HISTORY_DAYS = 28


@dataclass(frozen=True)
class StoreSeed:
    store_id: str
    name: str
    city: str
    size_factor: float  # bigger stores sell more


@dataclass(frozen=True)
class ProductSeed:
    sku: str
    name_el: str
    name_en: str
    category: str
    unit: str
    shelf_life_days: int
    price_eur: float
    base_daily_units: int  # typical units sold per day in a store with size_factor 1.0


STORES: list[StoreSeed] = [
    StoreSeed("ST01", "ΦρέσκοΜάρκετ Περιστέρι", "Περιστέρι", 1.3),
    StoreSeed("ST02", "ΦρέσκοΜάρκετ Χαλάνδρι", "Χαλάνδρι", 1.0),
    StoreSeed("ST03", "ΦρέσκοΜάρκετ Πειραιάς", "Πειραιάς", 1.1),
    StoreSeed("ST04", "ΦρέσκοΜάρκετ Καλαμαριά", "Θεσσαλονίκη", 0.8),
]

# fmt: off
PRODUCTS: list[ProductSeed] = [
    ProductSeed("GAL-001", "Φρέσκο γάλα πλήρες 1L", "Fresh whole milk 1L", "Γαλακτοκομικά", "τεμ.", 5, 1.69, 60),
    ProductSeed("GAL-002", "Γιαούρτι στραγγιστό 2% 1kg", "Strained yoghurt 2% 1kg", "Γαλακτοκομικά", "τεμ.", 21, 4.20, 25),
    ProductSeed("GAL-003", "Φέτα ΠΟΠ 400g", "Feta PDO 400g", "Γαλακτοκομικά", "τεμ.", 60, 5.90, 30),
    ProductSeed("GAL-004", "Κεφαλοτύρι 300g", "Kefalotyri cheese 300g", "Γαλακτοκομικά", "τεμ.", 90, 4.80, 8),
    ProductSeed("FRL-001", "Ντομάτες", "Tomatoes", "Φρούτα & Λαχανικά", "κιλό", 7, 2.10, 45),
    ProductSeed("FRL-002", "Αγγούρια", "Cucumbers", "Φρούτα & Λαχανικά", "τεμ.", 7, 0.60, 35),
    ProductSeed("FRL-003", "Πορτοκάλια Αργολίδας", "Argolida oranges", "Φρούτα & Λαχανικά", "κιλό", 14, 1.30, 40),
    ProductSeed("FRL-004", "Μήλα Ζαγοράς ΠΟΠ", "Zagora PDO apples", "Φρούτα & Λαχανικά", "κιλό", 30, 2.40, 20),
    ProductSeed("ART-001", "Χωριάτικο ψωμί 800g", "Village bread 800g", "Αρτοποιία", "τεμ.", 2, 1.80, 50),
    ProductSeed("ART-002", "Κουλούρι Θεσσαλονίκης", "Thessaloniki sesame bread ring", "Αρτοποιία", "τεμ.", 1, 0.50, 70),
    ProductSeed("KRE-001", "Κιμάς μοσχαρίσιος 500g", "Minced beef 500g", "Κρέας", "τεμ.", 3, 6.50, 18),
    ProductSeed("KRE-002", "Φιλέτο κοτόπουλο 1kg", "Chicken fillet 1kg", "Κρέας", "τεμ.", 4, 8.90, 22),
    ProductSeed("NTO-001", "Ελαιόλαδο έξτρα παρθένο 1L", "Extra virgin olive oil 1L", "Είδη ντουλαπιού", "τεμ.", 540, 9.80, 15),
    ProductSeed("NTO-002", "Μακαρόνια Νο10 500g", "Spaghetti No10 500g", "Είδη ντουλαπιού", "τεμ.", 720, 1.10, 30),
    ProductSeed("NTO-003", "Φασόλια γίγαντες 500g", "Giant beans 500g", "Είδη ντουλαπιού", "τεμ.", 365, 3.40, 9),
    ProductSeed("NTO-004", "Μέλι θυμαρίσιο 450g", "Thyme honey 450g", "Είδη ντουλαπιού", "τεμ.", 730, 7.50, 6),
    ProductSeed("KAT-001", "Σπανακόπιτα κατεψυγμένη 850g", "Frozen spinach pie 850g", "Κατεψυγμένα", "τεμ.", 180, 5.20, 10),
    ProductSeed("KAT-002", "Αρακάς κατεψυγμένος 1kg", "Frozen peas 1kg", "Κατεψυγμένα", "τεμ.", 365, 2.90, 8),
    ProductSeed("POT-001", "Νερό 1,5L εξάδα", "Still water 6 x 1.5L", "Ποτά", "εξάδα", 365, 2.70, 40),
    ProductSeed("POT-002", "Ελληνικός καφές 194g", "Greek coffee 194g", "Ποτά", "τεμ.", 365, 3.30, 12),
]
# fmt: on

# Monday=0 ... Sunday=6. Stores are closed on Sundays, so Sunday sales are zero.
WEEKDAY_FACTOR: dict[int, float] = {0: 0.90, 1: 0.85, 2: 0.95, 3: 1.00, 4: 1.25, 5: 1.45, 6: 0.0}

# (promo_id, sku, store_id or None for all stores, discount %, start, end, description)
# fmt: off
PROMOTIONS: list[tuple[str, str, str | None, int, date, date, str]] = [
    ("P-101", "GAL-003", None, 20, date(2026, 11, 25), date(2026, 12, 8), "Φέτα ΠΟΠ -20% σε όλα τα καταστήματα"),
    ("P-102", "NTO-001", "ST01", 15, date(2026, 11, 30), date(2026, 12, 13), "Ελαιόλαδο -15% μόνο στο Περιστέρι"),
    ("P-103", "FRL-003", None, 25, date(2026, 12, 1), date(2026, 12, 7), "Πορτοκάλια -25% εβδομάδα εσπεριδοειδών"),
    ("P-104", "KAT-001", "ST03", 50, date(2026, 11, 16), date(2026, 11, 29), "Σπανακόπιτα 1+1 στον Πειραιά"),
]
# fmt: on

SCHEMA = """
CREATE TABLE stores (
    store_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL
);
CREATE TABLE products (
    sku TEXT PRIMARY KEY,
    name_el TEXT NOT NULL,
    name_en TEXT NOT NULL,
    category TEXT NOT NULL,
    unit TEXT NOT NULL,
    shelf_life_days INTEGER NOT NULL,
    price_eur REAL NOT NULL
);
CREATE TABLE stock (
    store_id TEXT NOT NULL REFERENCES stores(store_id),
    sku TEXT NOT NULL REFERENCES products(sku),
    on_hand INTEGER NOT NULL,
    reorder_point INTEGER NOT NULL,
    PRIMARY KEY (store_id, sku)
);
CREATE TABLE daily_sales (
    store_id TEXT NOT NULL REFERENCES stores(store_id),
    sku TEXT NOT NULL REFERENCES products(sku),
    sale_date TEXT NOT NULL,
    units INTEGER NOT NULL,
    PRIMARY KEY (store_id, sku, sale_date)
);
CREATE TABLE promotions (
    promo_id TEXT PRIMARY KEY,
    sku TEXT NOT NULL REFERENCES products(sku),
    store_id TEXT REFERENCES stores(store_id),
    discount_pct INTEGER NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    description_el TEXT NOT NULL
);
"""


def build_database(db_path: Path) -> None:
    """Create (or recreate) the demo database at db_path."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    rng = random.Random(SEED)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT INTO stores VALUES (?, ?, ?)",
            [(s.store_id, s.name, s.city) for s in STORES],
        )
        conn.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (p.sku, p.name_el, p.name_en, p.category, p.unit, p.shelf_life_days, p.price_eur)
                for p in PRODUCTS
            ],
        )

        first_day = DATA_AS_OF - timedelta(days=HISTORY_DAYS)
        for store in STORES:
            for product in PRODUCTS:
                expected_daily = product.base_daily_units * store.size_factor
                for offset in range(HISTORY_DAYS):
                    day = first_day + timedelta(days=offset)
                    noise = rng.uniform(0.8, 1.2)
                    units = round(expected_daily * WEEKDAY_FACTOR[day.weekday()] * noise)
                    conn.execute(
                        "INSERT INTO daily_sales VALUES (?, ?, ?, ?)",
                        (store.store_id, product.sku, day.isoformat(), units),
                    )
                # Stock covers somewhere between ~2 and ~11 days of sales, so some items run low.
                on_hand = round(expected_daily * rng.uniform(2.0, 11.0))
                reorder_point = round(expected_daily * 2)
                conn.execute(
                    "INSERT INTO stock VALUES (?, ?, ?, ?)",
                    (store.store_id, product.sku, on_hand, reorder_point),
                )

        conn.executemany(
            "INSERT INTO promotions VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (pid, sku, store_id, pct, start.isoformat(), end.isoformat(), desc)
                for pid, sku, store_id, pct, start, end, desc in PROMOTIONS
            ],
        )


def ensure_database(db_path: Path) -> None:
    """Build the database only if it does not exist yet."""
    if not db_path.exists():
        build_database(db_path)
