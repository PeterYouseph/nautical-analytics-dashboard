"""Integration tests for schema summary, SQL warehouse loader, and batch pipeline."""

import json
import sqlite3
from pathlib import Path

import pandas as pd

from src.data_loader import build_schema_summary, load_raw_tables
from src.database import load_tables_to_sql
from src.pipeline import run_pipeline


def test_sql_warehouse_loader_writes_tables(tmp_path: Path):
    db_file = tmp_path / "warehouse.db"
    tables = {
        "orders": pd.DataFrame({"id": [1, 2], "total": [100.0, 250.0]}),
        "products": pd.DataFrame({"id": [1], "name": ["Anchor"]}),
    }
    counts = load_tables_to_sql(f"sqlite:///{db_file}", tables)
    assert counts == {"orders": 2, "products": 1}

    with sqlite3.connect(db_file) as conn:
        order_rows = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    assert order_rows == 2


def test_data_loader_and_schema_summary(tmp_path: Path):
    pd.DataFrame({"id": [1], "customer_id": [1], "total": [10.0], "placed_at": ["2025-01-01"]}).to_csv(
        tmp_path / "orders.csv", index=False
    )
    pd.DataFrame({"id": [1], "order_id": [1], "product_variant_id": [1], "quantity": [1], "line_total": [10.0]}).to_csv(
        tmp_path / "order_items.csv", index=False
    )
    pd.DataFrame({"id": [1], "name": ["Compass"], "category_id": [1]}).to_csv(
        tmp_path / "products.csv", index=False
    )
    pd.DataFrame({"id": [1], "product_id": [1]}).to_csv(tmp_path / "product_variants.csv", index=False)
    pd.DataFrame({"id": [1], "name": ["Nav"]}).to_csv(tmp_path / "categories.csv", index=False)
    pd.DataFrame({"id": [1], "legal_name": ["Client A"], "person_type": ["PF"]}).to_csv(
        tmp_path / "customers.csv", index=False
    )

    loaded = load_raw_tables(tmp_path)
    assert len(loaded) == 6
    schema = build_schema_summary(loaded)
    assert int(schema["rows"].sum()) == 6


def test_end_to_end_pipeline_on_real_dataset(tmp_path: Path):
    summary = run_pipeline(outputs_dir=tmp_path)
    assert summary["schema"]["total_tables"] == 24
    assert summary["kpis"]["total_orders"] > 40000
    assert (tmp_path / "executive_report.json").exists()
    assert (tmp_path / "forecast_benchmarks.csv").exists()
    assert (tmp_path / "elite_customers.csv").exists()

    parsed = json.loads((tmp_path / "executive_report.json").read_text(encoding="utf-8"))
    assert parsed["forecast"]["product_id"] == 74
