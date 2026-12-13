"""Tests for sparse recommender scalability, selective loading, and Parquet ingestion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import export_parquet_tables, load_raw_tables
from src.recommender import ProductRecommender


def test_sparse_recommender_prunes_edges_and_scales_to_large_catalog():
    rng = np.random.default_rng(42)
    n_products = 600
    n_customers = 1500
    n_orders = 4000

    orders = pd.DataFrame(
        {
            "id": np.arange(1, n_orders + 1),
            "customer_id": rng.integers(1, n_customers + 1, size=n_orders),
        }
    )
    n_items = 12000
    order_items = pd.DataFrame(
        {
            "order_id": rng.integers(1, n_orders + 1, size=n_items),
            "product_variant_id": rng.integers(1, n_products + 1, size=n_items),
            "quantity": rng.integers(1, 5, size=n_items),
        }
    )
    product_variants = pd.DataFrame(
        {"id": np.arange(1, n_products + 1), "product_id": np.arange(1, n_products + 1)}
    )
    products = pd.DataFrame(
        {
            "id": np.arange(1, n_products + 1),
            "name": [f"Product {i}" for i in range(1, n_products + 1)],
            "category_id": rng.integers(1, 15, size=n_products),
        }
    )

    rec = ProductRecommender.fit(
        orders,
        order_items,
        product_variants,
        products,
        top_k_per_item=20,
    )

    assert rec.product_count == n_products
    # Dense matrix would store 600 * 600 = 360,000 entries; top-K pruning caps it at <= 600 * 20
    assert rec.stored_edges <= n_products * 20
    sample = rec.recommend(1, top_n=5)
    assert len(sample) == 5
    assert 1 not in sample["similar_product_id"].tolist()


def test_selective_table_loading_and_parquet_fast_path(tmp_path: Path):
    subset = load_raw_tables(tables_to_load=["orders", "products"])
    assert set(subset.keys()) == {"orders", "products"}
    assert pd.api.types.is_datetime64_any_dtype(subset["orders"]["placed_at"])

    pq_dir = tmp_path / "parquet"
    written = export_parquet_tables(subset, pq_dir)
    assert len(written) == 2

    # Load solely from Parquet without reading CSVs
    loaded_pq = load_raw_tables(
        data_dir=tmp_path / "nonexistent_csv_dir",
        tables_to_load=["orders", "products"],
        parquet_dir=pq_dir,
    )
    assert len(loaded_pq["orders"]) == len(subset["orders"])
    assert len(loaded_pq["products"]) == len(subset["products"])
