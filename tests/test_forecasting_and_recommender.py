"""Unit tests for multi-model forecasting and item-item product recommender."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting import forecast_product_demand
from src.recommender import ProductRecommender


def _synthetic_time_series_tables(n_months: int = 36):
    dates = pd.date_range("2023-01-15", periods=n_months, freq="MS")
    orders = pd.DataFrame(
        {
            "id": range(1, n_months + 1),
            "customer_id": [(i % 5) + 1 for i in range(n_months)],
            "total": [1000.0] * n_months,
            "placed_at": dates,
        }
    )
    # Clear seasonal pattern: base 20 + 8*sin(month)
    quantities = [int(round(20 + 8 * np.sin(2 * np.pi * d.month / 12.0))) for d in dates]
    order_items = pd.DataFrame(
        {
            "id": range(1, n_months + 1),
            "order_id": range(1, n_months + 1),
            "product_variant_id": [10] * n_months,
            "quantity": quantities,
            "line_total": [q * 50.0 for q in quantities],
        }
    )
    product_variants = pd.DataFrame({"id": [10], "product_id": [74]})
    products = pd.DataFrame({"id": [74], "name": ["Bússola de Bordo 702"], "category_id": [1]})
    return orders, order_items, product_variants, products


def test_forecast_benchmarks_and_horizon():
    orders, order_items, product_variants, products = _synthetic_time_series_tables(36)
    res = forecast_product_demand(
        orders,
        order_items,
        product_variants,
        products,
        product_id=74,
        horizon=3,
        holdout_months=6,
    )
    assert res.product_id == 74
    assert res.product_name == "Bússola de Bordo 702"
    assert len(res.benchmarks) == 4
    assert res.best_model == res.benchmarks.iloc[0]["model"]
    assert len(res.forecast) == 3
    assert (res.forecast["predicted_units"] >= 0).all()
    assert (res.forecast["lower_80"] <= res.forecast["upper_80"]).all()
    # Seasonal naive should achieve near-zero MAE on a pure periodic signal
    assert res.benchmarks.iloc[0]["mae"] < 2.0


def test_product_recommender_excludes_self_and_ranks_correctly():
    orders = pd.DataFrame({"id": [1, 2, 3, 4], "customer_id": [1, 2, 3, 4]})
    # Products 1 and 2 are bought by customers 1 & 2; Product 3 is only bought by customer 3 & 4
    order_items = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 2, 3, 4],
            "product_variant_id": [11, 22, 11, 22, 33, 33],
            "quantity": [2, 2, 3, 3, 5, 5],
        }
    )
    product_variants = pd.DataFrame({"id": [11, 22, 33], "product_id": [1, 2, 3]})
    products = pd.DataFrame(
        {"id": [1, 2, 3], "name": ["Prod A", "Prod B", "Prod C"], "category_id": [1, 1, 2]}
    )
    categories = pd.DataFrame({"id": [1, 2], "name": ["Cat 1", "Cat 2"]})

    rec = ProductRecommender.fit(
        orders, order_items, product_variants, products, categories=categories
    )
    top = rec.recommend(1, top_n=2)
    assert 1 not in top["similar_product_id"].tolist()
    assert top.iloc[0]["similar_product_id"] == 2
    assert top.iloc[0]["similarity"] == pytest.approx(1.0)
    assert top.iloc[0]["shared_customers"] == 2

    with pytest.raises(KeyError):
        rec.recommend(999)
