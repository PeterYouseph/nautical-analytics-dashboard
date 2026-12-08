"""Unit tests for core commercial KPIs, calendar aggregation, and customer segmentation."""

import pandas as pd
import pytest

from src.analytics import (
    compute_category_revenue,
    compute_channel_breakdown,
    compute_elite_customers,
    compute_monthly_revenue,
    compute_order_kpis,
    compute_sales_by_weekday,
)


def _sample_tables():
    orders = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "customer_id": [10, 10, 20],
            "channel": ["ecommerce", "b2b", "ecommerce"],
            "total": [100.0, 200.0, 50.0],
            "placed_at": ["2025-01-06 10:00:00", "2025-01-08 12:00:00", "2025-01-08 15:00:00"],
        }
    )
    # Order 1 has 2 line items to verify we do NOT double-count orders.total!
    order_items = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "order_id": [1, 1, 2, 3],
            "product_variant_id": [101, 102, 103, 101],
            "quantity": [1, 2, 1, 1],
            "line_total": [40.0, 60.0, 200.0, 50.0],
        }
    )
    product_variants = pd.DataFrame(
        {
            "id": [101, 102, 103],
            "product_id": [1, 2, 3],
        }
    )
    products = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Compass A", "Rope B", "Anchor C"],
            "category_id": [1, 2, 3],
        }
    )
    categories = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Navigation", "Ropes", "Anchoring"],
        }
    )
    customers = pd.DataFrame(
        {
            "id": [10, 20],
            "legal_name": ["Marina Alpha", "Skipper Beta"],
            "person_type": ["PJ", "PF"],
        }
    )
    return orders, order_items, product_variants, products, categories, customers


def test_order_kpis_computation():
    orders, *_ = _sample_tables()
    kpis = compute_order_kpis(orders)
    assert kpis.total_orders == 3
    assert kpis.unique_customers == 2
    assert kpis.total_revenue == pytest.approx(350.0)
    assert kpis.avg_order_value == pytest.approx(116.67)
    assert kpis.median_order_value == pytest.approx(100.0)
    assert kpis.null_totals == 0
    assert kpis.duplicate_orders == 0


def test_sales_by_weekday_preserves_zero_days():
    orders, *_ = _sample_tables()
    # Range is Mon 2025-01-06 to Wed 2025-01-08 -> Tuesday has 0 revenue
    weekday_df = compute_sales_by_weekday(orders)
    assert list(weekday_df["weekday"]) == [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    tue = weekday_df.loc[weekday_df["weekday"] == "Tuesday"].iloc[0]
    assert tue["total_revenue"] == 0.0
    assert tue["calendar_days"] == 1
    assert weekday_df["total_revenue"].sum() == pytest.approx(350.0)


def test_elite_customers_avoids_order_item_revenue_duplication():
    orders, order_items, product_variants, products, _, customers = _sample_tables()
    elite = compute_elite_customers(
        orders,
        order_items,
        product_variants,
        products,
        customers=customers,
        min_categories=2,
        top_n=5,
    )
    # Only customer 10 purchased >= 2 categories (3 categories across 2 orders = R$ 300 total)
    assert len(elite) == 1
    row = elite.iloc[0]
    assert row["customer_id"] == 10
    assert row["total_revenue"] == pytest.approx(300.0)
    assert row["frequency"] == 2
    assert row["avg_order_value"] == pytest.approx(150.0)
    assert row["category_diversity"] == 3


def test_monthly_channel_and_category_breakdowns():
    orders, order_items, product_variants, products, categories, _ = _sample_tables()
    monthly = compute_monthly_revenue(orders)
    assert len(monthly) == 1
    assert monthly.iloc[0]["revenue"] == pytest.approx(350.0)

    channels = compute_channel_breakdown(orders)
    assert set(channels["channel"]) == {"ecommerce", "b2b"}
    assert channels["revenue_share_pct"].sum() == pytest.approx(100.0, abs=0.05)

    cat_rev = compute_category_revenue(order_items, product_variants, products, categories)
    assert cat_rev["total_revenue"].sum() == pytest.approx(350.0)
