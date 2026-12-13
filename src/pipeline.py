"""End-to-end batch analytics pipeline CLI (`python -m src.pipeline`)."""

import json
from datetime import UTC, datetime
from pathlib import Path

from src.analytics import (
    compute_category_revenue,
    compute_channel_breakdown,
    compute_elite_customers,
    compute_monthly_revenue,
    compute_order_kpis,
    compute_sales_by_weekday,
)
from src.config import (
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_PRODUCT_ID,
    DEFAULT_HOLDOUT_MONTHS,
    DEFAULT_MIN_CATEGORY_DIVERSITY,
    DEFAULT_TOP_CUSTOMERS,
    DEFAULT_TOP_RECOMMENDATIONS,
    OUTPUTS_DIR,
    RAW_DATA_DIR,
)
from src.data_loader import build_schema_summary, export_parquet_tables, load_raw_tables
from src.forecasting import forecast_product_demand
from src.recommender import ProductRecommender


def run_pipeline(
    data_dir: Path = RAW_DATA_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    forecast_product_id: int = DEFAULT_FORECAST_PRODUCT_ID,
    export_parquet: bool = False,
) -> dict:
    """Run all analytics, forecasting, and recommendation stages and write outputs."""
    outputs_path = Path(outputs_dir)
    outputs_path.mkdir(parents=True, exist_ok=True)

    tables = load_raw_tables(data_dir)
    if export_parquet:
        export_parquet_tables(tables, outputs_path / "parquet")
    orders = tables["orders"]
    order_items = tables["order_items"]
    product_variants = tables["product_variants"]
    products = tables["products"]
    categories = tables["categories"]
    customers = tables["customers"]

    schema_df = build_schema_summary(tables)
    kpis = compute_order_kpis(orders)
    weekday_df = compute_sales_by_weekday(orders)
    monthly_df = compute_monthly_revenue(orders)
    channel_df = compute_channel_breakdown(orders)
    category_df = compute_category_revenue(order_items, product_variants, products, categories)
    elite_df = compute_elite_customers(
        orders,
        order_items,
        product_variants,
        products,
        customers=customers,
        min_categories=DEFAULT_MIN_CATEGORY_DIVERSITY,
        top_n=DEFAULT_TOP_CUSTOMERS,
    )

    forecast_res = forecast_product_demand(
        orders,
        order_items,
        product_variants,
        products,
        product_id=forecast_product_id,
        horizon=DEFAULT_FORECAST_HORIZON,
        holdout_months=DEFAULT_HOLDOUT_MONTHS,
    )

    recommender = ProductRecommender.fit(
        orders, order_items, product_variants, products, categories=categories
    )
    sample_ids = [int(pid) for pid in products["id"].head(25).tolist()]
    recs_df = recommender.export_batch(sample_ids, top_n=DEFAULT_TOP_RECOMMENDATIONS)

    # Export clean artifacts
    schema_df.to_csv(outputs_path / "schema_summary.csv", index=False)
    weekday_df.to_csv(outputs_path / "sales_by_weekday.csv", index=False)
    monthly_df.to_csv(outputs_path / "monthly_revenue.csv", index=False)
    channel_df.to_csv(outputs_path / "channel_breakdown.csv", index=False)
    category_df.to_csv(outputs_path / "category_revenue.csv", index=False)
    elite_df.to_csv(outputs_path / "elite_customers.csv", index=False)
    forecast_res.benchmarks.to_csv(outputs_path / "forecast_benchmarks.csv", index=False)
    forecast_res.forecast.to_csv(outputs_path / "demand_forecast.csv", index=False)
    recs_df.to_csv(outputs_path / "product_recommendations.csv", index=False)

    best_row = forecast_res.benchmarks.iloc[0].to_dict()
    best_weekday_idx = int(weekday_df["total_revenue"].idxmax())

    summary = {
        "project": "Nautical Commerce Analytics",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "kpis": kpis.__dict__,
        "schema": {
            "total_tables": int(len(schema_df)),
            "total_rows": int(schema_df["rows"].sum()),
        },
        "best_weekday": {
            "weekday": str(weekday_df.loc[best_weekday_idx, "weekday"]),
            "total_revenue": float(weekday_df.loc[best_weekday_idx, "total_revenue"]),
        },
        "elite_customers_count": int(len(elite_df)),
        "forecast": {
            "product_id": forecast_res.product_id,
            "product_name": forecast_res.product_name,
            "total_historical_units": forecast_res.total_sold,
            "best_model": forecast_res.best_model,
            "holdout_metrics": best_row,
            "horizon_total_units": int(forecast_res.forecast["predicted_units"].sum()),
            "predictions": forecast_res.forecast.to_dict(orient="records"),
        },
        "recommender": {
            "catalog_products": recommender.product_count,
            "method": "Item-Item Cosine Similarity",
        },
    }

    (outputs_path / "executive_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    report = run_pipeline()
    print(json.dumps(report, ensure_ascii=False, indent=2))
