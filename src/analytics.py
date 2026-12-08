"""Core commercial KPIs, temporal sales analytics, and customer segmentation."""

from dataclasses import dataclass

import pandas as pd

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


@dataclass(frozen=True)
class OrderKPIs:
    total_revenue: float
    total_orders: int
    unique_customers: int
    avg_order_value: float
    median_order_value: float
    std_order_value: float
    null_totals: int
    duplicate_orders: int
    start_date: str
    end_date: str


def compute_order_kpis(orders: pd.DataFrame) -> OrderKPIs:
    """Compute core revenue, order value, and data-quality metrics at the order grain."""
    df = orders.copy()
    df["placed_at"] = pd.to_datetime(df["placed_at"], errors="coerce")
    totals = pd.to_numeric(df["total"], errors="coerce")

    return OrderKPIs(
        total_revenue=round(float(totals.sum()), 2),
        total_orders=int(len(df)),
        unique_customers=int(df["customer_id"].nunique()),
        avg_order_value=round(float(totals.mean()), 2),
        median_order_value=round(float(totals.median()), 2),
        std_order_value=round(float(totals.std(ddof=1)), 2) if len(df) > 1 else 0.0,
        null_totals=int(totals.isna().sum()),
        duplicate_orders=int(df.duplicated().sum()),
        start_date=str(df["placed_at"].min().date()),
        end_date=str(df["placed_at"].max().date()),
    )


def compute_sales_by_weekday(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue by day of week over a complete zero-filled daily calendar."""
    df = orders.copy()
    df["placed_at"] = pd.to_datetime(df["placed_at"], errors="coerce")
    df = df.dropna(subset=["placed_at"])

    start = df["placed_at"].min().normalize()
    end = df["placed_at"].max().normalize()
    calendar = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D")})
    calendar["weekday"] = calendar["date"].dt.day_name()

    daily = (
        df.assign(date=df["placed_at"].dt.normalize())
        .groupby("date", as_index=False)
        .agg(revenue=("total", "sum"), orders=("id", "count"))
    )

    merged = calendar.merge(daily, on="date", how="left").fillna({"revenue": 0.0, "orders": 0})
    summary = (
        merged.groupby("weekday", as_index=False)
        .agg(
            total_revenue=("revenue", "sum"),
            avg_daily_revenue=("revenue", "mean"),
            total_orders=("orders", "sum"),
            calendar_days=("date", "count"),
        )
        .set_index("weekday")
        .reindex(WEEKDAY_ORDER, fill_value=0)
        .reset_index()
    )
    summary["total_revenue"] = summary["total_revenue"].round(2)
    summary["avg_daily_revenue"] = summary["avg_daily_revenue"].round(2)
    summary["total_orders"] = summary["total_orders"].astype(int)
    summary["calendar_days"] = summary["calendar_days"].astype(int)
    return summary


def compute_monthly_revenue(orders: pd.DataFrame) -> pd.DataFrame:
    """Build a complete monthly revenue and order-volume time series."""
    df = orders.copy()
    df["placed_at"] = pd.to_datetime(df["placed_at"], errors="coerce")
    df = df.dropna(subset=["placed_at"])

    df["month"] = df["placed_at"].dt.to_period("M")
    full_range = pd.period_range(start=df["month"].min(), end=df["month"].max(), freq="M")

    monthly = (
        df.groupby("month")
        .agg(revenue=("total", "sum"), orders=("id", "count"))
        .reindex(full_range, fill_value=0)
    )
    monthly.index.name = "month"
    result = monthly.reset_index()
    result["month"] = result["month"].astype(str)
    result["revenue"] = result["revenue"].round(2)
    result["orders"] = result["orders"].astype(int)
    return result


def compute_channel_breakdown(orders: pd.DataFrame) -> pd.DataFrame:
    """Summarize order count, revenue, and average order value per sales channel."""
    grouped = (
        orders.groupby("channel", as_index=False)
        .agg(total_revenue=("total", "sum"), orders=("id", "count"))
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    grouped["avg_order_value"] = (grouped["total_revenue"] / grouped["orders"]).round(2)
    grouped["total_revenue"] = grouped["total_revenue"].round(2)
    grouped["revenue_share_pct"] = (
        grouped["total_revenue"] / grouped["total_revenue"].sum() * 100
    ).round(2)
    return grouped


def compute_category_revenue(
    order_items: pd.DataFrame,
    product_variants: pd.DataFrame,
    products: pd.DataFrame,
    categories: pd.DataFrame,
) -> pd.DataFrame:
    """Compute item-grain revenue and units sold per product category (no order-level fan-out)."""
    items = (
        order_items[["product_variant_id", "quantity", "line_total"]]
        .merge(
            product_variants[["id", "product_id"]],
            left_on="product_variant_id",
            right_on="id",
            how="inner",
        )
        .merge(
            products[["id", "category_id"]],
            left_on="product_id",
            right_on="id",
            how="inner",
            suffixes=("", "_prod"),
        )
        .merge(
            categories[["id", "name"]].rename(columns={"name": "category"}),
            left_on="category_id",
            right_on="id",
            how="inner",
            suffixes=("", "_cat"),
        )
    )
    grouped = (
        items.groupby("category", as_index=False)
        .agg(total_revenue=("line_total", "sum"), units_sold=("quantity", "sum"))
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    grouped["total_revenue"] = grouped["total_revenue"].round(2)
    grouped["units_sold"] = grouped["units_sold"].astype(int)
    return grouped


def compute_elite_customers(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    product_variants: pd.DataFrame,
    products: pd.DataFrame,
    customers: pd.DataFrame | None = None,
    min_categories: int = 13,
    top_n: int = 10,
) -> pd.DataFrame:
    """Identify high-value, high-diversity customers without order-item revenue duplication.

    Revenue, order frequency, and average order value are aggregated strictly at the order
    grain, then joined with category diversity computed at the item grain.
    """
    df_orders = orders.copy()
    df_orders["placed_at"] = pd.to_datetime(df_orders["placed_at"], errors="coerce")
    reference_date = df_orders["placed_at"].max()

    order_agg = (
        df_orders.groupby("customer_id", as_index=False)
        .agg(
            total_revenue=("total", "sum"),
            frequency=("id", "nunique"),
            last_order=("placed_at", "max"),
        )
    )
    order_agg["avg_order_value"] = order_agg["total_revenue"] / order_agg["frequency"]
    order_agg["recency_days"] = (reference_date - order_agg["last_order"]).dt.days.astype(int)

    diversity = (
        order_items[["order_id", "product_variant_id"]]
        .merge(df_orders[["id", "customer_id"]], left_on="order_id", right_on="id", how="inner")
        .merge(
            product_variants[["id", "product_id"]],
            left_on="product_variant_id",
            right_on="id",
            how="inner",
            suffixes=("", "_pv"),
        )
        .merge(
            products[["id", "category_id"]],
            left_on="product_id",
            right_on="id",
            how="inner",
            suffixes=("", "_prod"),
        )
        .groupby("customer_id", as_index=False)["category_id"]
        .nunique()
        .rename(columns={"category_id": "category_diversity"})
    )

    metrics = order_agg.merge(diversity, on="customer_id", how="left").fillna(
        {"category_diversity": 0}
    )
    metrics["category_diversity"] = metrics["category_diversity"].astype(int)

    if customers is not None and {"id", "legal_name", "person_type"}.issubset(customers.columns):
        metrics = metrics.merge(
            customers[["id", "legal_name", "person_type"]].rename(
                columns={"id": "customer_id", "legal_name": "customer_name"}
            ),
            on="customer_id",
            how="left",
        )

    elite = (
        metrics[metrics["category_diversity"] >= min_categories]
        .sort_values(["avg_order_value", "customer_id"], ascending=[False, True])
        .head(top_n)
        .reset_index(drop=True)
    )

    elite["total_revenue"] = elite["total_revenue"].round(2)
    elite["avg_order_value"] = elite["avg_order_value"].round(2)
    cols = [
        c
        for c in (
            "customer_id",
            "customer_name",
            "person_type",
            "total_revenue",
            "frequency",
            "avg_order_value",
            "category_diversity",
            "recency_days",
        )
        if c in elite.columns
    ]
    return elite[cols]
