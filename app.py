"""Nautical Commerce Analytics — Interactive Executive Streamlit Dashboard."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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
)
from src.data_loader import build_schema_summary, load_raw_tables
from src.forecasting import forecast_product_demand
from src.recommender import ProductRecommender

st.set_page_config(
    page_title="Nautical Commerce Analytics",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem;
            font-weight: 700;
        }
        .subtitle {
            opacity: 0.82;
            font-size: 1rem;
            margin-bottom: 1.2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_brl(value: float) -> str:
    return f"R$ {value:,.2f}"


@st.cache_data(show_spinner="Loading relational retail dataset...")
def get_tables():
    return load_raw_tables()


@st.cache_resource(show_spinner="Fitting sparse product similarity index...")
def get_recommender():
    tables = get_tables()
    return ProductRecommender.fit(
        tables["orders"],
        tables["order_items"],
        tables["product_variants"],
        tables["products"],
        categories=tables["categories"],
    )


@st.cache_data(show_spinner=False)
def get_static_summaries():
    tables = get_tables()
    orders = tables["orders"]
    return (
        compute_order_kpis(orders),
        compute_channel_breakdown(orders),
        compute_category_revenue(
            tables["order_items"],
            tables["product_variants"],
            tables["products"],
            tables["categories"],
        ),
        build_schema_summary(tables),
    )


@st.cache_data(show_spinner=False)
def get_filtered_overview(selected_channels: tuple[str, ...]):
    orders = get_tables()["orders"]
    filtered = orders[orders["channel"].isin(selected_channels)] if selected_channels else orders
    return (
        compute_order_kpis(filtered),
        compute_sales_by_weekday(filtered),
        compute_monthly_revenue(filtered),
    )


@st.cache_data(show_spinner=False)
def get_elite_customers(
    selected_channels: tuple[str, ...], min_categories: int, top_n: int
):
    tables = get_tables()
    orders = tables["orders"]
    filtered = orders[orders["channel"].isin(selected_channels)] if selected_channels else orders
    return compute_elite_customers(
        filtered,
        tables["order_items"],
        tables["product_variants"],
        tables["products"],
        customers=tables["customers"],
        min_categories=min_categories,
        top_n=top_n,
    )


@st.cache_data(show_spinner="Running multi-model temporal backtest...")
def get_product_forecast(product_id: int, horizon: int, holdout_months: int):
    tables = get_tables()
    return forecast_product_demand(
        tables["orders"],
        tables["order_items"],
        tables["product_variants"],
        tables["products"],
        product_id=product_id,
        horizon=horizon,
        holdout_months=holdout_months,
    )


tables = get_tables()
orders = tables["orders"]
products = tables["products"]
categories = tables["categories"]

kpis, channel_df, category_df, schema_df = get_static_summaries()

# Sidebar controls
with st.sidebar:
    st.title("⚓ Controls")
    st.caption(f"Dataset window: **{kpis.start_date}** → **{kpis.end_date}**")
    st.divider()

    channels = sorted(orders["channel"].dropna().unique().tolist())
    selected_channels = st.multiselect(
        "Sales Channels",
        options=channels,
        default=channels,
    )

    min_categories = st.slider(
        "Elite Customer Min. Category Diversity",
        min_value=1,
        max_value=int(categories["id"].nunique()),
        value=DEFAULT_MIN_CATEGORY_DIVERSITY,
    )
    top_n_customers = st.slider(
        "Top Strategic Customers",
        min_value=5,
        max_value=30,
        value=DEFAULT_TOP_CUSTOMERS,
    )
    st.divider()
    st.caption("Powered by modular `src/` ETL, time-series backtesting, and cosine similarity.")

channel_key = tuple(sorted(selected_channels))
filtered_kpis, filtered_weekday, filtered_monthly = get_filtered_overview(channel_key)

# Header
st.title("⚓ Nautical Commerce Analytics")
st.markdown(
    '<div class="subtitle">Executive KPIs, customer value segmentation, multi-model demand forecasting, and cross-sell recommendations</div>',
    unsafe_allow_html=True,
)

# Top KPI Row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Revenue", fmt_brl(filtered_kpis.total_revenue))
c2.metric("Average Order Value", fmt_brl(filtered_kpis.avg_order_value))
c3.metric("Median Order Value", fmt_brl(filtered_kpis.median_order_value))
c4.metric("Total Orders", f"{filtered_kpis.total_orders:,}")
c5.metric("Active Customers", f"{filtered_kpis.unique_customers:,}")

tab_overview, tab_customers, tab_forecast, tab_recs, tab_schema = st.tabs(
    [
        "📈 Executive Overview",
        "🏆 Strategic Customers",
        "🧭 Demand Forecasting",
        "🎯 Product Recommendations",
        "🗄️ Data Model & Quality",
    ]
)

# --- TAB 1: EXECUTIVE OVERVIEW ---
with tab_overview:
    col_left, col_right = st.columns([3, 2])

    with col_left:
        fig_monthly = px.area(
            filtered_monthly,
            x="month",
            y="revenue",
            title="Monthly Revenue Trend",
            labels={"month": "Month", "revenue": "Revenue (R$)"},
        )
        fig_monthly.update_layout(height=380, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_monthly, use_container_width=True)

    with col_right:
        fig_channel = px.pie(
            channel_df,
            names="channel",
            values="total_revenue",
            hole=0.45,
            title="Revenue Share by Channel",
        )
        fig_channel.update_layout(height=380, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_channel, use_container_width=True)

    col_w, col_cat = st.columns(2)
    with col_w:
        fig_dow = px.bar(
            filtered_weekday,
            x="weekday",
            y="total_revenue",
            color="avg_daily_revenue",
            color_continuous_scale="Tealgrn",
            title="Revenue by Day of Week (Zero-Filled Calendar)",
            labels={
                "weekday": "Weekday",
                "total_revenue": "Total Revenue (R$)",
                "avg_daily_revenue": "Avg Daily (R$)",
            },
        )
        fig_dow.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_dow, use_container_width=True)

    with col_cat:
        fig_cat = px.bar(
            category_df.head(10).sort_values("total_revenue"),
            x="total_revenue",
            y="category",
            orientation="h",
            title="Top 10 Product Categories by Revenue",
            labels={"total_revenue": "Revenue (R$)", "category": "Category"},
        )
        fig_cat.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_cat, use_container_width=True)

# --- TAB 2: STRATEGIC CUSTOMERS ---
with tab_customers:
    elite_df = get_elite_customers(
        channel_key,
        min_categories=min_categories,
        top_n=top_n_customers,
    )
    st.subheader(f"Top {len(elite_df)} Customers with ≥ {min_categories} Purchased Categories")
    st.caption(
        "Order revenue and average order value are computed strictly at the order grain (avoiding item-level fan-out duplication)."
    )

    if elite_df.empty:
        st.info("No customers match the current diversity threshold. Try lowering the slider.")
    else:
        fig_elite = px.scatter(
            elite_df,
            x="frequency",
            y="avg_order_value",
            size="total_revenue",
            color="category_diversity",
            hover_name="customer_name" if "customer_name" in elite_df.columns else "customer_id",
            title="Frequency vs. Average Order Value (Bubble Size = Total Revenue)",
            labels={
                "frequency": "Order Frequency",
                "avg_order_value": "Average Order Value (R$)",
                "category_diversity": "Categories",
            },
        )
        fig_elite.update_layout(height=380, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_elite, use_container_width=True)
        st.dataframe(elite_df, use_container_width=True, hide_index=True)

# --- TAB 3: DEMAND FORECASTING ---
with tab_forecast:
    st.subheader("Multi-Model Monthly Demand Forecasting & Backtesting")

    product_options = products[["id", "name"]].sort_values("id")
    id_to_label = {
        int(row["id"]): f"#{int(row['id'])} — {row['name']}"
        for _, row in product_options.iterrows()
    }
    product_ids = list(id_to_label.keys())
    default_idx = (
        product_ids.index(DEFAULT_FORECAST_PRODUCT_ID)
        if DEFAULT_FORECAST_PRODUCT_ID in product_ids
        else 0
    )

    fc1, fc2, fc3 = st.columns([3, 1, 1])
    with fc1:
        selected_pid = st.selectbox(
            "Target Product",
            options=product_ids,
            index=default_idx,
            format_func=lambda pid: id_to_label[pid],
        )
    with fc2:
        horizon = st.slider("Forecast Horizon (Months)", 1, 6, DEFAULT_FORECAST_HORIZON)
    with fc3:
        holdout = st.slider("Holdout Window (Months)", 3, 12, DEFAULT_HOLDOUT_MONTHS)

    fc_result = get_product_forecast(
        product_id=selected_pid,
        horizon=horizon,
        holdout_months=holdout,
    )

    best_bench = fc_result.benchmarks.iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Model", fc_result.best_model.split(" (")[0])
    m2.metric("Holdout MAE", f"{best_bench['mae']:.2f} units")
    m3.metric("Holdout RMSE", f"{best_bench['rmse']:.2f} units")
    m4.metric(
        f"Forecast ({horizon}M Total)",
        f"{int(fc_result.forecast['predicted_units'].sum()):,} units",
    )

    # Combined History + Forecast Plot with 80% prediction band
    fig_fc = go.Figure()
    recent_hist = fc_result.history.tail(36)
    fig_fc.add_trace(
        go.Scatter(
            x=recent_hist["month"],
            y=recent_hist["quantity"],
            mode="lines+markers",
            name="Historical Demand",
            line=dict(width=2.5),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fc_result.forecast["month"],
            y=fc_result.forecast["predicted_exact"],
            mode="lines+markers",
            name=f"Forecast ({fc_result.best_model})",
            line=dict(width=3, dash="dash"),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=list(fc_result.forecast["month"]) + list(fc_result.forecast["month"])[::-1],
            y=list(fc_result.forecast["upper_80"]) + list(fc_result.forecast["lower_80"])[::-1],
            fill="toself",
            fillcolor="rgba(88, 166, 255, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="80% Prediction Interval",
        )
    )
    fig_fc.update_layout(
        title=f"Monthly Demand History & Forecast — {fc_result.product_name}",
        xaxis_title="Month",
        yaxis_title="Units Sold",
        height=420,
        margin=dict(l=10, r=10, t=45, b=10),
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    b_col, f_col = st.columns(2)
    with b_col:
        st.markdown("**Holdout Benchmark Comparison**")
        st.dataframe(fc_result.benchmarks, use_container_width=True, hide_index=True)
    with f_col:
        st.markdown("**Forecast Schedule**")
        st.dataframe(fc_result.forecast, use_container_width=True, hide_index=True)

# --- TAB 4: PRODUCT RECOMMENDATIONS ---
with tab_recs:
    st.subheader("Item-to-Item Cross-Sell Recommender (Cosine Similarity)")
    recommender = get_recommender()

    rc1, rc2 = st.columns([3, 1])
    with rc1:
        rec_pid = st.selectbox(
            "Query Product",
            options=product_ids,
            index=0,
            format_func=lambda pid: id_to_label[pid],
            key="rec_product_select",
        )
    with rc2:
        top_k = st.slider("Top-K Recommendations", 3, 15, DEFAULT_TOP_RECOMMENDATIONS)

    recs_df = recommender.recommend(rec_pid, top_n=top_k)
    fig_rec = px.bar(
        recs_df.sort_values("similarity"),
        x="similarity",
        y="similar_product",
        color="shared_customers",
        orientation="h",
        title=f"Most Similar Products to {id_to_label[rec_pid]}",
        labels={
            "similarity": "Cosine Similarity",
            "similar_product": "Recommended Product",
            "shared_customers": "Shared Customers",
        },
    )
    fig_rec.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig_rec, use_container_width=True)
    st.dataframe(recs_df, use_container_width=True, hide_index=True)

# --- TAB 5: DATA MODEL & QUALITY ---
with tab_schema:
    st.subheader("Relational Data Warehouse Inventory & Quality Checks")
    q1, q2, q3 = st.columns(3)
    q1.metric("Tables Loaded", len(schema_df))
    q2.metric("Total Records", f"{int(schema_df['rows'].sum()):,}")
    q3.metric("Total Memory Footprint", f"{schema_df['memory_mb'].sum():.1f} MB")
    st.dataframe(schema_df, use_container_width=True, hide_index=True)
