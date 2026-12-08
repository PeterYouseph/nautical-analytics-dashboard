"""Multi-model monthly demand forecasting with temporal holdout benchmarking."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from src.config import DEFAULT_FORECAST_HORIZON, DEFAULT_HOLDOUT_MONTHS


@dataclass
class ModelBenchmark:
    model: str
    mae: float
    rmse: float
    wape_pct: float
    bias: float


@dataclass
class ForecastResult:
    product_id: int
    product_name: str
    total_sold: int
    history: pd.DataFrame
    benchmarks: pd.DataFrame
    best_model: str
    forecast: pd.DataFrame


def build_monthly_product_series(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    product_variants: pd.DataFrame,
    product_id: int,
) -> pd.DataFrame:
    """Build a complete, zero-filled monthly quantity series for a given product ID."""
    df_orders = orders[["id", "placed_at"]].copy()
    df_orders["placed_at"] = pd.to_datetime(df_orders["placed_at"], errors="coerce")
    df_orders = df_orders.dropna(subset=["placed_at"])

    start_period = df_orders["placed_at"].min().to_period("M")
    end_period = df_orders["placed_at"].max().to_period("M")
    full_index = pd.period_range(start=start_period, end=end_period, freq="M")

    variant_ids = product_variants.loc[product_variants["product_id"] == product_id, "id"]
    sales = order_items[order_items["product_variant_id"].isin(variant_ids)].merge(
        df_orders, left_on="order_id", right_on="id", how="inner"
    )

    if sales.empty:
        series = pd.Series(0.0, index=full_index, name="quantity")
    else:
        sales["month"] = sales["placed_at"].dt.to_period("M")
        series = (
            sales.groupby("month")["quantity"]
            .sum()
            .reindex(full_index, fill_value=0.0)
            .astype(float)
        )

    history = series.reset_index()
    history.columns = ["period", "quantity"]
    history["month"] = history["period"].astype(str)
    history["month_num"] = history["period"].dt.month
    return history[["month", "period", "month_num", "quantity"]]


def _compute_metrics(model_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> ModelBenchmark:
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors**2)))
    denom = float(np.sum(np.abs(y_true)))
    wape_pct = float(np.sum(abs_errors) / denom * 100.0) if denom > 0 else 0.0
    bias = float(np.mean(errors))
    return ModelBenchmark(
        model=model_name,
        mae=round(mae, 2),
        rmse=round(rmse, 2),
        wape_pct=round(wape_pct, 2),
        bias=round(bias, 2),
    )


def _predict_seasonal_naive(train_values: np.ndarray, steps: int, season: int = 12) -> np.ndarray:
    history = list(train_values.astype(float))
    preds: list[float] = []
    for _ in range(steps):
        val = history[-season] if len(history) >= season else history[-1]
        preds.append(max(0.0, float(val)))
        history.append(preds[-1])
    return np.array(preds, dtype=float)


def _predict_moving_average(train_values: np.ndarray, steps: int, window: int = 6) -> np.ndarray:
    history = list(train_values.astype(float))
    preds: list[float] = []
    for _ in range(steps):
        val = float(np.mean(history[-min(window, len(history)) :]))
        preds.append(max(0.0, val))
        history.append(preds[-1])
    return np.array(preds, dtype=float)


def _build_lag_features(values: np.ndarray, months: np.ndarray, max_lag: int = 12):
    X_rows = []
    y_rows = []
    for idx in range(max_lag, len(values)):
        m = months[idx]
        window_3 = values[idx - 3 : idx]
        window_6 = values[idx - 6 : idx]
        X_rows.append(
            [
                values[idx - 1],
                values[idx - 2],
                values[idx - 3],
                values[idx - 6],
                values[idx - 12],
                float(np.mean(window_3)),
                float(np.mean(window_6)),
                float(np.sin(2 * np.pi * m / 12.0)),
                float(np.cos(2 * np.pi * m / 12.0)),
                float(idx) / max(len(values), 1),
            ]
        )
        y_rows.append(values[idx])
    return np.asarray(X_rows, dtype=float), np.asarray(y_rows, dtype=float)


def _predict_ml_recursive(
    train_values: np.ndarray,
    train_months: np.ndarray,
    future_months: np.ndarray,
    estimator,
    max_lag: int = 12,
) -> np.ndarray:
    if len(train_values) <= max_lag + 3:
        return _predict_moving_average(train_values, len(future_months), window=6)

    X_train, y_train = _build_lag_features(train_values, train_months, max_lag=max_lag)
    estimator.fit(X_train, y_train)

    history = list(train_values.astype(float))
    total_len = len(train_values)
    preds: list[float] = []

    for step, m in enumerate(future_months):
        idx = total_len + step
        feat = np.array(
            [
                [
                    history[-1],
                    history[-2],
                    history[-3],
                    history[-6],
                    history[-12],
                    float(np.mean(history[-3:])),
                    float(np.mean(history[-6:])),
                    float(np.sin(2 * np.pi * m / 12.0)),
                    float(np.cos(2 * np.pi * m / 12.0)),
                    float(idx) / max(total_len, 1),
                ]
            ],
            dtype=float,
        )
        pred = max(0.0, float(estimator.predict(feat)[0]))
        preds.append(pred)
        history.append(pred)

    return np.array(preds, dtype=float)


def _make_model_runners():
    return {
        "Seasonal Naive (t-12)": lambda y_tr, m_tr, m_fut: _predict_seasonal_naive(
            y_tr, len(m_fut), season=12
        ),
        "Moving Average (6M)": lambda y_tr, m_tr, m_fut: _predict_moving_average(
            y_tr, len(m_fut), window=6
        ),
        "Ridge Regression (Lags + Seasonality)": lambda y_tr, m_tr, m_fut: _predict_ml_recursive(
            y_tr, m_tr, m_fut, Ridge(alpha=5.0)
        ),
        "Random Forest (Lags + Seasonality)": lambda y_tr, m_tr, m_fut: _predict_ml_recursive(
            y_tr,
            m_tr,
            m_fut,
            RandomForestRegressor(
                n_estimators=120,
                max_depth=5,
                min_samples_leaf=2,
                random_state=42,
            ),
        ),
    }


def forecast_product_demand(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    product_variants: pd.DataFrame,
    products: pd.DataFrame,
    product_id: int,
    horizon: int = DEFAULT_FORECAST_HORIZON,
    holdout_months: int = DEFAULT_HOLDOUT_MONTHS,
) -> ForecastResult:
    """Backtest multiple models on a temporal holdout and forecast the next `horizon` months."""
    match = products.loc[products["id"] == product_id, "name"]
    product_name = str(match.iloc[0]) if not match.empty else f"Product {product_id}"

    history = build_monthly_product_series(orders, order_items, product_variants, product_id)
    values = history["quantity"].to_numpy(dtype=float)
    months = history["month_num"].to_numpy(dtype=int)

    effective_holdout = max(1, min(holdout_months, max(1, len(values) // 4)))
    y_train, y_test = values[:-effective_holdout], values[-effective_holdout:]
    m_train, m_test = months[:-effective_holdout], months[-effective_holdout:]

    runners = _make_model_runners()
    benchmarks: list[ModelBenchmark] = []
    for name, fn in runners.items():
        y_pred_test = fn(y_train, m_train, m_test)
        benchmarks.append(_compute_metrics(name, y_test, y_pred_test))

    benchmarks_df = (
        pd.DataFrame([b.__dict__ for b in benchmarks])
        .sort_values(["mae", "rmse"], ascending=[True, True])
        .reset_index(drop=True)
    )
    best_model = str(benchmarks_df.loc[0, "model"])
    best_rmse = float(benchmarks_df.loc[0, "rmse"])

    # Fit best model on full historical series and forecast future horizon
    last_period = history["period"].iloc[-1]
    future_periods = pd.period_range(start=last_period + 1, periods=horizon, freq="M")
    future_months = future_periods.month.to_numpy(dtype=int)

    raw_preds = runners[best_model](values, months, future_months)
    ci_half_width = 1.28 * best_rmse  # ~80% empirical interval from holdout RMSE

    forecast_df = pd.DataFrame(
        {
            "month": future_periods.astype(str),
            "predicted_units": np.round(raw_preds).astype(int),
            "predicted_exact": np.round(raw_preds, 2),
            "lower_80": np.round(np.maximum(0.0, raw_preds - ci_half_width), 1),
            "upper_80": np.round(raw_preds + ci_half_width, 1),
            "model": best_model,
        }
    )

    return ForecastResult(
        product_id=product_id,
        product_name=product_name,
        total_sold=int(history["quantity"].sum()),
        history=history[["month", "quantity"]].copy(),
        benchmarks=benchmarks_df,
        best_model=best_model,
        forecast=forecast_df,
    )
