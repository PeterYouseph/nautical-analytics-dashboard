# ⚓ Nautical Commerce Analytics

[![CI](https://github.com/PeterYouseph/nautical-analytics-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/PeterYouseph/nautical-analytics-dashboard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Executive%20BI-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

End-to-end **Data Science, Machine Learning, and Analytics Engineering** platform for a nautical retail & distribution operation (**24 relational tables · 433,424 records · R$ 1.41B in historical revenue**).

It transforms raw multi-table transactional data into:
- **Executive Commercial KPIs** — total revenue, mean/median order value, monthly trends, channel mix, category mix, and zero-filled weekday performance.
- **Strategic Customer Segmentation** — high-value, high-diversity customer ranking computed strictly at the **order grain** (eliminating item-level join fan-out) combined with item-grain category diversity and recency.
- **Multi-Model Demand Forecasting** — temporal holdout backtesting comparing statistical baselines against regularized linear & tree-based ML models, with automatic model selection and 80% empirical prediction intervals for any product in the 500-item catalog.
- **Item-to-Item Cross-Sell Recommender** — cosine similarity engine over customer × product co-purchase histories with shared-customer counts.
- **SQL Warehouse Loader** — transactional SQLAlchemy loader supporting PostgreSQL and SQLite.

---

## Architecture

```mermaid
flowchart LR
    Raw["data/raw/<br/>(24 Relational CSVs · 433k rows)"] --> Loader["src/data_loader.py<br/>Ingestion &amp; Schema Audit"]
    Loader --> Analytics["src/analytics.py<br/>Order KPIs · Calendar · RFM"]
    Loader --> Forecast["src/forecasting.py<br/>Temporal Backtest &amp; ML Forecast"]
    Loader --> Recs["src/recommender.py<br/>Cosine Similarity Engine"]
    Loader --> DB["src/database.py<br/>SQLAlchemy Loader"]

    Analytics --> App["app.py<br/>Interactive Streamlit Dashboard"]
    Forecast --> App
    Recs --> App

    Analytics --> CLI["src/pipeline.py<br/>Batch Export CLI"]
    Forecast --> CLI
    Recs --> CLI
    CLI --> Out["outputs/<br/>JSON &amp; CSV Reports"]
```

---

## Key Analytical Results & Model Benchmarks

### Executive Snapshot (`2020-01-01` → `2026-12-31`)
| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Total Revenue** | `R$ 1,406,487,201.80` | 48,998 orders · 2,000 unique customers |
| **Average / Median Order Value** | `R$ 28,704.99` / `R$ 25,917.84` | 0 null totals · 0 duplicate orders |
| **Peak Weekday** | `Wednesday` (`R$ 205.29M`) | Evaluated over a complete zero-filled daily calendar |
| **Product Catalog** | `500` products (`1,009` SKUs) | Across 14 categories and 12 brands |

### Demand Forecasting Holdout Benchmark (`#74 Bússola de Bordo 702`, 6-Month Temporal Holdout)
All models are trained strictly on past months and evaluated recursively on the last 6 months of historical demand (zero data leakage):

| Model | MAE (units) | RMSE (units) | WAPE (%) | Bias (units) | vs. Seasonal Naive |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Random Forest (Lags + Seasonality)** | **8.90** | **11.15** | **28.39%** | -3.42 | **-36.4% MAE** |
| Ridge Regression (Lags + Seasonality) | 8.91 | 11.99 | 28.43% | -7.07 | -36.4% MAE |
| Moving Average (6M) | 11.43 | 12.03 | 36.47% | -0.31 | -18.4% MAE |
| Seasonal Naive (`t - 12`) | 14.00 | 17.38 | 44.68% | -12.00 | Baseline |

> **Engineering note:** Features include autoregressive lags (`t-1, t-2, t-3, t-6, t-12`), rolling means (`3M, 6M`), cyclical month encodings (`sin`/`cos`), and normalized trend. The dashboard allows running this full backtest and forecast interactively for **any** of the 500 products.

---

## Scalability & Performance Engineering

- **Sparse Top-K Recommender (`src/recommender.py`):** Replaced dense `O(P × C)` / `O(P²)` interaction and similarity DataFrames with `scipy.sparse.csr_matrix` cosine similarity and Top-K neighbor pruning (`O(P · K)` memory — cutting stored entries **10×** on the 500-SKU catalog from `250,000` to `25,000` edges, fitting in `~137 ms`).
- **Columnar Parquet & Selective Table Loading (`src/data_loader.py`):** Supports loading only required tables (`tables_to_load`) and reading/writing Parquet via PyArrow (`export_parquet_tables` / `run_pipeline(..., export_parquet=True)`):
  - Full 24-table CSV load: `~444 ms` → 24-table Parquet load: `~249 ms` (**1.8× faster**) → 6 core tables only: `~156 ms` (**2.8× faster**).
- **Granular Streamlit Caching (`app.py`):** Cached static KPI summaries, channel-filtered aggregations, elite-customer segmentation, and per-product multi-model forecast backtests with `@st.cache_data` so interactive UI controls stay responsive under concurrent users.

---

## Project Structure

```text
nautical-analytics-dashboard/
├── app.py                              # Multi-tab interactive Streamlit dashboard
├── src/
│   ├── config.py                       # Centralized paths and default parameters
│   ├── data_loader.py                  # CSV ingestion, typing, and schema quality checks
│   ├── database.py                     # SQLAlchemy relational warehouse loader
│   ├── analytics.py                    # Order KPIs, zero-filled calendar, RFM/diversity
│   ├── forecasting.py                  # Multi-model backtesting & recursive ML forecasting
│   ├── recommender.py                  # Item-item cosine similarity engine
│   └── pipeline.py                     # Reproducible batch export CLI
├── tests/                              # Unit & integration test suite (pytest)
├── notebooks/                          # Exploratory & modeling notebooks
├── data/raw/                           # 24 normalized retail CSV tables
├── outputs/                            # Exported CSV & JSON executive reports
├── .github/workflows/ci.yml            # Automated Ruff lint + Pytest CI
├── Dockerfile                          # Production container image
├── docker-compose.yml                  # One-command containerized launch
├── pyproject.toml                      # Packaging, Ruff, and Pytest config
└── requirements.txt                    # Runtime dependencies
```

---

## Quickstart

### 1. Run Locally
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Launch the interactive dashboard
streamlit run app.py
```

### 2. Run the Batch Analytics Pipeline
Regenerates all CSV and JSON reports under `outputs/`:
```bash
python -m src.pipeline
```

### 3. Run with Docker
```bash
docker compose up --build
# Open http://localhost:8501
```

### 4. Run Tests & Linter
```bash
pip install -e ".[dev]"
ruff check src tests app.py
pytest
```

### 5. Deploy to Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
2. Select repository **`PeterYouseph/nautical-analytics-dashboard`**, branch **`main`**, and main file **`app.py`**.
3. Click **Deploy** — the app reads directly from `data/raw/` with `@st.cache_data` and `@st.cache_resource` (no manual notebook pre-run required).

---

## License

Released under the [MIT License](LICENSE).
