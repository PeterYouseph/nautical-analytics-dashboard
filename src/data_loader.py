"""Data ingestion and schema quality auditing utilities."""

from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR, REQUIRED_TABLES


def _read_csv_with_fallback(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def load_raw_tables(data_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all CSV files from `data_dir` into a dictionary of DataFrames."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Raw data directory not found: {data_path}")

    tables: dict[str, pd.DataFrame] = {}
    for csv_file in sorted(data_path.glob("*.csv")):
        tables[csv_file.stem] = _read_csv_with_fallback(csv_file)

    missing = [name for name in REQUIRED_TABLES if name not in tables]
    if missing:
        raise ValueError(f"Missing required CSV tables: {', '.join(missing)}")

    # Parse primary timestamp on orders once at load time
    orders = tables["orders"].copy()
    orders["placed_at"] = pd.to_datetime(orders["placed_at"], errors="coerce")
    orders["total"] = pd.to_numeric(orders["total"], errors="coerce")
    tables["orders"] = orders

    return tables


def build_schema_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute row/column counts, missing values, duplicates, and memory usage per table."""
    records = []
    for name in sorted(tables):
        df = tables[name]
        records.append(
            {
                "table_name": name,
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "null_cells": int(df.isna().sum().sum()),
                "duplicate_rows": int(df.duplicated().sum()),
                "dtypes": ", ".join(df.dtypes.astype(str).unique()[:4]),
                "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024**2), 2),
            }
        )
    return pd.DataFrame(records)
