"""Data ingestion, columnar Parquet support, selective table loading, and schema auditing."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR, REQUIRED_TABLES


def _read_csv_with_fallback(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def export_parquet_tables(
    tables: dict[str, pd.DataFrame],
    parquet_dir: Path,
) -> list[Path]:
    """Write normalized DataFrames to compressed columnar Parquet files."""
    out_dir = Path(parquet_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, df in sorted(tables.items()):
        dest = out_dir / f"{name}.parquet"
        df.to_parquet(dest, index=False)
        written.append(dest)
    return written


def load_raw_tables(
    data_dir: Path = RAW_DATA_DIR,
    *,
    tables_to_load: Iterable[str] | None = None,
    parquet_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load relational retail tables from Parquet (fast path) or CSV with optional table projection.

    Passing `tables_to_load` avoids loading unused tables into memory when only a subset
    (e.g., core analytics tables) is required.
    """
    data_path = Path(data_dir)
    parquet_path = Path(parquet_dir) if parquet_dir is not None else None
    requested = set(tables_to_load) if tables_to_load is not None else None

    if not data_path.exists() and (parquet_path is None or not parquet_path.exists()):
        raise FileNotFoundError(f"Raw data directory not found: {data_path}")

    tables: dict[str, pd.DataFrame] = {}

    if parquet_path is not None and parquet_path.exists():
        for pq_file in sorted(parquet_path.glob("*.parquet")):
            if requested is None or pq_file.stem in requested:
                tables[pq_file.stem] = pd.read_parquet(pq_file)

    if data_path.exists():
        for csv_file in sorted(data_path.glob("*.csv")):
            if csv_file.stem in tables:
                continue
            if requested is None or csv_file.stem in requested:
                tables[csv_file.stem] = _read_csv_with_fallback(csv_file)

    required_check = requested if requested is not None else set(REQUIRED_TABLES)
    missing = sorted(name for name in required_check if name not in tables)
    if missing:
        raise ValueError(f"Missing required tables: {', '.join(missing)}")

    # Parse primary timestamp & numeric total on orders once at load time
    if "orders" in tables:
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
