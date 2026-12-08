"""Relational warehouse loader built on SQLAlchemy."""

from typing import Literal

import pandas as pd
from sqlalchemy import create_engine


def load_tables_to_sql(
    db_url: str,
    tables: dict[str, pd.DataFrame],
    if_exists: Literal["fail", "replace", "append"] = "replace",
) -> dict[str, int]:
    """Load a dictionary of DataFrames into a SQL database and return rows written per table."""
    engine = create_engine(db_url)
    rows_written: dict[str, int] = {}

    with engine.begin() as conn:
        for table_name, df in tables.items():
            df.to_sql(table_name, conn, if_exists=if_exists, index=False)
            rows_written[table_name] = int(len(df))

    engine.dispose()
    return rows_written
