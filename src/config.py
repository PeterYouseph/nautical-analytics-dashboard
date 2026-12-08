"""Central configuration and default paths for the analytics platform."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
OUTPUTS_DIR = ROOT_DIR / "outputs"

REQUIRED_TABLES = (
    "orders",
    "order_items",
    "products",
    "product_variants",
    "categories",
    "customers",
)

DEFAULT_FORECAST_PRODUCT_ID = 74  # Bússola de Bordo 702
DEFAULT_FORECAST_HORIZON = 3
DEFAULT_HOLDOUT_MONTHS = 6
DEFAULT_MIN_CATEGORY_DIVERSITY = 13
DEFAULT_TOP_CUSTOMERS = 10
DEFAULT_TOP_RECOMMENDATIONS = 5
