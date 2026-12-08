"""Central configuration for the Paris Airbnb data analysis pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data directories (raw is intentionally unused; pipeline reads from processed)
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# Reporting and output paths
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
REPORT_PDF_PATH = REPORTS_DIR / "paris_airbnb_report.pdf"

# Market and statistical thresholds
SHORT_TERM_MAX_NIGHTS = 30
TOP_K_NEIGHBOURHOODS = 5
TOP_N_CHART_NEIGHBOURHOODS = 10
MIN_LISTINGS_FOR_RANKING = 30
PRICE_UPPER_PERCENTILE = 99.0

# Visualization export settings
FIGURE_DPI = 150