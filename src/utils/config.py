
from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Processed datasets
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

TEMPORAL_DIR = PROCESSED_DIR / "temporal_dataset"

METHOD_FILTERED_DIR = (
    PROCESSED_DIR / "method_filtered"
)

# Research reports
REPORTS_DIR = ROOT_DIR / "reports"

TEMPORAL_REPORT_DIR = (
    REPORTS_DIR / "temporal_analysis"
)

# Temporal Parquet datasets
TEMPORAL_TRAIN = (
    TEMPORAL_DIR / "temporal_train_2024.parquet"
)

TEMPORAL_SHARED_TEST = (
    TEMPORAL_DIR / "temporal_test_2025_shared_sites.parquet"
)

TEMPORAL_NEW_TEST = (
    TEMPORAL_DIR / "temporal_test_2025_new_sites.parquet"
)

# Method-filtered Parquet datasets
METHOD_FILTERED_2024 = (
    METHOD_FILTERED_DIR / "pm25_2024_method_filtered.parquet"
)

METHOD_FILTERED_2025 = (
    METHOD_FILTERED_DIR / "pm25_2025_method_filtered.parquet"
)

# Analysis CSV files
MODEL_METRICS = (
    TEMPORAL_REPORT_DIR / "temporal_model_metrics.csv"
)

PREDICTION_ERROR_METRICS = (
    TEMPORAL_REPORT_DIR / "temporal_prediction_error_metrics.csv"
)

SITE_METRICS = (
    TEMPORAL_REPORT_DIR / "temporal_per_site_metrics.csv"
)

CONCENTRATION_METRICS = (
    TEMPORAL_REPORT_DIR / "temporal_concentration_band_metrics.csv"
)

EXTREME_OBSERVATIONS = (
    TEMPORAL_REPORT_DIR / "extreme_observations_top100.csv"
)

# Application configuration
APP_TITLE = "EPA PM2.5 Research & Prediction System"

APP_ICON = "🌍"
