
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]


# ============================================================
# DATA DIRECTORIES
# ============================================================

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

TEMPORAL_DIR = PROCESSED_DIR / "temporal_dataset"

METHOD_FILTERED_DIR = PROCESSED_DIR / "method_filtered"

METHOD_CONSISTENT_DIR = (
    PROCESSED_DIR / "matched_temporal_dataset_method_consistent"
)

STRICT_UTC_DIR = (
    PROCESSED_DIR / "temporal_transfer_2025_utc_strict"
)


# ============================================================
# REPORT DIRECTORIES
# ============================================================

REPORTS_DIR = ROOT_DIR / "reports"

TEMPORAL_REPORT_DIR = (
    REPORTS_DIR / "temporal_analysis"
)

STRICT_UTC_REPORT_DIR = (
    TEMPORAL_REPORT_DIR / "temporal_transfer_2025_utc_strict"
)


# ============================================================
# LEGACY TEMPORAL DATASETS
# Retained for supplementary research analysis
# ============================================================

TEMPORAL_TRAIN = (
    TEMPORAL_DIR / "temporal_train_2024.parquet"
)

TEMPORAL_SHARED_TEST = (
    TEMPORAL_DIR / "temporal_test_2025_shared_sites.parquet"
)

TEMPORAL_NEW_TEST = (
    TEMPORAL_DIR / "temporal_test_2025_new_sites.parquet"
)


# ============================================================
# FINAL METHOD-CONSISTENT DATASETS
# ============================================================

METHOD_CONSISTENT_TRAIN = (
    METHOD_CONSISTENT_DIR / "matched_train_2024.parquet"
)

METHOD_CONSISTENT_SHARED_TEST = (
    METHOD_CONSISTENT_DIR / "matched_test_2025_shared.parquet"
)

METHOD_CONSISTENT_NEW_TEST = (
    METHOD_CONSISTENT_DIR / "matched_test_2025_new.parquet"
)


# ============================================================
# STRICT UTC TRAINING DATASET
# ============================================================

STRICT_UTC_TRAIN = (
    STRICT_UTC_DIR / "train_2024_before_2025_utc_cutoff.parquet"
)


# ============================================================
# EPA METHOD-FILTERED DATASETS
# ============================================================

METHOD_FILTERED_2024 = (
    METHOD_FILTERED_DIR / "pm25_2024_method_filtered.parquet"
)

METHOD_FILTERED_2025 = (
    METHOD_FILTERED_DIR / "pm25_2025_method_filtered.parquet"
)


# ============================================================
# STRICT UTC RESEARCH OUTPUTS
# ============================================================

STRICT_UTC_MODEL_METRICS = (
    STRICT_UTC_REPORT_DIR
    / "temporal_transfer_2025_utc_strict_metrics.csv"
)

STRICT_UTC_CONCENTRATION_METRICS = (
    STRICT_UTC_REPORT_DIR
    / "temporal_transfer_2025_utc_strict_concentration_bands.csv"
)

STRICT_UTC_CONFIG = (
    STRICT_UTC_REPORT_DIR
    / "temporal_transfer_2025_utc_strict_config.json"
)

STRICT_UTC_SUMMARY = (
    STRICT_UTC_REPORT_DIR
    / "temporal_transfer_2025_utc_strict_summary.txt"
)


# ============================================================
# EXISTING ANALYSIS REPORTS
# ============================================================

PREDICTION_ERROR_METRICS = (
    TEMPORAL_REPORT_DIR / "temporal_prediction_error_metrics.csv"
)

SITE_METRICS = (
    TEMPORAL_REPORT_DIR / "temporal_per_site_metrics.csv"
)

EXTREME_OBSERVATIONS = (
    TEMPORAL_REPORT_DIR / "extreme_observations_top100.csv"
)


# ============================================================
# APPLICATION REPORT REFERENCES
# ============================================================

# The primary temporal model evaluation now uses
# the final strict UTC experiment.

MODEL_METRICS = STRICT_UTC_MODEL_METRICS

CONCENTRATION_METRICS = STRICT_UTC_CONCENTRATION_METRICS


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

APP_TITLE = "EPA PM2.5 Research & Prediction System"

APP_ICON = "🌍"
