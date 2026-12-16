
import duckdb
import pandas as pd
import streamlit as st

from src.utils.config import (
    STRICT_UTC_TRAIN,
    METHOD_CONSISTENT_SHARED_TEST,
    METHOD_CONSISTENT_NEW_TEST,
    METHOD_FILTERED_2024,
    METHOD_FILTERED_2025,
    MODEL_METRICS,
    PREDICTION_ERROR_METRICS,
    SITE_METRICS,
    CONCENTRATION_METRICS,
    EXTREME_OBSERVATIONS,
)


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_input_files():
    """
    Validate the essential files required by the dashboard.

    Supplementary reports are optional.
    """

    required_paths = [
        STRICT_UTC_TRAIN,
        METHOD_CONSISTENT_SHARED_TEST,
        METHOD_CONSISTENT_NEW_TEST,
        METHOD_FILTERED_2024,
        METHOD_FILTERED_2025,
        MODEL_METRICS,
        CONCENTRATION_METRICS,
    ]

    return [
        str(path)
        for path in required_paths
        if not path.exists()
    ]


# ============================================================
# LOAD CSV REPORTS
# ============================================================

@st.cache_data(show_spinner=False)
def load_csv(path_string):
    """
    Load a CSV report safely.

    Returns an empty DataFrame if an optional
    report is unavailable.
    """

    from pathlib import Path

    path = Path(path_string)

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def load_model_metrics():
    return load_csv(str(MODEL_METRICS))


def load_prediction_error_metrics():
    return load_csv(str(PREDICTION_ERROR_METRICS))


def load_site_metrics():
    return load_csv(str(SITE_METRICS))


def load_concentration_metrics():
    return load_csv(str(CONCENTRATION_METRICS))


def load_extreme_observations():
    return load_csv(str(EXTREME_OBSERVATIONS))


# ============================================================
# DUCKDB DATASET STATISTICS
# ============================================================

@st.cache_data(
    show_spinner="Reading EPA dataset statistics..."
)
def get_dataset_statistics():
    """
    Calculate record counts and file sizes.

    The primary temporal datasets represent the
    strict UTC evaluation design.
    """

    datasets = {
        "2024 Strict UTC Training": STRICT_UTC_TRAIN,
        "2025 Shared Sites Test": METHOD_CONSISTENT_SHARED_TEST,
        "2025 New Sites Test": METHOD_CONSISTENT_NEW_TEST,
        "2024 Method Filtered": METHOD_FILTERED_2024,
        "2025 Method Filtered": METHOD_FILTERED_2025,
    }

    con = duckdb.connect(":memory:")

    results = []

    try:
        for dataset_name, path in datasets.items():

            if not path.exists():
                continue

            query_path = str(path).replace("\\", "/")

            row_count = con.execute(
                """
                SELECT COUNT(*)
                FROM read_parquet(?)
                """,
                [query_path]
            ).fetchone()[0]

            file_size = round(
                path.stat().st_size / (1024 * 1024),
                2
            )

            results.append({
                "Dataset": dataset_name,
                "Records": row_count,
                "File Size (MB)": file_size,
            })

    finally:
        con.close()

    return pd.DataFrame(
        results,
        columns=[
            "Dataset",
            "Records",
            "File Size (MB)",
        ]
    )


# ============================================================
# DISTINCT PHYSICAL SITE COUNTS
# ============================================================

@st.cache_data(
    show_spinner="Checking monitoring site counts..."
)
def get_temporal_site_statistics():
    """
    Calculate distinct physical monitoring sites.

    Physical site identity is defined by:

        state_code
        county_code
        site_num

    POC is not included because multiple POCs
    can belong to the same physical monitoring site.
    """

    datasets = {
        "2024 Strict UTC Training": STRICT_UTC_TRAIN,
        "2025 Shared Sites Test": METHOD_CONSISTENT_SHARED_TEST,
        "2025 New Sites Test": METHOD_CONSISTENT_NEW_TEST,
    }

    con = duckdb.connect(":memory:")

    results = []

    try:
        for dataset_name, path in datasets.items():

            if not path.exists():
                continue

            query_path = str(path).replace("\\", "/")

            count = con.execute(
                """
                SELECT COUNT(*)
                FROM (
                    SELECT DISTINCT
                        state_code,
                        county_code,
                        site_num
                    FROM read_parquet(?)
                ) AS physical_sites
                """,
                [query_path]
            ).fetchone()[0]

            results.append({
                "Dataset": dataset_name,
                "Physical Monitoring Sites": count,
            })

    finally:
        con.close()

    return pd.DataFrame(
        results,
        columns=[
            "Dataset",
            "Physical Monitoring Sites",
        ]
    )
