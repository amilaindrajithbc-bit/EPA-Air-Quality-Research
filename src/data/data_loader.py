

import duckdb
import pandas as pd
import streamlit as st

from src.utils.config import (
    TEMPORAL_TRAIN,
    TEMPORAL_SHARED_TEST,
    TEMPORAL_NEW_TEST,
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
    Validate whether all required input files exist.

    Returns:
        list: Paths of missing files.
    """

    paths = [
        TEMPORAL_TRAIN,
        TEMPORAL_SHARED_TEST,
        TEMPORAL_NEW_TEST,
        METHOD_FILTERED_2024,
        METHOD_FILTERED_2025,
        MODEL_METRICS,
        PREDICTION_ERROR_METRICS,
        SITE_METRICS,
        CONCENTRATION_METRICS,
        EXTREME_OBSERVATIONS,
    ]

    missing = [
        str(path)
        for path in paths
        if not path.exists()
    ]

    return missing


# ============================================================
# LOAD CSV REPORTS
# ============================================================

@st.cache_data(show_spinner=False)
def load_csv(path_string):
    """
    Load a CSV file into a Pandas DataFrame.

    Args:
        path_string: CSV file path.

    Returns:
        pandas.DataFrame
    """

    return pd.read_csv(path_string)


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
    Calculate record counts and file sizes
    for the research datasets.

    DuckDB reads Parquet directly without loading
    the complete datasets into Pandas.

    Returns:
        pandas.DataFrame
    """

    datasets = {
        "2024 Training": TEMPORAL_TRAIN,
        "2025 Shared Sites": TEMPORAL_SHARED_TEST,
        "2025 New Sites": TEMPORAL_NEW_TEST,
        "2024 Method Filtered": METHOD_FILTERED_2024,
        "2025 Method Filtered": METHOD_FILTERED_2025,
    }

    con = duckdb.connect(":memory:")

    results = []

    try:

        for dataset_name, path in datasets.items():

            # Skip missing files.
            if not path.exists():
                continue

            query_path = str(path).replace("\\", "/")

            # Calculate record count.
            row_count = con.execute(
                """
                SELECT COUNT(*)
                FROM read_parquet(?)
                """,
                [query_path]
            ).fetchone()[0]

            # Calculate file size.
            file_size = round(
                path.stat().st_size / (1024 * 1024),
                2
            )

            results.append({
                "Dataset": dataset_name,
                "Records": row_count,
                "File Size (MB)": file_size
            })

    finally:

        con.close()

    # Explicit columns ensure correct structure
    # even when all input files are missing.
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

    Physical site identity uses three identifiers:

        state_key
        county_key
        site_key

    Returns:
        pandas.DataFrame
    """

    datasets = {
        "2024 Training": TEMPORAL_TRAIN,
        "2025 Shared Sites": TEMPORAL_SHARED_TEST,
        "2025 New Sites": TEMPORAL_NEW_TEST,
    }

    con = duckdb.connect(":memory:")

    results = []

    try:

        for dataset_name, path in datasets.items():

            # Skip missing files.
            if not path.exists():
                continue

            query_path = str(path).replace("\\", "/")

            # Count distinct physical monitoring sites.
            count = con.execute(
                """
                SELECT COUNT(*)
                FROM (
                    SELECT DISTINCT
                        state_key,
                        county_key,
                        site_key
                    FROM read_parquet(?)
                ) AS physical_sites
                """,
                [query_path]
            ).fetchone()[0]

            results.append({
                "Dataset": dataset_name,
                "Physical Monitoring Sites": count
            })

    finally:

        con.close()

    # Preserve expected columns when no files exist.
    return pd.DataFrame(
        results,
        columns=[
            "Dataset",
            "Physical Monitoring Sites",
        ]
    )
