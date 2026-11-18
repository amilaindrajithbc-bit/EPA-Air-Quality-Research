
import time
from pathlib import Path

import pandas as pd
import psutil
import streamlit as st

from src.utils.config import (
    TEMPORAL_TRAIN,
    TEMPORAL_SHARED_TEST,
    TEMPORAL_NEW_TEST,
    METHOD_FILTERED_2024,
    METHOD_FILTERED_2025,
)

from src.data.data_loader import (
    get_dataset_statistics,
    get_temporal_site_statistics,
)

from src.data.data_explorer import (
    get_date_coverage,
    get_locations,
    get_measurement_range,
    get_summary,
    get_daily_trend,
    get_hourly_trend,
    get_observations,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "reports" / "software_testing"

OUTPUT_FILE = OUTPUT_DIR / "performance_benchmark_results.csv"

DATASETS = {
    "2024": METHOD_FILTERED_2024,
    "2025": METHOD_FILTERED_2025,
}

process = psutil.Process()


# ============================================================
# 2. BENCHMARK FUNCTION
# ============================================================

results = []


def benchmark_function(test_name, function, *args):
    """
    Measure first execution and repeated execution.

    First execution:
        Cache is cleared before measurement.

    Repeated execution:
        Same function and arguments are used again.

    Memory:
        Records process RSS before and after each execution.
        This is not a measurement of peak memory.
    """

    try:

        # Clear the Streamlit cache for this function.
        if hasattr(function, "clear"):
            function.clear()

        # ----------------------------------------------------
        # FIRST EXECUTION
        # ----------------------------------------------------

        memory_before = process.memory_info().rss / (1024 ** 2)

        start_time = time.perf_counter()

        first_result = function(*args)

        first_time = time.perf_counter() - start_time

        memory_after = process.memory_info().rss / (1024 ** 2)

        first_memory_change = memory_after - memory_before

        # ----------------------------------------------------
        # REPEATED EXECUTION
        # ----------------------------------------------------

        memory_before_warm = process.memory_info().rss / (1024 ** 2)

        start_time = time.perf_counter()

        second_result = function(*args)

        second_time = time.perf_counter() - start_time

        memory_after_warm = process.memory_info().rss / (1024 ** 2)

        warm_memory_change = memory_after_warm - memory_before_warm

        # ----------------------------------------------------
        # RESULT VALIDATION
        # ----------------------------------------------------

        if isinstance(first_result, pd.DataFrame):
            result_rows = len(first_result)
        else:
            result_rows = None

        results.append({
            "Test": test_name,
            "Status": "PASS",
            "First Execution (seconds)": round(first_time, 4),
            "Repeated Execution (seconds)": round(second_time, 4),
            "First Execution RSS Change (MB)": round(
                first_memory_change, 2
            ),
            "Repeated Execution RSS Change (MB)": round(
                warm_memory_change, 2
            ),
            "Result Rows": result_rows,
        })

        st.success(
            f"{test_name} completed successfully."
        )

    except Exception as error:

        results.append({
            "Test": test_name,
            "Status": f"FAILED: {error}",
            "First Execution (seconds)": None,
            "Repeated Execution (seconds)": None,
            "First Execution RSS Change (MB)": None,
            "Repeated Execution RSS Change (MB)": None,
            "Result Rows": None,
        })

        st.error(f"{test_name} failed: {error}")


# ============================================================
# 3. APPLICATION HEADER
# ============================================================

st.set_page_config(
    page_title="EPA Performance Benchmark",
    page_icon="📊",
    layout="wide",
)

st.title("EPA PM2.5 Performance Benchmark")

st.caption(
    "Performance evaluation of DuckDB queries, "
    "Parquet datasets and Streamlit caching."
)

st.warning(
    "This benchmark reads the existing research datasets. "
    "It does not modify the Parquet files or application code."
)

st.write(
    "The benchmark records first execution time, repeated "
    "execution time and process memory changes."
)


# ============================================================
# 4. VALIDATE DATASETS
# ============================================================

st.header("1. Dataset Validation")

missing_files = [
    str(path)
    for path in [
        TEMPORAL_TRAIN,
        TEMPORAL_SHARED_TEST,
        TEMPORAL_NEW_TEST,
        METHOD_FILTERED_2024,
        METHOD_FILTERED_2025,
    ]
    if not path.exists()
]

if missing_files:

    st.error("The following research files are missing:")

    for file_path in missing_files:
        st.write(file_path)

    st.stop()

st.success("All five research Parquet files are available.")


# ============================================================
# 5. DATASET STATISTICS
# ============================================================

st.header("2. Dataset Statistics")

st.write(
    "Measuring record counts across the research datasets."
)

benchmark_function(
    "Dataset Statistics",
    get_dataset_statistics,
)


# ============================================================
# 6. PHYSICAL SITE STATISTICS
# ============================================================

st.header("3. Physical Monitoring Site Statistics")

benchmark_function(
    "Physical Site Statistics",
    get_temporal_site_statistics,
)


# ============================================================
# 7. DATA EXPLORER BENCHMARKS
# ============================================================

st.header("4. Data Explorer Query Performance")

for year, dataset_path in DATASETS.items():

    st.subheader(f"{year} EPA Dataset")

    path_string = str(dataset_path)

    # --------------------------------------------------------
    # DATE COVERAGE
    # --------------------------------------------------------

    st.write("Testing date coverage...")

    benchmark_function(
        f"{year} - Date Coverage",
        get_date_coverage,
        path_string,
    )

    # Obtain date coverage for subsequent tests.
    coverage = get_date_coverage(path_string)

    if coverage.empty or pd.isna(coverage.iloc[0]["min_date"]):

        st.warning(
            f"No usable date coverage found for {year}. "
            "Remaining tests for this dataset are skipped."
        )

        continue

    start_date = pd.Timestamp(
        coverage.iloc[0]["min_date"]
    ).strftime("%Y-%m-%d")

    end_date = pd.Timestamp(
        coverage.iloc[0]["max_date"]
    ).strftime("%Y-%m-%d")

    selected_sites = []

    # --------------------------------------------------------
    # LOCATION RETRIEVAL
    # --------------------------------------------------------

    st.write("Testing monitoring location retrieval...")

    benchmark_function(
        f"{year} - Location Retrieval",
        get_locations,
        path_string,
    )

    # --------------------------------------------------------
    # MEASUREMENT RANGE
    # --------------------------------------------------------

    st.write("Testing measurement range...")

    benchmark_function(
        f"{year} - Measurement Range",
        get_measurement_range,
        path_string,
        start_date,
        end_date,
        selected_sites,
    )

    measurement_range = get_measurement_range(
        path_string,
        start_date,
        end_date,
        selected_sites,
    )

    if (
        measurement_range.empty
        or pd.isna(measurement_range.iloc[0]["min_value"])
    ):

        st.warning(
            f"No numeric measurements found for {year}."
        )

        continue

    min_value = float(
        measurement_range.iloc[0]["min_value"]
    )

    max_value = float(
        measurement_range.iloc[0]["max_value"]
    )

    # --------------------------------------------------------
    # SUMMARY STATISTICS
    # --------------------------------------------------------

    st.write("Testing summary statistics...")

    benchmark_function(
        f"{year} - Summary Statistics",
        get_summary,
        path_string,
        start_date,
        end_date,
        selected_sites,
        min_value,
        max_value,
    )

    # --------------------------------------------------------
    # DAILY TREND
    # --------------------------------------------------------

    st.write("Testing daily trend...")

    benchmark_function(
        f"{year} - Daily Trend",
        get_daily_trend,
        path_string,
        start_date,
        end_date,
        selected_sites,
        min_value,
        max_value,
    )

    # --------------------------------------------------------
    # HOURLY TREND
    # --------------------------------------------------------

    st.write("Testing hourly trend...")

    benchmark_function(
        f"{year} - Hourly Trend",
        get_hourly_trend,
        path_string,
        start_date,
        end_date,
        selected_sites,
        min_value,
        max_value,
    )

    # --------------------------------------------------------
    # OBSERVATION PAGINATION
    # --------------------------------------------------------

    st.write("Testing observation pagination...")

    benchmark_function(
        f"{year} - Observation Pagination",
        get_observations,
        path_string,
        start_date,
        end_date,
        selected_sites,
        min_value,
        max_value,
        0,
        100,
    )


# ============================================================
# 8. SAVE RESULTS
# ============================================================

st.header("5. Benchmark Results")

results_df = pd.DataFrame(results)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
)

st.dataframe(
    results_df,
    hide_index=True,
    width="stretch",
)

successful_tests = (
    results_df["Status"] == "PASS"
).sum()

failed_tests = len(results_df) - successful_tests

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Tests",
    len(results_df),
)

col2.metric(
    "Successful Tests",
    int(successful_tests),
)

col3.metric(
    "Failed Tests",
    int(failed_tests),
)

st.success(
    f"Benchmark results saved to: {OUTPUT_FILE}"
)

st.download_button(
    label="Download Performance Results",
    data=results_df.to_csv(index=False).encode("utf-8"),
    file_name="performance_benchmark_results.csv",
    mime="text/csv",
)

st.caption(
    "Note: RSS changes represent process memory differences "
    "before and after each execution, not peak memory usage. "
    "Repeated execution is intended to assess Streamlit caching."
)
