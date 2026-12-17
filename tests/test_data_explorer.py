import duckdb
import pandas as pd
import pytest

from src.data.data_explorer import (
    get_date_coverage,
    get_locations,
    build_filters,
    get_measurement_range,
    get_summary,
    get_daily_trend,
    get_hourly_trend,
    get_observations,
)


# ============================================================
# 1. TEST DATA FIXTURE
# ============================================================

@pytest.fixture
def sample_parquet(tmp_path):
    """
    Create a small temporary Parquet dataset.

    Dataset contains:
    - 6 observations
    - 2 physical monitoring sites
    - 2 different dates
    - 5 valid numeric measurements
    - 1 non-numeric measurement
    - 1 negative measurement
    """

    data = {
        "State Code": [
            "01", "01", "01", "01", "01", "01"
        ],
        "County Code": [
            "001", "001", "003", "001", "003", "003"
        ],
        "Site Num": [
            "0001", "0001", "0002",
            "0001", "0002", "0002"
        ],
        "State Name": [
            "Alabama", "Alabama", "Alabama",
            "Alabama", "Alabama", "Alabama"
        ],
        "County Name": [
            "County A", "County A", "County B",
            "County A", "County B", "County B"
        ],
        "Latitude": [
            32.3668, 32.3668, 32.5000,
            32.3668, 32.5000, 32.5000
        ],
        "Longitude": [
            -86.3000, -86.3000, -86.4000,
            -86.3000, -86.4000, -86.4000
        ],
        "Date GMT": [
            "2024-01-01", "2024-01-01", "2024-01-01",
            "2024-01-02", "2024-01-02", "2024-01-02"
        ],
        "Time GMT": [
            "06:00", "07:00", "08:00",
            "06:00", "07:00", "08:00"
        ],
        "Date Local": [
            "2024-01-01",
            "2024-01-01",
            "2024-01-01",
            "2024-01-02",
            "2024-01-02",
            "2024-01-02"
        ],
        "Time Local": [
            "00:00", "01:00", "02:00",
            "00:00", "01:00", "02:00"
        ],
        "Sample Measurement": [
            "2.0", "4.0", "10.0",
            "-1.0", "6.0", "bad"
        ],
        "Units of Measure": [
            "Micrograms/cubic meter (LC)"
        ] * 6,
        "Qualifier": [
            None, None, None, None, None, None
        ],
        "Method Code": [
            "209", "209", "170",
            "209", "170", "170"
        ],
        "Method Name": [
            "Test Method A",
            "Test Method A",
            "Test Method B",
            "Test Method A",
            "Test Method B",
            "Test Method B"
        ]
    }

    df = pd.DataFrame(data)

    parquet_path = tmp_path / "sample_data.parquet"

    con = duckdb.connect(":memory:")

    try:
        con.register("fixture_df", df)

        output_path = str(parquet_path).replace("\\", "/")
        output_path = output_path.replace("'", "''")

        con.execute(
            f"""
            COPY fixture_df
            TO '{output_path}'
            (FORMAT PARQUET)
            """
        )

    finally:
        con.close()

    return str(parquet_path)


# ============================================================
# 2. CLEAR STREAMLIT CACHES
# ============================================================

@pytest.fixture(autouse=True)
def clear_streamlit_cache():

    cached_functions = [
        get_date_coverage,
        get_locations,
        get_measurement_range,
        get_summary,
        get_daily_trend,
        get_hourly_trend,
        get_observations,
    ]

    for function in cached_functions:
        function.clear()

    yield

    for function in cached_functions:
        function.clear()


# ============================================================
# 3. DATE COVERAGE TESTS
# ============================================================

def test_date_coverage(sample_parquet):

    result = get_date_coverage(sample_parquet)

    assert result.iloc[0]["total_records"] == 6
    assert result.iloc[0]["valid_measurements"] == 5

    assert pd.Timestamp(
        result.iloc[0]["min_date"]
    ).date() == pd.Timestamp("2024-01-01").date()

    assert pd.Timestamp(
        result.iloc[0]["max_date"]
    ).date() == pd.Timestamp("2024-01-02").date()


# ============================================================
# 4. MONITORING LOCATION TESTS
# ============================================================

def test_get_locations(sample_parquet):

    result = get_locations(sample_parquet)

    assert len(result) == 2
    assert "site_id" in result.columns

    assert set(result["site_id"]) == {
        "01-001-0001",
        "01-003-0002"
    }


# ============================================================
# 5. FILTER BUILDER TESTS
# ============================================================

def test_build_filters_without_selected_sites():

    where_clause, parameters = build_filters(
        "2024-01-01",
        "2024-01-02",
        [],
        -10,
        100
    )

    assert "BETWEEN ? AND ?" in where_clause
    assert " IN (" not in where_clause

    assert parameters == [
        "2024-01-01",
        "2024-01-02",
        -10,
        100
    ]


def test_build_filters_with_selected_sites():

    where_clause, parameters = build_filters(
        "2024-01-01",
        "2024-01-02",
        ["01-001-0001"],
        -10,
        100
    )

    assert " IN (?)" in where_clause

    assert parameters == [
        "2024-01-01",
        "2024-01-02",
        -10,
        100,
        "01-001-0001"
    ]


# ============================================================
# 6. MEASUREMENT RANGE TESTS
# ============================================================

def test_measurement_range(sample_parquet):

    result = get_measurement_range(
        sample_parquet,
        "2024-01-01",
        "2024-01-02",
        []
    )

    assert result.iloc[0]["min_value"] == -1.0
    assert result.iloc[0]["max_value"] == 10.0


# ============================================================
# 7. SUMMARY STATISTICS TESTS
# ============================================================

def test_summary_statistics(sample_parquet):

    result = get_summary(
        sample_parquet,
        "2024-01-01",
        "2024-01-02",
        [],
        -10,
        100
    )

    summary = result.iloc[0]

    assert summary["observations"] == 5
    assert summary["physical_sites"] == 2
    assert summary["mean_pm25"] == pytest.approx(4.2)
    assert summary["median_pm25"] == pytest.approx(4.0)
    assert summary["minimum_pm25"] == -1.0
    assert summary["maximum_pm25"] == 10.0


def test_summary_for_selected_site(sample_parquet):

    result = get_summary(
        sample_parquet,
        "2024-01-01",
        "2024-01-02",
        ["01-001-0001"],
        -10,
        100
    )

    summary = result.iloc[0]

    assert summary["observations"] == 3
    assert summary["physical_sites"] == 1
    assert summary["mean_pm25"] == pytest.approx(5 / 3)


# ============================================================
# 8. DAILY CONCENTRATION TREND TESTS
# ============================================================

def test_daily_trend(sample_parquet):

    result = get_daily_trend(
        sample_parquet,
        "2024-01-01",
        "2024-01-02",
        [],
        -10,
        100
    )

    assert len(result) == 2
    assert list(result["observations"]) == [3, 2]

    assert result.iloc[0]["average_pm25"] == pytest.approx(
        16 / 3
    )

    assert result.iloc[1]["average_pm25"] == pytest.approx(2.5)


# ============================================================
# 9. HOURLY CONCENTRATION TREND TESTS
# ============================================================

def test_hourly_trend(sample_parquet):

    result = get_hourly_trend(
        sample_parquet,
        "2024-01-01",
        "2024-01-02",
        [],
        -10,
        100
    )

    assert list(result["observation_hour"]) == [0, 1, 2]
    assert list(result["observations"]) == [2, 2, 1]

    assert result.iloc[0]["average_pm25"] == pytest.approx(0.5)
    assert result.iloc[1]["average_pm25"] == pytest.approx(5.0)
    assert result.iloc[2]["average_pm25"] == pytest.approx(10.0)


# ============================================================
# 10. OBSERVATION PAGINATION TESTS
# ============================================================

def test_observation_pagination(sample_parquet):

    page_1 = get_observations(
        sample_parquet,
        "2024-01-01",
        "2024-01-02",
        [],
        -10,
        100,
        0,
        2
    )

    page_2 = get_observations(
        sample_parquet,
        "2024-01-01",
        "2024-01-02",
        [],
        -10,
        100,
        1,
        2
    )

    assert len(page_1) == 2
    assert len(page_2) == 2

    assert page_1.iloc[0]["time_local"] == "00:00"
    assert page_1.iloc[1]["time_local"] == "01:00"
    assert page_2.iloc[0]["time_local"] == "02:00"
    assert page_2.iloc[1]["date_local"] == "2024-01-02"

    assert not page_1.equals(page_2)


def test_observation_column_names(sample_parquet):

    result = get_observations(
        sample_parquet,
        "2024-01-01",
        "2024-01-02",
        [],
        -10,
        100,
        0,
        5
    )

    expected_columns = [
        "state",
        "county",
        "state_code",
        "county_code",
        "site_num",
        "latitude",
        "longitude",
        "date_local",
        "time_local",
        "date_gmt",
        "time_gmt",
        "selected_date",
        "selected_time",
        "pm25",
        "units",
        "qualifier",
        "method_code",
        "method_name"
    ]

    assert result.columns.tolist() == expected_columns


# ============================================================
# 11. INVALID PAGINATION TESTS
# ============================================================

def test_negative_page_number(sample_parquet):

    with pytest.raises(
        ValueError,
        match="Page number cannot be negative"
    ):

        get_observations(
            sample_parquet,
            "2024-01-01",
            "2024-01-02",
            [],
            -10,
            100,
            -1,
            2
        )


def test_zero_page_size(sample_parquet):

    with pytest.raises(
        ValueError,
        match="Page size must be greater than zero"
    ):

        get_observations(
            sample_parquet,
            "2024-01-01",
            "2024-01-02",
            [],
            -10,
            100,
            0,
            0
        )


# ============================================================
# 12. EMPTY RESULT TESTS
# ============================================================

def test_empty_summary(sample_parquet):

    result = get_summary(
        sample_parquet,
        "2025-01-01",
        "2025-01-02",
        [],
        -10,
        100
    )

    summary = result.iloc[0]

    assert summary["observations"] == 0
    assert summary["physical_sites"] == 0
    assert pd.isna(summary["mean_pm25"])


def test_empty_daily_trend(sample_parquet):

    result = get_daily_trend(
        sample_parquet,
        "2025-01-01",
        "2025-01-02",
        [],
        -10,
        100
    )

    assert result.empty


def test_empty_observations(sample_parquet):

    result = get_observations(
        sample_parquet,
        "2025-01-01",
        "2025-01-02",
        [],
        -10,
        100,
        0,
        10
    )

    assert result.empty