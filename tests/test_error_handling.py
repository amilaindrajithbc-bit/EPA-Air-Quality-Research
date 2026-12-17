import duckdb
import pytest

from src.data import data_explorer


# ------------------------------------------------------------
# TEST DATASET CREATION
# ------------------------------------------------------------

def create_test_parquet(file_path, records=None):
    """Create a small Parquet dataset for testing."""

    if records is None:
        records = []

    con = duckdb.connect(":memory:")

    try:
        con.execute("""
            CREATE TABLE test_data (
                "State Code" VARCHAR,
                "County Code" VARCHAR,
                "Site Num" VARCHAR,
                "State Name" VARCHAR,
                "County Name" VARCHAR,
                "Latitude" VARCHAR,
                "Longitude" VARCHAR,
                "Date Local" VARCHAR,
                "Time Local" VARCHAR,
                "Date GMT" VARCHAR,
                "Time GMT" VARCHAR,
                "Sample Measurement" VARCHAR,
                "Units of Measure" VARCHAR,
                "Qualifier" VARCHAR,
                "Method Code" VARCHAR,
                "Method Name" VARCHAR
            )
        """)

        if records:
            con.executemany("""
                INSERT INTO test_data VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?
                )
            """, records)

        safe_path = str(file_path).replace("'", "''")

        con.execute(
            f"COPY test_data TO '{safe_path}' (FORMAT PARQUET)"
        )

    finally:
        con.close()


@pytest.fixture
def sample_parquet(tmp_path):
    """Create a small dataset containing valid and invalid measurements."""

    file_path = tmp_path / "sample_data.parquet"

    records = [
        (
            "35", "013", "0021",
            "State A", "County A",
            "34.0522", "-118.2437",
            "2024-01-01", "10:00",
            "2024-01-01", "18:00",
            "12.5", "Micrograms/cubic meter",
            "", "209", "Test Method"
        ),
        (
            "35", "013", "0021",
            "State A", "County A",
            "34.0522", "-118.2437",
            "2024-01-02", "11:00",
            "2024-01-02", "19:00",
            "invalid", "Micrograms/cubic meter",
            "", "209", "Test Method"
        ),
        (
            "36", "015", "0005",
            "State B", "County B",
            "36.7783", "-119.4179",
            "2024-01-03", "12:00",
            "2024-01-03", "20:00",
            "20.0", "Micrograms/cubic meter",
            "", "209", "Test Method"
        )
    ]

    create_test_parquet(file_path, records)

    return str(file_path)


@pytest.fixture
def empty_parquet(tmp_path):
    """Create an empty Parquet dataset with the expected schema."""

    file_path = tmp_path / "empty_data.parquet"

    create_test_parquet(file_path)

    return str(file_path)


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    """Prevent cached results from affecting individual tests."""

    cached_functions = [
        data_explorer.get_date_coverage,
        data_explorer.get_locations,
        data_explorer.get_measurement_range,
        data_explorer.get_summary,
        data_explorer.get_daily_trend,
        data_explorer.get_hourly_trend,
        data_explorer.get_observations
    ]

    for function in cached_functions:
        function.clear()

    yield

    for function in cached_functions:
        function.clear()


# ------------------------------------------------------------
# 1. MISSING FILE TESTS
# ------------------------------------------------------------

def test_missing_parquet_file_raises_error(tmp_path):

    missing_file = str(tmp_path / "missing.parquet")

    with pytest.raises(duckdb.Error):
        data_explorer.get_date_coverage(missing_file)


# ------------------------------------------------------------
# 2. EMPTY DATASET TESTS
# ------------------------------------------------------------

def test_empty_dataset_date_coverage(empty_parquet):

    result = data_explorer.get_date_coverage(empty_parquet)

    assert result.iloc[0]["total_records"] == 0
    assert result.iloc[0]["valid_measurements"] == 0


def test_empty_dataset_locations(empty_parquet):

    result = data_explorer.get_locations(empty_parquet)

    assert result.empty


def test_empty_dataset_summary(empty_parquet):

    result = data_explorer.get_summary(
        empty_parquet,
        "2024-01-01",
        "2024-12-31",
        [],
        0,
        100
    )

    assert result.iloc[0]["observations"] == 0
    assert result.iloc[0]["physical_sites"] == 0


def test_empty_dataset_daily_trend(empty_parquet):

    result = data_explorer.get_daily_trend(
        empty_parquet,
        "2024-01-01",
        "2024-12-31",
        [],
        0,
        100
    )

    assert result.empty


def test_empty_dataset_observations(empty_parquet):

    result = data_explorer.get_observations(
        empty_parquet,
        "2024-01-01",
        "2024-12-31",
        [],
        0,
        100,
        0,
        100
    )

    assert result.empty


# ------------------------------------------------------------
# 3. INVALID DATE RANGE TESTS
# ------------------------------------------------------------

def test_invalid_date_range_returns_empty_summary(sample_parquet):

    result = data_explorer.get_summary(
        sample_parquet,
        "2024-12-31",
        "2024-01-01",
        [],
        0,
        100
    )

    assert result.iloc[0]["observations"] == 0


def test_invalid_date_range_returns_empty_daily_trend(sample_parquet):

    result = data_explorer.get_daily_trend(
        sample_parquet,
        "2024-12-31",
        "2024-01-01",
        [],
        0,
        100
    )

    assert result.empty


# ------------------------------------------------------------
# 4. INVALID PAGINATION TESTS
# ------------------------------------------------------------

def test_negative_page_number_raises_error(sample_parquet):

    with pytest.raises(
        ValueError,
        match="Page number cannot be negative"
    ):
        data_explorer.get_observations(
            sample_parquet,
            "2024-01-01",
            "2024-12-31",
            [],
            0,
            100,
            -1,
            100
        )


def test_zero_page_size_raises_error(sample_parquet):

    with pytest.raises(
        ValueError,
        match="Page size must be greater than zero"
    ):
        data_explorer.get_observations(
            sample_parquet,
            "2024-01-01",
            "2024-12-31",
            [],
            0,
            100,
            0,
            0
        )


def test_negative_page_size_raises_error(sample_parquet):

    with pytest.raises(
        ValueError,
        match="Page size must be greater than zero"
    ):
        data_explorer.get_observations(
            sample_parquet,
            "2024-01-01",
            "2024-12-31",
            [],
            0,
            100,
            0,
            -10
        )


# ------------------------------------------------------------
# 5. INVALID MEASUREMENT TESTS
# ------------------------------------------------------------

def test_invalid_measurement_is_not_counted_as_valid(sample_parquet):

    result = data_explorer.get_date_coverage(sample_parquet)

    assert result.iloc[0]["total_records"] == 3
    assert result.iloc[0]["valid_measurements"] == 2


def test_invalid_measurement_is_excluded_from_summary(sample_parquet):

    result = data_explorer.get_summary(
        sample_parquet,
        "2024-01-01",
        "2024-12-31",
        [],
        0,
        100
    )

    assert result.iloc[0]["observations"] == 2
    assert result.iloc[0]["minimum_pm25"] == 12.5
    assert result.iloc[0]["maximum_pm25"] == 20.0


# ------------------------------------------------------------
# 6. SITE FILTER TEST
# ------------------------------------------------------------

def test_site_filter_returns_selected_physical_site(sample_parquet):

    result = data_explorer.get_summary(
        sample_parquet,
        "2024-01-01",
        "2024-12-31",
        ["35-013-0021"],
        0,
        100
    )

    assert result.iloc[0]["observations"] == 1
    assert result.iloc[0]["physical_sites"] == 1