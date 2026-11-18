
import duckdb
import pandas as pd
import pytest

from src.data import data_loader


# ============================================================
# FIXTURE: CLEAR STREAMLIT CACHE BEFORE AND AFTER EACH TEST
# ============================================================

@pytest.fixture(autouse=True)
def clear_streamlit_cache():

    data_loader.get_dataset_statistics.clear()
    data_loader.get_temporal_site_statistics.clear()
    data_loader.load_csv.clear()

    yield

    data_loader.get_dataset_statistics.clear()
    data_loader.get_temporal_site_statistics.clear()
    data_loader.load_csv.clear()


# ============================================================
# HELPER FUNCTION: CREATE TEST PARQUET FILES
# ============================================================

def create_test_parquet(file_path, rows):

    con = duckdb.connect(":memory:")

    try:

        df = pd.DataFrame(rows)

        con.register("test_dataframe", df)

        con.execute(
            """
            COPY test_dataframe
            TO ?
            (FORMAT PARQUET)
            """,
            [str(file_path)]
        )

    finally:

        con.close()


# ============================================================
# TEST 1: ALL INPUT FILES EXIST
# ============================================================

def test_validate_input_files_all_exist(tmp_path, monkeypatch):

    file_names = [
        "train.parquet",
        "shared.parquet",
        "new.parquet",
        "filtered_2024.parquet",
        "filtered_2025.parquet",
        "model.csv",
        "prediction.csv",
        "site.csv",
        "concentration.csv",
        "extreme.csv",
    ]

    paths = []

    for name in file_names:

        file_path = tmp_path / name
        file_path.touch()

        paths.append(file_path)

    constants = [
        "TEMPORAL_TRAIN",
        "TEMPORAL_SHARED_TEST",
        "TEMPORAL_NEW_TEST",
        "METHOD_FILTERED_2024",
        "METHOD_FILTERED_2025",
        "MODEL_METRICS",
        "PREDICTION_ERROR_METRICS",
        "SITE_METRICS",
        "CONCENTRATION_METRICS",
        "EXTREME_OBSERVATIONS",
    ]

    for constant, path in zip(constants, paths):

        monkeypatch.setattr(
            data_loader,
            constant,
            path
        )

    result = data_loader.validate_input_files()

    assert result == []


# ============================================================
# TEST 2: MISSING INPUT FILES
# ============================================================

def test_validate_input_files_missing(tmp_path, monkeypatch):

    missing_file = tmp_path / "missing.parquet"

    monkeypatch.setattr(
        data_loader,
        "TEMPORAL_TRAIN",
        missing_file
    )

    constants = [
        "TEMPORAL_SHARED_TEST",
        "TEMPORAL_NEW_TEST",
        "METHOD_FILTERED_2024",
        "METHOD_FILTERED_2025",
        "MODEL_METRICS",
        "PREDICTION_ERROR_METRICS",
        "SITE_METRICS",
        "CONCENTRATION_METRICS",
        "EXTREME_OBSERVATIONS",
    ]

    for constant in constants:

        file_path = tmp_path / f"{constant}.csv"
        file_path.touch()

        monkeypatch.setattr(
            data_loader,
            constant,
            file_path
        )

    result = data_loader.validate_input_files()

    assert len(result) == 1
    assert result[0] == str(missing_file)


# ============================================================
# TEST 3: LOAD CSV FILE
# ============================================================

def test_load_csv(tmp_path):

    csv_file = tmp_path / "test_metrics.csv"

    test_data = pd.DataFrame({
        "model": ["Ridge", "HistGradientBoosting"],
        "MAE": [4.21, 4.06],
        "RMSE": [8.42, 8.31],
    })

    test_data.to_csv(
        csv_file,
        index=False
    )

    result = data_loader.load_csv(str(csv_file))

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2

    assert list(result.columns) == [
        "model",
        "MAE",
        "RMSE",
    ]

    assert result.iloc[0]["model"] == "Ridge"


# ============================================================
# TEST 4: DATASET STATISTICS
# ============================================================

def test_get_dataset_statistics(tmp_path, monkeypatch):

    train_file = tmp_path / "train.parquet"
    shared_file = tmp_path / "shared.parquet"

    create_test_parquet(
        train_file,
        {
            "target_pm25": [5.2, 6.3, 7.1]
        }
    )

    create_test_parquet(
        shared_file,
        {
            "target_pm25": [8.1, 9.2]
        }
    )

    monkeypatch.setattr(
        data_loader,
        "TEMPORAL_TRAIN",
        train_file
    )

    monkeypatch.setattr(
        data_loader,
        "TEMPORAL_SHARED_TEST",
        shared_file
    )

    monkeypatch.setattr(
        data_loader,
        "TEMPORAL_NEW_TEST",
        tmp_path / "missing_new.parquet"
    )

    monkeypatch.setattr(
        data_loader,
        "METHOD_FILTERED_2024",
        tmp_path / "missing_2024.parquet"
    )

    monkeypatch.setattr(
        data_loader,
        "METHOD_FILTERED_2025",
        tmp_path / "missing_2025.parquet"
    )

    result = data_loader.get_dataset_statistics()

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2

    train_result = result[
        result["Dataset"] == "2024 Training"
    ]

    shared_result = result[
        result["Dataset"] == "2025 Shared Sites"
    ]

    assert train_result.iloc[0]["Records"] == 3
    assert shared_result.iloc[0]["Records"] == 2

    assert "File Size (MB)" in result.columns


# ============================================================
# TEST 5: DATASET STATISTICS WITH NO FILES
# ============================================================

def test_get_dataset_statistics_no_files(tmp_path, monkeypatch):

    constants = [
        "TEMPORAL_TRAIN",
        "TEMPORAL_SHARED_TEST",
        "TEMPORAL_NEW_TEST",
        "METHOD_FILTERED_2024",
        "METHOD_FILTERED_2025",
    ]

    for constant in constants:

        monkeypatch.setattr(
            data_loader,
            constant,
            tmp_path / f"{constant}.parquet"
        )

    result = data_loader.get_dataset_statistics()

    assert isinstance(result, pd.DataFrame)
    assert result.empty

    assert list(result.columns) == [
        "Dataset",
        "Records",
        "File Size (MB)",
    ]


# ============================================================
# TEST 6: PHYSICAL MONITORING SITE COUNTS
# ============================================================

def test_get_temporal_site_statistics(tmp_path, monkeypatch):

    train_file = tmp_path / "train_sites.parquet"
    shared_file = tmp_path / "shared_sites.parquet"
    new_file = tmp_path / "new_sites.parquet"

    # 2024 training: 2 distinct physical sites.
    # First site has multiple observations.
    create_test_parquet(
        train_file,
        {
            "state_key": [1, 1, 1, 2],
            "county_key": [10, 10, 10, 20],
            "site_key": [100, 100, 100, 200],
        }
    )

    # 2025 shared: 2 distinct physical sites.
    create_test_parquet(
        shared_file,
        {
            "state_key": [1, 1, 3],
            "county_key": [10, 10, 30],
            "site_key": [100, 100, 300],
        }
    )

    # 2025 new: 1 distinct physical site.
    create_test_parquet(
        new_file,
        {
            "state_key": [4, 4],
            "county_key": [40, 40],
            "site_key": [400, 400],
        }
    )

    monkeypatch.setattr(
        data_loader,
        "TEMPORAL_TRAIN",
        train_file
    )

    monkeypatch.setattr(
        data_loader,
        "TEMPORAL_SHARED_TEST",
        shared_file
    )

    monkeypatch.setattr(
        data_loader,
        "TEMPORAL_NEW_TEST",
        new_file
    )

    result = data_loader.get_temporal_site_statistics()

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3

    train_sites = result.loc[
        result["Dataset"] == "2024 Training",
        "Physical Monitoring Sites"
    ].iloc[0]

    shared_sites = result.loc[
        result["Dataset"] == "2025 Shared Sites",
        "Physical Monitoring Sites"
    ].iloc[0]

    new_sites = result.loc[
        result["Dataset"] == "2025 New Sites",
        "Physical Monitoring Sites"
    ].iloc[0]

    assert train_sites == 2
    assert shared_sites == 2
    assert new_sites == 1


# ============================================================
# TEST 7: SITE STATISTICS WITH NO FILES
# ============================================================

def test_get_temporal_site_statistics_missing_files(
    tmp_path,
    monkeypatch
):

    constants = [
        "TEMPORAL_TRAIN",
        "TEMPORAL_SHARED_TEST",
        "TEMPORAL_NEW_TEST",
    ]

    for constant in constants:

        monkeypatch.setattr(
            data_loader,
            constant,
            tmp_path / f"{constant}.parquet"
        )

    result = data_loader.get_temporal_site_statistics()

    assert isinstance(result, pd.DataFrame)
    assert result.empty

    assert list(result.columns) == [
        "Dataset",
        "Physical Monitoring Sites",
    ]

