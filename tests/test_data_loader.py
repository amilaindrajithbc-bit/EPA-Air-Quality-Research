
import duckdb
import pandas as pd
import pytest

from src.data import data_loader


# ============================================================
# FIXTURE: CLEAR STREAMLIT CACHE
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
# HELPER: CREATE TEST PARQUET FILES
# ============================================================

def create_test_parquet(file_path, rows):
    con = duckdb.connect(":memory:")

    try:
        df = pd.DataFrame(rows)
        con.register("test_dataframe", df)

        con.execute(
            "COPY test_dataframe TO ? (FORMAT PARQUET)",
            [str(file_path)]
        )

    finally:
        con.close()


# ============================================================
# CURRENT CONFIGURATION REFERENCES
# ============================================================

REQUIRED_PATHS = [
    "STRICT_UTC_TRAIN",
    "METHOD_CONSISTENT_SHARED_TEST",
    "METHOD_CONSISTENT_NEW_TEST",
    "METHOD_FILTERED_2024",
    "METHOD_FILTERED_2025",
    "MODEL_METRICS",
    "CONCENTRATION_METRICS",
]

OPTIONAL_PATHS = [
    "PREDICTION_ERROR_METRICS",
    "SITE_METRICS",
    "EXTREME_OBSERVATIONS",
]


# ============================================================
# TEST 1: ALL REQUIRED INPUT FILES EXIST
# ============================================================

def test_validate_input_files_all_required_exist(
    tmp_path, monkeypatch
):

    for name in REQUIRED_PATHS:
        path = tmp_path / f"{name}.dat"
        path.touch()
        monkeypatch.setattr(data_loader, name, path)

    # Supplementary reports are optional.
    for name in OPTIONAL_PATHS:
        monkeypatch.setattr(
            data_loader,
            name,
            tmp_path / f"missing_{name}.csv"
        )

    assert data_loader.validate_input_files() == []


# ============================================================
# TEST 2: MISSING REQUIRED INPUT FILE
# ============================================================

def test_validate_input_files_missing_required_file(
    tmp_path, monkeypatch
):

    paths = {}

    for name in REQUIRED_PATHS:
        path = tmp_path / f"{name}.dat"
        paths[name] = path
        monkeypatch.setattr(data_loader, name, path)

    for name, path in paths.items():
        if name != "STRICT_UTC_TRAIN":
            path.touch()

    result = data_loader.validate_input_files()

    assert result == [
        str(paths["STRICT_UTC_TRAIN"])
    ]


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

    test_data.to_csv(csv_file, index=False)

    result = data_loader.load_csv(str(csv_file))

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2

    assert list(result.columns) == [
        "model", "MAE", "RMSE"
    ]

    assert result.iloc[0]["model"] == "Ridge"


# ============================================================
# TEST 4: MISSING CSV RETURNS EMPTY DATAFRAME
# ============================================================

def test_load_csv_missing_file_returns_empty_dataframe(
    tmp_path
):

    missing_csv = tmp_path / "missing.csv"

    result = data_loader.load_csv(str(missing_csv))

    assert isinstance(result, pd.DataFrame)
    assert result.empty


# ============================================================
# TEST 5: DATASET STATISTICS
# ============================================================

def test_get_dataset_statistics(
    tmp_path, monkeypatch
):

    train_file = tmp_path / "strict_train.parquet"
    shared_file = tmp_path / "shared_test.parquet"

    create_test_parquet(
        train_file,
        {"target_pm25": [5.2, 6.3, 7.1]}
    )

    create_test_parquet(
        shared_file,
        {"target_pm25": [8.1, 9.2]}
    )

    monkeypatch.setattr(
        data_loader, "STRICT_UTC_TRAIN", train_file
    )

    monkeypatch.setattr(
        data_loader,
        "METHOD_CONSISTENT_SHARED_TEST",
        shared_file
    )

    monkeypatch.setattr(
        data_loader,
        "METHOD_CONSISTENT_NEW_TEST",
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

    assert list(result.columns) == [
        "Dataset",
        "Records",
        "File Size (MB)",
    ]

    train_result = result[
        result["Dataset"] == "2024 Strict UTC Training"
    ]

    shared_result = result[
        result["Dataset"] == "2025 Shared Sites Test"
    ]

    assert len(train_result) == 1
    assert len(shared_result) == 1

    assert train_result.iloc[0]["Records"] == 3
    assert shared_result.iloc[0]["Records"] == 2

    assert train_result.iloc[0]["File Size (MB)"] >= 0
    assert shared_result.iloc[0]["File Size (MB)"] >= 0


# ============================================================
# TEST 6: DATASET STATISTICS WITH NO FILES
# ============================================================

def test_get_dataset_statistics_no_files(
    tmp_path, monkeypatch
):

    names = [
        "STRICT_UTC_TRAIN",
        "METHOD_CONSISTENT_SHARED_TEST",
        "METHOD_CONSISTENT_NEW_TEST",
        "METHOD_FILTERED_2024",
        "METHOD_FILTERED_2025",
    ]

    for name in names:
        monkeypatch.setattr(
            data_loader,
            name,
            tmp_path / f"missing_{name}.parquet"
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
# TEST 7: PHYSICAL MONITORING SITE COUNTS
# ============================================================

def test_get_temporal_site_statistics(
    tmp_path, monkeypatch
):

    train_file = tmp_path / "strict_train_sites.parquet"
    shared_file = tmp_path / "shared_sites.parquet"
    new_file = tmp_path / "new_sites.parquet"

    # Two physical sites in training.
    create_test_parquet(
        train_file,
        {
            "state_code": [1, 1, 1, 2],
            "county_code": [10, 10, 10, 20],
            "site_num": [100, 100, 100, 200],
        }
    )

    # Two physical sites in shared-site testing.
    create_test_parquet(
        shared_file,
        {
            "state_code": [1, 1, 3],
            "county_code": [10, 10, 30],
            "site_num": [100, 100, 300],
        }
    )

    # One physical site in new-site testing.
    create_test_parquet(
        new_file,
        {
            "state_code": [4, 4],
            "county_code": [40, 40],
            "site_num": [400, 400],
        }
    )

    monkeypatch.setattr(
        data_loader, "STRICT_UTC_TRAIN", train_file
    )

    monkeypatch.setattr(
        data_loader,
        "METHOD_CONSISTENT_SHARED_TEST",
        shared_file
    )

    monkeypatch.setattr(
        data_loader,
        "METHOD_CONSISTENT_NEW_TEST",
        new_file
    )

    result = data_loader.get_temporal_site_statistics()

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3

    assert list(result.columns) == [
        "Dataset",
        "Physical Monitoring Sites",
    ]

    actual_counts = dict(
        zip(
            result["Dataset"],
            result["Physical Monitoring Sites"]
        )
    )

    assert actual_counts == {
        "2024 Strict UTC Training": 2,
        "2025 Shared Sites Test": 2,
        "2025 New Sites Test": 1,
    }


# ============================================================
# TEST 8: SITE STATISTICS WITH NO FILES
# ============================================================

def test_get_temporal_site_statistics_missing_files(
    tmp_path, monkeypatch
):

    names = [
        "STRICT_UTC_TRAIN",
        "METHOD_CONSISTENT_SHARED_TEST",
        "METHOD_CONSISTENT_NEW_TEST",
    ]

    for name in names:
        monkeypatch.setattr(
            data_loader,
            name,
            tmp_path / f"missing_{name}.parquet"
        )

    result = data_loader.get_temporal_site_statistics()

    assert isinstance(result, pd.DataFrame)
    assert result.empty

    assert list(result.columns) == [
        "Dataset",
        "Physical Monitoring Sites",
    ]
