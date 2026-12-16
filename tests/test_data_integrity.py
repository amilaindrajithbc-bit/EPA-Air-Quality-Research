
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MATCHED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "matched_temporal_dataset_method_consistent"
)

STRICT_TRAIN_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_transfer_2025_utc_strict"
    / "train_2024_before_2025_utc_cutoff.parquet"
)

UTC_CUTOFF = "2025-01-01 06:00:00"

EXPECTED_ROWS = {
    "2024_training": 7_650_989,
    "2025_shared": 7_627_383,
    "2025_new": 311_563,
    "strict_utc_training": 7_650_461,
}

DATASETS = [
    (
        "2024_training",
        MATCHED_DIR / "matched_train_2024.parquet",
    ),
    (
        "2025_shared",
        MATCHED_DIR / "matched_test_2025_shared.parquet",
    ),
    (
        "2025_new",
        MATCHED_DIR / "matched_test_2025_new.parquet",
    ),
    (
        "strict_utc_training",
        STRICT_TRAIN_FILE,
    ),
]


def audit_dataset(file_path):
    """Return independent integrity checks for a temporal Parquet file."""

    with duckdb.connect() as con:
        result = con.execute(
            """
            SELECT
                COUNT(*) AS total_rows,

                COUNT(*) FILTER (
                    WHERE target_pm25 IS NULL
                       OR lag_pm25 IS NULL
                       OR target_pm25 < 0
                       OR lag_pm25 < 0
                ) AS invalid_measurements,

                COUNT(*) FILTER (
                    WHERE target_timestamp_gmt IS NULL
                       OR lag_timestamp_gmt IS NULL
                ) AS missing_timestamps,

                COUNT(*) FILTER (
                    WHERE target_timestamp_gmt - lag_timestamp_gmt
                          <> INTERVAL '1 hour'
                ) AS invalid_time_pairs,

                COUNT(*) FILTER (
                    WHERE target_method_code IS NULL
                       OR lag_method_code IS NULL
                       OR target_method_code
                          <> lag_method_code
                ) AS method_code_errors,

                COUNT(*) FILTER (
                    WHERE state_code IS NULL
                       OR county_code IS NULL
                       OR site_num IS NULL
                       OR poc IS NULL
                ) AS missing_site_identifiers

            FROM read_parquet(?)
            """,
            [str(file_path)],
        ).fetchone()

    return {
        "total_rows": result[0],
        "invalid_measurements": result[1],
        "missing_timestamps": result[2],
        "invalid_time_pairs": result[3],
        "method_code_errors": result[4],
        "missing_site_identifiers": result[5],
    }


@pytest.mark.parametrize(
    "dataset_name,file_path",
    DATASETS,
    ids=[item[0] for item in DATASETS],
)
def test_temporal_dataset_exists(dataset_name, file_path):
    assert file_path.exists(), (
        f"{dataset_name} dataset is missing: {file_path}"
    )


@pytest.mark.parametrize(
    "dataset_name,file_path",
    DATASETS,
    ids=[item[0] for item in DATASETS],
)
def test_temporal_dataset_integrity(dataset_name, file_path):
    assert file_path.exists(), f"Missing dataset: {file_path}"

    audit = audit_dataset(file_path)

    assert audit["total_rows"] == EXPECTED_ROWS[dataset_name]
    assert audit["invalid_measurements"] == 0
    assert audit["missing_timestamps"] == 0
    assert audit["invalid_time_pairs"] == 0
    assert audit["method_code_errors"] == 0
    assert audit["missing_site_identifiers"] == 0


def test_strict_utc_training_has_no_future_observations():

    with duckdb.connect() as con:
        result = con.execute(
            """
            SELECT
                COUNT(*) FILTER (
                    WHERE target_timestamp_gmt >= CAST(? AS TIMESTAMP)
                ),
                MAX(target_timestamp_gmt)
            FROM read_parquet(?)
            """,
            [
                UTC_CUTOFF,
                str(STRICT_TRAIN_FILE),
            ],
        ).fetchone()

    rows_at_or_after_cutoff, last_training_timestamp = result

    assert rows_at_or_after_cutoff == 0

    assert str(last_training_timestamp) < UTC_CUTOFF
