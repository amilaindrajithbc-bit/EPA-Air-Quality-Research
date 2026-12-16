
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CUTOFF = "2025-01-01 06:00:00"

TRAIN_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_transfer_2025_utc_strict"
    / "train_2024_before_2025_utc_cutoff.parquet"
)

TEST_FILES = [
    (
        "2025_shared",
        PROJECT_ROOT
        / "data"
        / "processed"
        / "matched_temporal_dataset_method_consistent"
        / "matched_test_2025_shared.parquet",
        7_627_383,
        "2025-01-01 06:00:00",
        "2026-01-01 09:00:00",
    ),
    (
        "2025_new",
        PROJECT_ROOT
        / "data"
        / "processed"
        / "matched_temporal_dataset_method_consistent"
        / "matched_test_2025_new.parquet",
        311_563,
        "2025-01-01 06:00:00",
        "2026-01-01 08:00:00",
    ),
]


def get_timestamp_summary(file_path):

    with duckdb.connect() as con:
        return con.execute(
            """
            SELECT
                COUNT(*),
                MIN(target_timestamp_gmt),
                MAX(target_timestamp_gmt),
                COUNT(*) FILTER (
                    WHERE target_timestamp_gmt IS NULL
                )
            FROM read_parquet(?)
            """,
            [str(file_path)],
        ).fetchone()


def test_strict_training_file_exists():
    assert TRAIN_FILE.exists()


def test_training_rows_precede_utc_cutoff():

    rows, earliest, latest, missing = get_timestamp_summary(
        TRAIN_FILE
    )

    assert rows == 7_650_461
    assert missing == 0
    assert str(latest) == "2025-01-01 05:26:00"
    assert str(latest) < CUTOFF


def test_training_has_no_rows_at_or_after_cutoff():

    with duckdb.connect() as con:
        count = con.execute(
            """
            SELECT COUNT(*)
            FROM read_parquet(?)
            WHERE target_timestamp_gmt >= CAST(? AS TIMESTAMP)
            """,
            [str(TRAIN_FILE), CUTOFF],
        ).fetchone()[0]

    assert count == 0


@pytest.mark.parametrize(
    "name,file_path,expected_rows,expected_min,expected_max",
    TEST_FILES,
    ids=[item[0] for item in TEST_FILES],
)
def test_test_dataset_starts_at_or_after_cutoff(
    name,
    file_path,
    expected_rows,
    expected_min,
    expected_max,
):

    assert file_path.exists()

    rows, earliest, latest, missing = get_timestamp_summary(
        file_path
    )

    assert rows == expected_rows
    assert missing == 0
    assert str(earliest) == expected_min
    assert str(earliest) >= CUTOFF
    assert str(latest) == expected_max


@pytest.mark.parametrize(
    "name,file_path,expected_rows,expected_min,expected_max",
    TEST_FILES,
    ids=[item[0] for item in TEST_FILES],
)
def test_all_test_observations_are_at_or_after_cutoff(
    name,
    file_path,
    expected_rows,
    expected_min,
    expected_max,
):

    with duckdb.connect() as con:
        count = con.execute(
            """
            SELECT COUNT(*)
            FROM read_parquet(?)
            WHERE target_timestamp_gmt >= CAST(? AS TIMESTAMP)
            """,
            [str(file_path), CUTOFF],
        ).fetchone()[0]

    assert count == expected_rows
