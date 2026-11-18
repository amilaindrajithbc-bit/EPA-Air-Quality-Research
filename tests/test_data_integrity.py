
from pathlib import Path
import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_ROOT
    / "data/processed/temporal_dataset/temporal_train_2024.parquet"
)

SHARED_FILE = (
    PROJECT_ROOT
    / "data/processed/temporal_dataset/temporal_test_2025_shared_sites.parquet"
)

NEW_FILE = (
    PROJECT_ROOT
    / "data/processed/temporal_dataset/temporal_test_2025_new_sites.parquet"
)


def test_temporal_files_exist():
    assert TRAIN_FILE.exists()
    assert SHARED_FILE.exists()
    assert NEW_FILE.exists()


def test_temporal_training_row_count():
    con = duckdb.connect()
    result = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(TRAIN_FILE)]
    ).fetchone()[0]
    con.close()

    assert result == 7_814_382


def test_shared_site_row_count():
    con = duckdb.connect()
    result = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(SHARED_FILE)]
    ).fetchone()[0]
    con.close()

    assert result == 7_775_667


def test_new_site_row_count():
    con = duckdb.connect()
    result = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(NEW_FILE)]
    ).fetchone()[0]
    con.close()

    assert result == 315_784


def test_temporal_targets_are_non_negative():
    con = duckdb.connect()

    for file_path in [TRAIN_FILE, SHARED_FILE, NEW_FILE]:
        invalid_count = con.execute(
            """
            SELECT COUNT(*)
            FROM read_parquet(?)
            WHERE target_pm25 < 0 OR target_pm25 IS NULL
            """,
            [str(file_path)]
        ).fetchone()[0]

        assert invalid_count == 0

    con.close()
