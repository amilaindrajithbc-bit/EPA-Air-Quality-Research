
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PRIMARY_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "matched_temporal_dataset_method_consistent"
)

SENSITIVITY_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "request_exclusion_sensitivity_method_consistent"
)

REQUEST_EXCLUSION_CODES = [
    "RA", "RB", "RC", "RD", "RE",
    "RF", "RG", "RH", "RI", "RJ",
    "RK", "RL", "RM", "RN", "RO",
    "RP", "RQ", "RR", "RS", "RT",
]

DATASETS = [
    {
        "name": "2024",
        "primary": PRIMARY_DIR / "matched_train_2024.parquet",
        "sensitivity": SENSITIVITY_DIR / "2024_request_exclusion_filtered.parquet",
        "primary_rows": 7_650_989,
        "excluded_rows": 12_102,
        "sensitivity_rows": 7_638_887,
    },
    {
        "name": "2025_shared",
        "primary": PRIMARY_DIR / "matched_test_2025_shared.parquet",
        "sensitivity": SENSITIVITY_DIR / "shared_request_exclusion_filtered.parquet",
        "primary_rows": 7_627_383,
        "excluded_rows": 2_086,
        "sensitivity_rows": 7_625_297,
    },
    {
        "name": "2025_new",
        "primary": PRIMARY_DIR / "matched_test_2025_new.parquet",
        "sensitivity": SENSITIVITY_DIR / "new_request_exclusion_filtered.parquet",
        "primary_rows": 311_563,
        "excluded_rows": 508,
        "sensitivity_rows": 311_055,
    },
]


def count_rows(con, file_path):
    return con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(file_path)],
    ).fetchone()[0]


def count_request_exclusion_pairs(con, file_path):

    placeholders = ", ".join(
        ["?"] * len(REQUEST_EXCLUSION_CODES)
    )

    query = f"""
        SELECT COUNT(*)
        FROM read_parquet(?)
        WHERE
            UPPER(TRIM(COALESCE(target_qualifier, '')))
                IN ({placeholders})
            OR
            UPPER(TRIM(COALESCE(lag_qualifier, '')))
                IN ({placeholders})
    """

    parameters = (
        [str(file_path)]
        + REQUEST_EXCLUSION_CODES
        + REQUEST_EXCLUSION_CODES
    )

    return con.execute(query, parameters).fetchone()[0]


@pytest.mark.parametrize(
    "dataset",
    DATASETS,
    ids=[item["name"] for item in DATASETS],
)
def test_sensitivity_dataset_exists(dataset):

    assert dataset["primary"].exists()
    assert dataset["sensitivity"].exists()


@pytest.mark.parametrize(
    "dataset",
    DATASETS,
    ids=[item["name"] for item in DATASETS],
)
def test_request_exclusion_row_reconciliation(dataset):

    with duckdb.connect() as con:

        primary_count = count_rows(
            con,
            dataset["primary"],
        )

        sensitivity_count = count_rows(
            con,
            dataset["sensitivity"],
        )

    assert primary_count == dataset["primary_rows"]

    assert sensitivity_count == dataset["sensitivity_rows"]

    assert (
        primary_count - sensitivity_count
        == dataset["excluded_rows"]
    )


@pytest.mark.parametrize(
    "dataset",
    DATASETS,
    ids=[item["name"] for item in DATASETS],
)
def test_no_request_exclusion_pairs_remain(dataset):

    with duckdb.connect() as con:

        remaining_pairs = count_request_exclusion_pairs(
            con,
            dataset["sensitivity"],
        )

    assert remaining_pairs == 0


@pytest.mark.parametrize(
    "dataset",
    DATASETS,
    ids=[item["name"] for item in DATASETS],
)
def test_sensitivity_method_codes_are_consistent(dataset):

    with duckdb.connect() as con:

        errors = con.execute(
            """
            SELECT COUNT(*)
            FROM read_parquet(?)
            WHERE target_method_code IS NULL
               OR lag_method_code IS NULL
               OR target_method_code <> lag_method_code
            """,
            [str(dataset["sensitivity"])],
        ).fetchone()[0]

    assert errors == 0
