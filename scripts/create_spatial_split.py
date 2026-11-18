
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "spatial_split"
)

OUTPUT_FILE = OUTPUT_DIR / "site_split_2024.csv"

TEST_SIZE = 0.20
RANDOM_STATE = 42


def main():
    print("=" * 70)
    print("CREATE SPATIAL TRAIN/TEST SPLIT")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Read distinct physical sites from 2024
    # --------------------------------------------------------

    con = duckdb.connect(database=":memory:")

    try:
        input_path = (
            str(INPUT_FILE).replace("\\", "/")
        )

        sites = con.execute(
            f"""
            SELECT DISTINCT
                TRY_CAST(TRIM("State Code") AS INTEGER)
                    AS state_code,
                TRY_CAST(TRIM("County Code") AS INTEGER)
                    AS county_code,
                TRY_CAST(TRIM("Site Num") AS INTEGER)
                    AS site_num
            FROM read_parquet('{input_path}')
            ORDER BY state_code, county_code, site_num
            """
        ).df()

    finally:
        con.close()

    # Validate site identifiers.
    if sites.isnull().any().any():
        raise ValueError(
            "Missing or invalid physical-site identifiers found."
        )

    sites = sites.drop_duplicates().reset_index(drop=True)

    total_sites = len(sites)

    print(f"Unique physical sites: {total_sites:,}")

    # --------------------------------------------------------
    # 2. Split physical sites, not individual records
    # --------------------------------------------------------

    train_sites, test_sites = train_test_split(
        sites,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    train_sites = train_sites.copy()
    test_sites = test_sites.copy()

    train_sites["split"] = "train"
    test_sites["split"] = "test"

    split_manifest = pd.concat(
        [train_sites, test_sites],
        ignore_index=True,
    )

    # --------------------------------------------------------
    # 3. Verify no physical site occurs in both groups
    # --------------------------------------------------------

    site_key = [
        "state_code",
        "county_code",
        "site_num",
    ]

    train_keys = set(
        map(
            tuple,
            train_sites[site_key].to_numpy(),
        )
    )

    test_keys = set(
        map(
            tuple,
            test_sites[site_key].to_numpy(),
        )
    )

    overlap = train_keys.intersection(test_keys)

    if overlap:
        raise RuntimeError(
            f"Leakage detected: {len(overlap)} sites occur "
            "in both training and test groups."
        )

    if len(split_manifest) != total_sites:
        raise RuntimeError(
            "Split manifest does not contain every physical site."
        )

    # --------------------------------------------------------
    # 4. Save the split manifest
    # --------------------------------------------------------

    split_manifest = split_manifest.sort_values(
        by=site_key
    ).reset_index(drop=True)

    split_manifest.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # 5. Report results
    # --------------------------------------------------------

    print("\nSPLIT SUMMARY")
    print("-" * 50)
    print(f"Total physical sites: {total_sites:,}")
    print(
        f"Training sites: {len(train_sites):,} "
        f"({len(train_sites) / total_sites:.2%})"
    )
    print(
        f"Test sites: {len(test_sites):,} "
        f"({len(test_sites) / total_sites:.2%})"
    )
    print(f"Random seed: {RANDOM_STATE}")
    print(f"Train/test site overlap: {len(overlap)}")

    print("\nVERIFICATION")
    print("-" * 50)
    print("Every physical site assigned once: PASS")
    print("No physical site in both groups: PASS")

    print(f"\nSaved split manifest:\n{OUTPUT_FILE}")

    print("\nNext step: verify the manifest before assigning rows.")


if __name__ == "__main__":
    main()
