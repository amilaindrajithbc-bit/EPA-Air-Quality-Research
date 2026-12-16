
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "spatial_region_folds"
)

MANIFEST_FILE = (
    OUTPUT_DIR / "epa_region_fold_manifest_2024.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "epa_region_fold_summary_2024.csv"
)

EXCLUDED_FILE = (
    OUTPUT_DIR / "excluded_non_us_sites_2024.csv"
)

VERIFICATION_FILE = (
    OUTPUT_DIR / "epa_region_fold_verification_2024.csv"
)

SITE_KEYS = [
    "state_code",
    "county_code",
    "site_num",
]

# Previously verified EPA ten-region mapping.
EPA_REGIONS = {
    1:  {9, 23, 25, 33, 44, 50},
    2:  {34, 36, 72, 78},
    3:  {10, 11, 24, 42, 51, 54},
    4:  {1, 12, 13, 21, 28, 37, 45, 47},
    5:  {17, 18, 26, 27, 39, 55},
    6:  {5, 22, 35, 40, 48},
    7:  {19, 20, 29, 31},
    8:  {8, 30, 38, 46, 49, 56},
    9:  {4, 6, 15, 32},
    10: {2, 16, 41, 53},
}

EXPECTED_REGION_SITES = {
    1: 55,
    2: 34,
    3: 92,
    4: 143,
    5: 162,
    6: 90,
    7: 34,
    8: 102,
    9: 168,
    10: 43,
}

EXPECTED_US_SITES = 923
EXPECTED_TOTAL_SITES = 924

EXPECTED_EXCLUDED_SITE = (80, 26, 6)


# ============================================================
# 2. LOAD DISTINCT PHYSICAL SITES
# ============================================================

def load_physical_sites():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    input_path = (
        str(INPUT_FILE.resolve())
        .replace("\\", "/")
        .replace("'", "''")
    )

    con = duckdb.connect(database=":memory:")

    try:

        sites = con.execute(
            f"""
            SELECT DISTINCT
                TRY_CAST(
                    TRIM("State Code") AS INTEGER
                ) AS state_code,

                TRY_CAST(
                    TRIM("County Code") AS INTEGER
                ) AS county_code,

                TRY_CAST(
                    TRIM("Site Num") AS INTEGER
                ) AS site_num

            FROM read_parquet('{input_path}')

            ORDER BY
                state_code,
                county_code,
                site_num
            """
        ).df()

    finally:
        con.close()

    if sites.empty:
        raise RuntimeError(
            "No physical sites were found."
        )

    if sites[SITE_KEYS].isnull().any().any():
        raise ValueError(
            "Missing or invalid physical-site identifiers found."
        )

    sites = sites.drop_duplicates(
        subset=SITE_KEYS
    ).reset_index(drop=True)

    return sites


# ============================================================
# 3. BUILD STATE-TO-REGION LOOKUP
# ============================================================

def build_state_region_mapping():

    state_to_region = {}

    for region, state_codes in EPA_REGIONS.items():

        for state_code in state_codes:

            if state_code in state_to_region:
                raise ValueError(
                    f"State {state_code} occurs in "
                    "multiple EPA regions."
                )

            state_to_region[state_code] = region

    return state_to_region


# ============================================================
# 4. ASSIGN EPA REGIONS
# ============================================================

def assign_regions(sites):

    state_to_region = build_state_region_mapping()

    sites = sites.copy()

    sites["epa_region"] = sites[
        "state_code"
    ].map(state_to_region)

    unmapped = sites[
        sites["epa_region"].isna()
    ].copy()

    mapped = sites[
        sites["epa_region"].notna()
    ].copy()

    mapped["epa_region"] = (
        mapped["epa_region"].astype(int)
    )

    return mapped, unmapped


# ============================================================
# 5. VERIFY NON-US EXCLUSION
# ============================================================

def verify_excluded_sites(
    sites,
    mapped,
    unmapped,
):

    actual_excluded = set(
        map(
            tuple,
            unmapped[SITE_KEYS].to_numpy()
        )
    )

    expected_excluded = {
        EXPECTED_EXCLUDED_SITE
    }

    if actual_excluded != expected_excluded:
        raise RuntimeError(
            "Unexpected unmapped physical sites.\n"
            f"Expected: {expected_excluded}\n"
            f"Actual: {actual_excluded}"
        )

    if len(sites) != EXPECTED_TOTAL_SITES:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL_SITES} total sites, "
            f"found {len(sites)}."
        )

    if len(mapped) != EXPECTED_US_SITES:
        raise RuntimeError(
            f"Expected {EXPECTED_US_SITES} US sites, "
            f"found {len(mapped)}."
        )

    if len(unmapped) != 1:
        raise RuntimeError(
            f"Expected one excluded site, found {len(unmapped)}."
        )


# ============================================================
# 6. VERIFY EPA REGIONAL SITE COUNTS
# ============================================================

def verify_region_counts(mapped):

    actual_counts = (
        mapped.groupby("epa_region")
        .size()
        .to_dict()
    )

    count_rows = []

    for region in range(1, 11):

        actual = actual_counts.get(region, 0)

        expected = EXPECTED_REGION_SITES[region]

        passed = actual == expected

        count_rows.append({
            "check": f"Region {region} site count",
            "region": region,
            "expected": expected,
            "actual": actual,
            "status": "PASS" if passed else "FAIL",
        })

    count_df = pd.DataFrame(count_rows)

    if not count_df["status"].eq("PASS").all():

        raise RuntimeError(
            "EPA regional site counts do not match "
            "the previously verified audit.\n\n"
            + count_df.to_string(index=False)
        )

    return count_df


# ============================================================
# 7. CREATE TEN-FOLD SITE MANIFEST
# ============================================================

def create_fold_manifest(mapped):

    manifest = mapped.copy()

    # Each site belongs to exactly one EPA region.
    # That region becomes its held-out test fold.
    manifest["held_out_region"] = (
        manifest["epa_region"]
    )

    manifest["fold_id"] = (
        "EPA_REGION_"
        + manifest["held_out_region"]
        .astype(str)
        .str.zfill(2)
    )

    manifest = manifest[
        SITE_KEYS
        + [
            "epa_region",
            "held_out_region",
            "fold_id",
        ]
    ].copy()

    manifest = manifest.sort_values(
        by=SITE_KEYS
    ).reset_index(drop=True)

    return manifest


# ============================================================
# 8. VERIFY EACH OF THE TEN FOLDS
# ============================================================

def verify_folds(manifest):

    fold_rows = []
    verification_rows = []

    for region in range(1, 11):

        fold_id = (
            f"EPA_REGION_{region:02d}"
        )

        # Test sites: sites belonging to the held-out region.
        test_sites = manifest[
            manifest["held_out_region"] == region
        ]

        # Training sites: sites belonging to the other regions.
        train_sites = manifest[
            manifest["held_out_region"] != region
        ]

        train_keys = set(
            map(
                tuple,
                train_sites[SITE_KEYS].to_numpy()
            )
        )

        test_keys = set(
            map(
                tuple,
                test_sites[SITE_KEYS].to_numpy()
            )
        )

        overlap = train_keys.intersection(
            test_keys
        )

        expected_test = (
            EXPECTED_REGION_SITES[region]
        )

        expected_train = (
            EXPECTED_US_SITES - expected_test
        )

        checks = {
            "Correct held-out region": (
                test_sites["epa_region"]
                .eq(region).all()
            ),

            "Training sites belong to other regions": (
                train_sites["epa_region"]
                .ne(region).all()
            ),

            "No physical-site overlap": (
                len(overlap) == 0
            ),

            "Expected test-site count": (
                len(test_sites) == expected_test
            ),

            "Expected training-site count": (
                len(train_sites) == expected_train
            ),

            "Test fold identifier correct": (
                test_sites["fold_id"]
                .eq(fold_id).all()
            ),
        }

        for check_name, passed in checks.items():

            verification_rows.append({
                "fold_id": fold_id,
                "check": check_name,
                "status": (
                    "PASS" if passed else "FAIL"
                ),
            })

        if not all(checks.values()):

            raise RuntimeError(
                f"Verification failed for {fold_id}.\n"
                f"{checks}"
            )

        fold_rows.append({
            "fold_id": fold_id,
            "held_out_region": region,
            "training_sites": len(train_sites),
            "test_sites": len(test_sites),
            "site_overlap": len(overlap),
            "verification": "PASS",
        })

    return (
        pd.DataFrame(fold_rows),
        pd.DataFrame(verification_rows),
    )


# ============================================================
# 9. GLOBAL VERIFICATION
# ============================================================

def verify_global_manifest(
    sites,
    mapped,
    unmapped,
    manifest,
):

    checks = {
        "All US sites assigned": (
            len(manifest) == EXPECTED_US_SITES
        ),

        "No duplicate physical-site assignments": (
            not manifest.duplicated(
                subset=SITE_KEYS
            ).any()
        ),

        "All ten EPA regions represented": (
            set(manifest["epa_region"].unique())
            == set(range(1, 11))
        ),

        "All sites have a fold assignment": (
            manifest["fold_id"].notna().all()
        ),

        "Held-out region matches EPA region": (
            manifest["held_out_region"]
            .equals(manifest["epa_region"])
        ),

        "Mexico site accounted for": (
            len(unmapped) == 1
        ),

        "Total site reconciliation": (
            len(manifest) + len(unmapped)
            == len(sites)
        ),
    }

    rows = []

    for check_name, passed in checks.items():

        rows.append({
            "fold_id": "GLOBAL",
            "check": check_name,
            "status": (
                "PASS" if passed else "FAIL"
            ),
        })

    if not all(checks.values()):

        raise RuntimeError(
            "Global regional-fold verification failed.\n"
            f"{checks}"
        )

    return pd.DataFrame(rows)


# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

def save_outputs(
    manifest,
    summary,
    verification,
    excluded,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest.to_csv(
        MANIFEST_FILE,
        index=False
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    verification.to_csv(
        VERIFICATION_FILE,
        index=False
    )

    excluded.to_csv(
        EXCLUDED_FILE,
        index=False
    )


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("A12.12 - BUILD EPA REGIONAL FOLD MANIFEST")
    print("=" * 75)

    # Step 1: Load sites.
    sites = load_physical_sites()

    print(
        f"\nDistinct physical sites: {len(sites):,}"
    )

    # Step 2: Assign regions.
    mapped, unmapped = assign_regions(sites)

    print(
        f"US regional sites: {len(mapped):,}"
    )

    print(
        f"Unmapped sites: {len(unmapped):,}"
    )

    # Step 3: Verify excluded site.
    verify_excluded_sites(
        sites,
        mapped,
        unmapped
    )

    print(
        "\nNon-US site reconciliation: PASS"
    )

    print(
        f"Excluded site: {EXPECTED_EXCLUDED_SITE}"
    )

    # Step 4: Verify region counts.
    count_df = verify_region_counts(mapped)

    # Step 5: Create manifest.
    manifest = create_fold_manifest(mapped)

    # Step 6: Verify ten folds.
    summary, fold_verification = verify_folds(
        manifest
    )

    # Step 7: Verify global manifest.
    global_verification = verify_global_manifest(
        sites,
        mapped,
        unmapped,
        manifest
    )

    verification = pd.concat(
        [
            fold_verification,
            global_verification,
        ],
        ignore_index=True
    )

    # Step 8: Verify all checks passed.
    if not verification["status"].eq("PASS").all():
        raise RuntimeError(
            "One or more verification checks failed."
        )

    if not count_df["status"].eq("PASS").all():
        raise RuntimeError(
            "Regional site count verification failed."
        )

    # Step 9: Save only after successful verification.
    save_outputs(
        manifest,
        summary,
        verification,
        unmapped
    )

    # Step 10: Print final evidence.
    print("\n" + "=" * 75)
    print("REGIONAL FOLD SUMMARY")
    print("=" * 75)

    print(
        summary.to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("EPA REGIONAL SITE COUNT VERIFICATION")
    print("=" * 75)

    print(
        count_df.to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("FOLD AND GLOBAL VERIFICATION")
    print("=" * 75)

    print(
        verification.to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("OUTPUT FILES")
    print("=" * 75)

    print(MANIFEST_FILE)
    print(SUMMARY_FILE)
    print(VERIFICATION_FILE)
    print(EXCLUDED_FILE)

    print("\n" + "=" * 75)
    print("A12.12 FOLD CONSTRUCTION COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("Total physical sites:", len(sites))
    print("US regional sites:", len(mapped))
    print("Excluded non-US sites:", len(unmapped))
    print("EPA regional folds:", 10)

    print("\nNo model training was performed.")
    print("No existing random spatial split was modified.")


if __name__ == "__main__":
    main()
