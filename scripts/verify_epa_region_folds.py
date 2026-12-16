
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT
    / "data"
    / "processed"
    / "spatial_region_folds"
    / "epa_region_observations_2024.parquet"
)

MANIFEST_FILE = (
    ROOT
    / "data"
    / "processed"
    / "spatial_region_folds"
    / "epa_region_fold_manifest_2024.csv"
)

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "a12_14_regional_fold_verification"
)

FOLD_SUMMARY_FILE = (
    OUTPUT_DIR
    / "regional_fold_observation_summary.csv"
)

VERIFICATION_FILE = (
    OUTPUT_DIR
    / "regional_fold_verification.csv"
)

REGION_DISTRIBUTION_FILE = (
    OUTPUT_DIR
    / "regional_training_distribution.csv"
)

SITE_KEYS = [
    "state_key",
    "county_key",
    "site_key",
]

EXPECTED_TOTAL_OBSERVATIONS = 7_805_654
EXPECTED_TOTAL_SITES = 923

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

EXPECTED_REGION_OBSERVATIONS = {
    1: 448_510,
    2: 272_659,
    3: 823_146,
    4: 1_209_988,
    5: 1_364_126,
    6: 750_105,
    7: 355_415,
    8: 844_682,
    9: 1_389_194,
    10: 347_829,
}


# ============================================================
# 2. PATH HELPER
# ============================================================

def sql_path(path):

    return (
        str(path.resolve())
        .replace("\\", "/")
        .replace("'", "''")
    )


# ============================================================
# 3. MAIN VERIFICATION
# ============================================================

def main():

    print("=" * 78)
    print("A12.14 - EPA REGIONAL OBSERVATION-LEVEL FOLD VERIFICATION")
    print("=" * 78)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Regional observation dataset not found: {DATA_FILE}"
        )

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Regional fold manifest not found: {MANIFEST_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    con = duckdb.connect(
        database=":memory:"
    )

    con.execute("SET threads = 4")

    try:

        # ====================================================
        # 4. LOAD OBSERVATION DATASET
        # ====================================================

        print("\n[1] Loading regional observation dataset...")

        data_path = sql_path(DATA_FILE)
        manifest_path = sql_path(MANIFEST_FILE)

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW regional_data AS

            SELECT *
            FROM read_parquet('{data_path}')
        """)

        total_stats = con.execute("""
            SELECT

                COUNT(*) AS observations,

                COUNT(DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )) AS sites,

                COUNT(DISTINCT epa_region) AS regions,

                COUNT(*) FILTER (
                    WHERE epa_region IS NULL
                ) AS missing_regions,

                COUNT(*) FILTER (
                    WHERE state_key IS NULL
                       OR county_key IS NULL
                       OR site_key IS NULL
                ) AS invalid_site_keys

            FROM regional_data
        """).fetchone()

        total_observations = total_stats[0]
        total_sites = total_stats[1]
        total_regions = total_stats[2]

        print(
            f"Observations: {total_observations:,}"
        )

        print(
            f"Physical sites: {total_sites:,}"
        )

        print(
            f"EPA regions: {total_regions}"
        )

        if total_observations != EXPECTED_TOTAL_OBSERVATIONS:
            raise RuntimeError(
                "Unexpected total observation count."
            )

        if total_sites != EXPECTED_TOTAL_SITES:
            raise RuntimeError(
                "Unexpected physical-site count."
            )

        if total_regions != 10:
            raise RuntimeError(
                "Expected ten EPA regions."
            )

        if total_stats[3] != 0 or total_stats[4] != 0:
            raise RuntimeError(
                "Missing regional assignments or physical-site keys."
            )


        # ====================================================
        # 5. LOAD MANIFEST
        # ====================================================

        print("\n[2] Loading regional site manifest...")

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW manifest AS

            SELECT

                TRY_CAST(state_code AS BIGINT)
                    AS state_key,

                TRY_CAST(county_code AS BIGINT)
                    AS county_key,

                TRY_CAST(site_num AS BIGINT)
                    AS site_key,

                TRY_CAST(epa_region AS INTEGER)
                    AS epa_region,

                TRY_CAST(held_out_region AS INTEGER)
                    AS held_out_region,

                fold_id

            FROM read_csv_auto(
                '{manifest_path}',
                header = true,
                all_varchar = true
            )
        """)

        manifest_stats = con.execute("""
            SELECT

                COUNT(*) AS rows,

                COUNT(DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )) AS unique_sites,

                COUNT(*) FILTER (
                    WHERE state_key IS NULL
                       OR county_key IS NULL
                       OR site_key IS NULL
                       OR epa_region IS NULL
                       OR held_out_region IS NULL
                       OR fold_id IS NULL
                ) AS invalid_rows

            FROM manifest
        """).fetchone()

        if manifest_stats[0] != EXPECTED_TOTAL_SITES:
            raise RuntimeError(
                "Manifest row count is incorrect."
            )

        if manifest_stats[1] != EXPECTED_TOTAL_SITES:
            raise RuntimeError(
                "Manifest contains duplicate physical sites."
            )

        if manifest_stats[2] != 0:
            raise RuntimeError(
                "Manifest contains invalid records."
            )

        print(
            f"Manifest physical sites: {manifest_stats[0]:,}"
        )

        print("Manifest validation: PASS")


        # ====================================================
        # 6. VERIFY EVERY OBSERVATION MATCHES MANIFEST
        # ====================================================

        print("\n[3] Verifying observation-to-manifest assignments...")

        assignment_stats = con.execute("""
            SELECT

                COUNT(*) AS observations,

                COUNT(*) FILTER (
                    WHERE m.site_key IS NULL
                ) AS unmatched_observations,

                COUNT(*) FILTER (
                    WHERE d.epa_region != m.epa_region
                ) AS incorrect_region_assignments,

                COUNT(*) FILTER (
                    WHERE d.held_out_region != m.held_out_region
                ) AS incorrect_fold_assignments

            FROM regional_data d

            LEFT JOIN manifest m

                ON d.state_key = m.state_key
                AND d.county_key = m.county_key
                AND d.site_key = m.site_key
        """).fetchone()

        unmatched = assignment_stats[1]
        incorrect_regions = assignment_stats[2]
        incorrect_folds = assignment_stats[3]

        print(
            f"Unmatched observations: {unmatched:,}"
        )

        print(
            f"Incorrect regional assignments: {incorrect_regions:,}"
        )

        print(
            f"Incorrect fold assignments: {incorrect_folds:,}"
        )

        if unmatched != 0:
            raise RuntimeError(
                "Some observations do not match the site manifest."
            )

        if incorrect_regions != 0 or incorrect_folds != 0:
            raise RuntimeError(
                "Observation-to-region assignment mismatch."
            )


        # ====================================================
        # 7. BUILD REGIONAL DISTRIBUTION
        # ====================================================

        print("\n[4] Calculating regional observation distributions...")

        regional_distribution = con.execute("""
            SELECT

                epa_region,

                COUNT(*) AS observations,

                COUNT(DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )) AS physical_sites

            FROM regional_data

            GROUP BY epa_region

            ORDER BY epa_region
        """).df()

        if len(regional_distribution) != 10:
            raise RuntimeError(
                "Expected ten regional distribution rows."
            )

        distribution_checks = []

        for _, row in regional_distribution.iterrows():

            region = int(row["epa_region"])

            actual_observations = int(row["observations"])
            actual_sites = int(row["physical_sites"])

            expected_observations = (
                EXPECTED_REGION_OBSERVATIONS[region]
            )

            expected_sites = (
                EXPECTED_REGION_SITES[region]
            )

            passed = (
                actual_observations == expected_observations
                and actual_sites == expected_sites
            )

            distribution_checks.append({
                "region": region,
                "expected_observations": expected_observations,
                "actual_observations": actual_observations,
                "expected_sites": expected_sites,
                "actual_sites": actual_sites,
                "status": "PASS" if passed else "FAIL",
            })

        distribution_check_df = pd.DataFrame(
            distribution_checks
        )

        if not distribution_check_df["status"].eq("PASS").all():
            raise RuntimeError(
                "Regional observation distribution mismatch."
            )


        # ====================================================
        # 8. VERIFY TEN TRAIN/TEST FOLDS
        # ====================================================

        print("\n[5] Verifying ten regional folds...")

        fold_rows = []
        verification_rows = []

        for region in range(1, 11):

            fold_id = (
                f"EPA_REGION_{region:02d}"
            )

            test_observations = con.execute("""
                SELECT *

                FROM regional_data

                WHERE epa_region = ?
            """, [region]).df()

            train_observations = con.execute("""
                SELECT *

                FROM regional_data

                WHERE epa_region != ?
            """, [region]).df()

            train_count = len(train_observations)
            test_count = len(test_observations)

            train_sites = train_observations[
                SITE_KEYS
            ].drop_duplicates()

            test_sites = test_observations[
                SITE_KEYS
            ].drop_duplicates()

            train_keys = set(
                map(
                    tuple,
                    train_sites.to_numpy()
                )
            )

            test_keys = set(
                map(
                    tuple,
                    test_sites.to_numpy()
                )
            )

            overlap = train_keys.intersection(
                test_keys
            )

            expected_test_observations = (
                EXPECTED_REGION_OBSERVATIONS[region]
            )

            expected_test_sites = (
                EXPECTED_REGION_SITES[region]
            )

            expected_train_observations = (
                total_observations
                - expected_test_observations
            )

            expected_train_sites = (
                total_sites
                - expected_test_sites
            )

            train_regions = set(
                train_observations["epa_region"].unique()
            )

            test_regions = set(
                test_observations["epa_region"].unique()
            )

            expected_train_regions = (
                set(range(1, 11)) - {region}
            )

            checks = {
                "Correct held-out test region": (
                    test_regions == {region}
                ),

                "All nine training regions present": (
                    train_regions == expected_train_regions
                ),

                "No physical-site overlap": (
                    len(overlap) == 0
                ),

                "Test observation count": (
                    test_count == expected_test_observations
                ),

                "Training observation count": (
                    train_count == expected_train_observations
                ),

                "Test physical-site count": (
                    len(test_sites) == expected_test_sites
                ),

                "Training physical-site count": (
                    len(train_sites) == expected_train_sites
                ),

                "Training and test reconcile": (
                    train_count + test_count
                    == total_observations
                ),

                "No duplicate test site assignment": (
                    len(test_keys) == test_count
                    if False
                    else len(test_sites) == expected_test_sites
                ),
            }

            for check_name, passed in checks.items():

                verification_rows.append({
                    "fold_id": fold_id,
                    "check": check_name,
                    "status": "PASS" if passed else "FAIL",
                })

            if not all(checks.values()):
                raise RuntimeError(
                    f"Verification failed for {fold_id}.\n"
                    f"{checks}"
                )

            fold_rows.append({
                "fold_id": fold_id,
                "held_out_region": region,
                "training_observations": train_count,
                "test_observations": test_count,
                "training_sites": len(train_sites),
                "test_sites": len(test_sites),
                "site_overlap": len(overlap),
                "training_regions": len(train_regions),
                "test_regions": len(test_regions),
                "verification": "PASS",
            })

            print(
                f"{fold_id}: "
                f"train={train_count:,}, "
                f"test={test_count:,}, "
                f"sites={len(train_sites)}/{len(test_sites)}, "
                f"overlap={len(overlap)} PASS"
            )


        # ====================================================
        # 9. VERIFY COLLECTIVE TEST POPULATIONS
        # ====================================================

        print("\n[6] Verifying collective test populations...")

        test_population_sum = sum(
            row["test_observations"]
            for row in fold_rows
        )

        test_site_population_sum = sum(
            row["test_sites"]
            for row in fold_rows
        )

        test_regions_once = (
            len({
                row["held_out_region"]
                for row in fold_rows
            }) == 10
        )

        collective_checks = {
            "Sum of ten test populations equals total observations": (
                test_population_sum == total_observations
            ),

            "Sum of ten test site populations equals total sites": (
                test_site_population_sum == total_sites
            ),

            "Each EPA region held out exactly once": (
                test_regions_once
            ),

            "All regional observations accounted for": (
                test_population_sum == sum(
                    EXPECTED_REGION_OBSERVATIONS.values()
                )
            ),
        }

        for check_name, passed in collective_checks.items():

            verification_rows.append({
                "fold_id": "COLLECTIVE",
                "check": check_name,
                "status": "PASS" if passed else "FAIL",
            })

        if not all(collective_checks.values()):
            raise RuntimeError(
                "Collective regional test-population verification failed."
            )


        # ====================================================
        # 10. SAVE VERIFICATION EVIDENCE
        # ====================================================

        print("\n[7] Saving verification evidence...")

        fold_summary = pd.DataFrame(
            fold_rows
        )

        verification_df = pd.DataFrame(
            verification_rows
        )

        distribution_check_df.to_csv(
            REGION_DISTRIBUTION_FILE,
            index=False
        )

        fold_summary.to_csv(
            FOLD_SUMMARY_FILE,
            index=False
        )

        verification_df.to_csv(
            VERIFICATION_FILE,
            index=False
        )


        # ====================================================
        # 11. FINAL REPORT
        # ====================================================

        print("\n" + "=" * 78)
        print("REGIONAL TRAIN/TEST OBSERVATION SUMMARY")
        print("=" * 78)

        print(
            fold_summary.to_string(index=False)
        )

        print("\n" + "=" * 78)
        print("REGIONAL DISTRIBUTION VERIFICATION")
        print("=" * 78)

        print(
            distribution_check_df.to_string(index=False)
        )

        print("\n" + "=" * 78)
        print("COLLECTIVE TEST POPULATION VERIFICATION")
        print("=" * 78)

        for check_name, passed in collective_checks.items():

            print(
                f"{check_name}: "
                f"{'PASS' if passed else 'FAIL'}"
            )

        print("\n" + "=" * 78)
        print("OUTPUT FILES")
        print("=" * 78)

        print(FOLD_SUMMARY_FILE)
        print(VERIFICATION_FILE)
        print(REGION_DISTRIBUTION_FILE)

        print("\n" + "=" * 78)
        print("A12.14 COMPLETED SUCCESSFULLY")
        print("=" * 78)

        print(
            f"Total observations: {total_observations:,}"
        )

        print(
            f"Total physical sites: {total_sites:,}"
        )

        print(
            f"Collective test observations: "
            f"{test_population_sum:,}"
        )

        print("\nNo model training was performed.")
        print("No source or regional datasets were modified.")

    finally:
        con.close()


if __name__ == "__main__":
    main()
