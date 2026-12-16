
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

MANIFEST_FILE = (
    ROOT
    / "data"
    / "processed"
    / "spatial_region_folds"
    / "epa_region_fold_manifest_2024.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "spatial_region_folds"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "epa_region_observations_2024.parquet"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "epa_region_observation_summary_2024.csv"
)

VERIFICATION_FILE = (
    OUTPUT_DIR
    / "epa_region_observation_verification_2024.csv"
)

EXPECTED_SOURCE_ROWS = 8_025_705
EXPECTED_SOURCE_SITES = 924

EXPECTED_US_SITES = 923
EXPECTED_US_SOURCE_ROWS = 8_016_977

EXPECTED_EXCLUDED_SITE = (80, 26, 6)
EXPECTED_EXCLUDED_ROWS = 8_728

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
    1: 453_349,
    2: 280_590,
    3: 829_040,
    4: 1_227_279,
    5: 1_370_755,
    6: 769_745,
    7: 364_610,
    8: 895_787,
    9: 1_451_969,
    10: 373_853,
}

SITE_KEYS = [
    "state_key",
    "county_key",
    "site_key",
]

FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "latitude",
    "longitude",
]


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
# 3. MAIN
# ============================================================

def main():

    print("=" * 78)
    print("A12.13 - BUILD EPA REGIONAL OBSERVATION DATASET")
    print("=" * 78)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Source dataset not found: {INPUT_FILE}"
        )

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Regional manifest not found: {MANIFEST_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    input_path = sql_path(INPUT_FILE)
    manifest_path = sql_path(MANIFEST_FILE)
    output_path = sql_path(OUTPUT_FILE)

    con = duckdb.connect(
        database=":memory:"
    )

    con.execute("SET threads = 4")

    verification_rows = []

    try:

        # ====================================================
        # 4. LOAD SOURCE OBSERVATIONS
        # ====================================================

        print("\n[1] Loading source observations...")

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW observations AS

            SELECT
                *,

                TRY_CAST(
                    TRIM("State Code") AS BIGINT
                ) AS state_key,

                TRY_CAST(
                    TRIM("County Code") AS BIGINT
                ) AS county_key,

                TRY_CAST(
                    TRIM("Site Num") AS BIGINT
                ) AS site_key

            FROM read_parquet('{input_path}')
        """)

        source_stats = con.execute("""
            SELECT
                COUNT(*) AS rows,

                COUNT(DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )) AS sites,

                COUNT(*) FILTER (
                    WHERE state_key IS NULL
                       OR county_key IS NULL
                       OR site_key IS NULL
                ) AS invalid_site_keys

            FROM observations
        """).fetchone()

        source_rows = source_stats[0]
        source_sites = source_stats[1]
        invalid_keys = source_stats[2]

        print(f"Source observations: {source_rows:,}")
        print(f"Physical sites: {source_sites:,}")
        print(f"Invalid physical-site keys: {invalid_keys:,}")

        if source_rows != EXPECTED_SOURCE_ROWS:
            raise RuntimeError(
                f"Expected {EXPECTED_SOURCE_ROWS:,} source rows, "
                f"found {source_rows:,}."
            )

        if source_sites != EXPECTED_SOURCE_SITES:
            raise RuntimeError(
                f"Expected {EXPECTED_SOURCE_SITES} sites, "
                f"found {source_sites}."
            )

        if invalid_keys != 0:
            raise RuntimeError(
                "Invalid physical-site identifiers detected."
            )

        verification_rows.append({
            "check": "Source row count",
            "expected": EXPECTED_SOURCE_ROWS,
            "actual": source_rows,
            "status": "PASS",
        })

        verification_rows.append({
            "check": "Source physical-site count",
            "expected": EXPECTED_SOURCE_SITES,
            "actual": source_sites,
            "status": "PASS",
        })


        # ====================================================
        # 5. LOAD AND VALIDATE REGIONAL MANIFEST
        # ====================================================

        print("\n[2] Loading verified regional manifest...")

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW manifest_raw AS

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

            FROM manifest_raw
        """).fetchone()

        if manifest_stats[0] != EXPECTED_US_SITES:
            raise RuntimeError(
                "Unexpected regional manifest row count."
            )

        if manifest_stats[1] != EXPECTED_US_SITES:
            raise RuntimeError(
                "Duplicate physical-site keys in manifest."
            )

        if manifest_stats[2] != 0:
            raise RuntimeError(
                "Invalid rows in regional manifest."
            )

        con.execute("""
            CREATE OR REPLACE TEMP VIEW manifest AS

            SELECT *
            FROM manifest_raw
            WHERE epa_region = held_out_region
        """)

        print(f"Manifest sites: {manifest_stats[0]:,}")
        print("Manifest validation: PASS")


        # ====================================================
        # 6. MATCH SOURCE OBSERVATIONS TO REGIONAL MANIFEST
        # ====================================================

        print("\n[3] Matching observations to physical sites...")

        con.execute("""
            CREATE OR REPLACE TEMP VIEW matched AS

            SELECT
                o.*,

                m.epa_region,
                m.held_out_region,
                m.fold_id

            FROM observations o

            INNER JOIN manifest m

                ON o.state_key = m.state_key
                AND o.county_key = m.county_key
                AND o.site_key = m.site_key
        """)

        matched_stats = con.execute("""
            SELECT
                COUNT(*) AS rows,

                COUNT(DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )) AS sites

            FROM matched
        """).fetchone()

        matched_rows = matched_stats[0]
        matched_sites = matched_stats[1]

        unmatched_rows = source_rows - matched_rows

        print(f"Matched observations: {matched_rows:,}")
        print(f"Matched physical sites: {matched_sites:,}")
        print(f"Unmatched observations: {unmatched_rows:,}")

        if matched_sites != EXPECTED_US_SITES:
            raise RuntimeError(
                "Matched physical-site count is incorrect."
            )

        if matched_rows != EXPECTED_US_SOURCE_ROWS:
            raise RuntimeError(
                "Matched observation count does not match "
                "the regional feasibility audit."
            )

        if unmatched_rows != EXPECTED_EXCLUDED_ROWS:
            raise RuntimeError(
                "Unexpected number of unmatched observations."
            )


        # ====================================================
        # 7. VERIFY EXCLUDED OBSERVATIONS
        # ====================================================

        print("\n[4] Verifying excluded non-US observations...")

        con.execute("""
            CREATE OR REPLACE TEMP VIEW unmatched AS

            SELECT
                o.*

            FROM observations o

            LEFT JOIN manifest m

                ON o.state_key = m.state_key
                AND o.county_key = m.county_key
                AND o.site_key = m.site_key

            WHERE m.site_key IS NULL
        """)

        excluded_stats = con.execute("""
            SELECT
                COUNT(*) AS rows,

                COUNT(DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )) AS sites,

                MIN(state_key),
                MIN(county_key),
                MIN(site_key),

                MAX(state_key),
                MAX(county_key),
                MAX(site_key)

            FROM unmatched
        """).fetchone()

        excluded_rows = excluded_stats[0]
        excluded_sites = excluded_stats[1]

        actual_excluded_site = (
            excluded_stats[2],
            excluded_stats[3],
            excluded_stats[4],
        )

        maximum_excluded_site = (
            excluded_stats[5],
            excluded_stats[6],
            excluded_stats[7],
        )

        if excluded_rows != EXPECTED_EXCLUDED_ROWS:
            raise RuntimeError(
                "Excluded observation count is incorrect."
            )

        if excluded_sites != 1:
            raise RuntimeError(
                "Unexpected number of excluded physical sites."
            )

        if actual_excluded_site != EXPECTED_EXCLUDED_SITE:
            raise RuntimeError(
                "Unexpected excluded physical-site key."
            )

        if maximum_excluded_site != EXPECTED_EXCLUDED_SITE:
            raise RuntimeError(
                "Excluded site identifier reconciliation failed."
            )

        print(f"Excluded observations: {excluded_rows:,}")
        print(f"Excluded physical sites: {excluded_sites}")
        print(f"Excluded site: {actual_excluded_site}")
        print("Non-US observation reconciliation: PASS")


        # ====================================================
        # 8. REPRODUCE EXISTING SPATIAL FEATURE CONSTRUCTION
        # ====================================================

        print("\n[5] Constructing spatial modelling features...")

        con.execute("""
            CREATE OR REPLACE TEMP VIEW spatial_features AS

            SELECT

                TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) AS target_pm25,

                EXTRACT(
                    HOUR FROM TRY_CAST(
                        "Time Local" AS TIME
                    )
                ) AS hour,

                EXTRACT(
                    DOW FROM TRY_CAST(
                        "Date Local" AS DATE
                    )
                ) AS day_of_week,

                EXTRACT(
                    MONTH FROM TRY_CAST(
                        "Date Local" AS DATE
                    )
                ) AS month,

                TRY_CAST(
                    Latitude AS DOUBLE
                ) AS latitude,

                TRY_CAST(
                    Longitude AS DOUBLE
                ) AS longitude,

                state_key,
                county_key,
                site_key,

                epa_region,
                held_out_region,
                fold_id

            FROM matched

            WHERE TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                  ) >= 0

              AND TRY_CAST(
                    "Date Local" AS DATE
                  ) IS NOT NULL

              AND TRY_CAST(
                    "Time Local" AS TIME
                  ) IS NOT NULL

              AND TRY_CAST(
                    Latitude AS DOUBLE
                  ) BETWEEN -90 AND 90

              AND TRY_CAST(
                    Longitude AS DOUBLE
                  ) BETWEEN -180 AND 180
        """)


        # ====================================================
        # 9. VERIFY FEATURE DATASET BEFORE SAVING
        # ====================================================

        print("\n[6] Auditing regional observation dataset...")

        overall = con.execute("""
            SELECT

                COUNT(*) AS rows,

                COUNT(DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )) AS sites,

                COUNT(*) FILTER (
                    WHERE target_pm25 IS NULL
                       OR target_pm25 < 0
                ) AS invalid_targets,

                COUNT(*) FILTER (
                    WHERE hour IS NULL
                       OR day_of_week IS NULL
                       OR month IS NULL
                       OR latitude IS NULL
                       OR longitude IS NULL
                ) AS incomplete_features,

                COUNT(*) FILTER (
                    WHERE epa_region != held_out_region
                ) AS incorrect_region_assignments

            FROM spatial_features
        """).fetchone()

        eligible_rows = overall[0]
        eligible_sites = overall[1]
        invalid_targets = overall[2]
        incomplete_features = overall[3]
        incorrect_assignments = overall[4]

        print(f"Eligible observations: {eligible_rows:,}")
        print(f"Physical sites: {eligible_sites:,}")
        print(f"Invalid targets: {invalid_targets:,}")
        print(f"Incomplete predictors: {incomplete_features:,}")
        print(
            f"Incorrect regional assignments: "
            f"{incorrect_assignments:,}"
        )

        if eligible_rows == 0:
            raise RuntimeError(
                "No eligible spatial observations found."
            )

        if eligible_sites != EXPECTED_US_SITES:
            raise RuntimeError(
                "Not all expected US sites have eligible observations."
            )

        if invalid_targets != 0:
            raise RuntimeError(
                "Invalid targets detected."
            )

        if incomplete_features != 0:
            raise RuntimeError(
                "Incomplete predictor rows detected."
            )

        if incorrect_assignments != 0:
            raise RuntimeError(
                "Incorrect regional site assignments detected."
            )


        # ====================================================
        # 10. REGIONAL OBSERVATION SUMMARY
        # ====================================================

        print("\n[7] Creating regional observation summary...")

        regional_summary = con.execute("""
            SELECT

                epa_region,

                COUNT(*) AS observations,

                COUNT(DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )) AS physical_sites,

                AVG(target_pm25) AS mean_pm25,

                MEDIAN(target_pm25) AS median_pm25,

                MIN(target_pm25) AS minimum_pm25,

                MAX(target_pm25) AS maximum_pm25

            FROM spatial_features

            GROUP BY epa_region

            ORDER BY epa_region
        """).df()

        if len(regional_summary) != 10:
            raise RuntimeError(
                "Expected exactly ten regional summary rows."
            )

        for _, row in regional_summary.iterrows():

            region = int(row["epa_region"])

            expected_sites = EXPECTED_REGION_SITES[region]

            expected_source_obs = (
                EXPECTED_REGION_OBSERVATIONS[region]
            )

            if int(row["physical_sites"]) != expected_sites:
                raise RuntimeError(
                    f"Region {region}: physical-site count mismatch."
                )

            if int(row["observations"]) > expected_source_obs:
                raise RuntimeError(
                    f"Region {region}: eligible observation count "
                    "exceeds source observation count."
                )


        # ====================================================
        # 11. SAVE REGIONAL OBSERVATION DATASET
        # ====================================================

        print("\n[8] Saving regional observation Parquet...")

        con.execute(f"""
            COPY (

                SELECT *

                FROM spatial_features

            )

            TO '{output_path}'

            (FORMAT PARQUET, COMPRESSION ZSTD)
        """)


        # ====================================================
        # 12. REOPEN AND VERIFY SAVED PARQUET
        # ====================================================

        print("\n[9] Reopening saved Parquet for verification...")

        saved = con.execute(f"""
            SELECT

                COUNT(*) AS rows,

                COUNT(DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )) AS sites,

                COUNT(*) FILTER (
                    WHERE target_pm25 IS NULL
                       OR target_pm25 < 0
                ) AS invalid_targets,

                COUNT(*) FILTER (
                    WHERE hour IS NULL
                       OR day_of_week IS NULL
                       OR month IS NULL
                       OR latitude IS NULL
                       OR longitude IS NULL
                ) AS incomplete_features

            FROM read_parquet('{output_path}')
        """).fetchone()

        if saved[0] != eligible_rows:
            raise RuntimeError(
                "Saved Parquet row count does not match source view."
            )

        if saved[1] != eligible_sites:
            raise RuntimeError(
                "Saved Parquet physical-site count mismatch."
            )

        if saved[2] != 0 or saved[3] != 0:
            raise RuntimeError(
                "Saved Parquet contains invalid data."
            )


        # ====================================================
        # 13. FINAL VERIFICATION RECORDS
        # ====================================================

        verification_rows.extend([
            {
                "check": "US source observation reconciliation",
                "expected": EXPECTED_US_SOURCE_ROWS,
                "actual": matched_rows,
                "status": "PASS",
            },
            {
                "check": "US physical-site reconciliation",
                "expected": EXPECTED_US_SITES,
                "actual": matched_sites,
                "status": "PASS",
            },
            {
                "check": "Excluded Mexico observation count",
                "expected": EXPECTED_EXCLUDED_ROWS,
                "actual": excluded_rows,
                "status": "PASS",
            },
            {
                "check": "Excluded Mexico physical-site count",
                "expected": 1,
                "actual": excluded_sites,
                "status": "PASS",
            },
            {
                "check": "Eligible regional observations",
                "expected": eligible_rows,
                "actual": saved[0],
                "status": "PASS",
            },
            {
                "check": "Eligible physical sites",
                "expected": EXPECTED_US_SITES,
                "actual": saved[1],
                "status": "PASS",
            },
            {
                "check": "Invalid targets",
                "expected": 0,
                "actual": saved[2],
                "status": "PASS",
            },
            {
                "check": "Incomplete predictors",
                "expected": 0,
                "actual": saved[3],
                "status": "PASS",
            },
        ])

        verification = pd.DataFrame(
            verification_rows
        )

        if not verification["status"].eq("PASS").all():
            raise RuntimeError(
                "Final verification contains failures."
            )

        # Save evidence only after all checks pass.
        regional_summary.to_csv(
            SUMMARY_FILE,
            index=False
        )

        verification.to_csv(
            VERIFICATION_FILE,
            index=False
        )


        # ====================================================
        # 14. FINAL REPORT
        # ====================================================

        print("\n" + "=" * 78)
        print("REGIONAL OBSERVATION SUMMARY")
        print("=" * 78)

        print(
            regional_summary.to_string(index=False)
        )

        print("\n" + "=" * 78)
        print("FINAL VERIFICATION")
        print("=" * 78)

        print(
            verification.to_string(index=False)
        )

        print("\n" + "=" * 78)
        print("OUTPUT FILES")
        print("=" * 78)

        print(OUTPUT_FILE)
        print(SUMMARY_FILE)
        print(VERIFICATION_FILE)

        print("\n" + "=" * 78)
        print("A12.13 COMPLETED SUCCESSFULLY")
        print("=" * 78)

        print(f"Source rows: {source_rows:,}")
        print(f"US matched rows: {matched_rows:,}")
        print(f"Excluded Mexico rows: {excluded_rows:,}")
        print(f"Eligible regional rows: {eligible_rows:,}")
        print(f"US physical sites: {eligible_sites:,}")

        print("\nNo model training was performed.")
        print("No original spatial datasets were modified.")

    finally:
        con.close()


if __name__ == "__main__":
    main()
