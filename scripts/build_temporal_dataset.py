
from pathlib import Path
import duckdb


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILTERED_DIR = (
    ROOT / "data" / "processed" / "method_filtered"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "temporal_dataset"
)

REPORT_DIR = (
    ROOT / "reports" / "temporal_analysis"
)

INPUT_2024 = (
    FILTERED_DIR / "pm25_2024_method_filtered.parquet"
)

INPUT_2025 = (
    FILTERED_DIR / "pm25_2025_method_filtered.parquet"
)

TRAIN_2024 = (
    OUTPUT_DIR / "temporal_train_2024.parquet"
)

TEST_SHARED_2025 = (
    OUTPUT_DIR / "temporal_test_2025_shared_sites.parquet"
)

TEST_NEW_2025 = (
    OUTPUT_DIR / "temporal_test_2025_new_sites.parquet"
)

SUMMARY_FILE = (
    REPORT_DIR / "temporal_dataset_summary.txt"
)


# ============================================================
# 2. HELPER FUNCTION
# ============================================================

def sql_path(path):
    """Convert Windows paths into SQL-compatible paths."""

    return (
        str(path.resolve())
        .replace("\\", "/")
        .replace("'", "''")
    )


# ============================================================
# 3. CREATE TEMPORAL FEATURE VIEW
# ============================================================

def create_temporal_view(con, source, view_name, year):

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW {view_name} AS

        WITH cleaned AS (

            SELECT

                TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) AS target_pm25,

                TRY_CAST(
                    "Date Local" AS DATE
                ) AS date_local,

                TRY_CAST(
                    "Time Local" AS TIME
                ) AS time_local,

                TRY_CAST(
                    Latitude AS DOUBLE
                ) AS latitude,

                TRY_CAST(
                    Longitude AS DOUBLE
                ) AS longitude,

                TRY_CAST(
                    TRIM("State Code") AS BIGINT
                ) AS state_key,

                TRY_CAST(
                    TRIM("County Code") AS BIGINT
                ) AS county_key,

                TRY_CAST(
                    TRIM("Site Num") AS BIGINT
                ) AS site_key,

                TRIM(CAST("State Code" AS VARCHAR))
                    AS state_code,

                TRIM(CAST("County Code" AS VARCHAR))
                    AS county_code,

                TRIM(CAST("Site Num" AS VARCHAR))
                    AS site_num,

                TRIM(CAST("POC" AS VARCHAR))
                    AS poc,

                CAST("Method Code" AS VARCHAR)
                    AS method_code,

                CAST("Method Name" AS VARCHAR)
                    AS method_name,

                CAST("Qualifier" AS VARCHAR)
                    AS qualifier

            FROM {source}
        )

        SELECT

            target_pm25,

            date_local,
            time_local,

            CAST(date_local AS TIMESTAMP)
                + (
                    EXTRACT(HOUR FROM time_local)
                    * INTERVAL '1 hour'
                )
                + (
                    EXTRACT(MINUTE FROM time_local)
                    * INTERVAL '1 minute'
                )
                + (
                    EXTRACT(SECOND FROM time_local)
                    * INTERVAL '1 second'
                ) AS timestamp_local,

            EXTRACT(HOUR FROM time_local)
                AS hour,

            EXTRACT(DOW FROM date_local)
                AS day_of_week,

            EXTRACT(MONTH FROM date_local)
                AS month,

            latitude,
            longitude,

            state_key,
            county_key,
            site_key,

            state_code,
            county_code,
            site_num,
            poc,

            method_code,
            method_name,
            qualifier,

            '{year}' AS dataset_year

        FROM cleaned

        WHERE target_pm25 >= 0

          AND date_local IS NOT NULL
          AND time_local IS NOT NULL

          AND latitude BETWEEN -90 AND 90
          AND longitude BETWEEN -180 AND 180

          AND state_key IS NOT NULL
          AND county_key IS NOT NULL
          AND site_key IS NOT NULL

    """)


# ============================================================
# 4. DATASET SUMMARY FUNCTION
# ============================================================

def summarise(con, path):

    return con.execute(f"""
        SELECT

            COUNT(*) AS total_rows,

            COUNT(DISTINCT (
                state_key,
                county_key,
                site_key
            )) AS physical_sites,

            COUNT(*) FILTER (
                WHERE target_pm25 < 0
                   OR target_pm25 IS NULL
            ) AS invalid_targets,

            COUNT(*) FILTER (
                WHERE date_local IS NULL
                   OR time_local IS NULL
                   OR timestamp_local IS NULL
                   OR hour IS NULL
                   OR day_of_week IS NULL
                   OR month IS NULL
                   OR latitude IS NULL
                   OR longitude IS NULL
            ) AS incomplete_features,

            MIN(date_local) AS first_date,

            MAX(date_local) AS last_date

        FROM read_parquet('{sql_path(path)}')

    """).fetchone()


# ============================================================
# 5. MAIN FUNCTION
# ============================================================

def main():

    print("=" * 75)
    print("TEMPORAL DATASET CONSTRUCTION")
    print("=" * 75)

    # --------------------------------------------------------
    # A. Check input files
    # --------------------------------------------------------

    for path in (INPUT_2024, INPUT_2025):

        if not path.exists():
            raise FileNotFoundError(
                f"Input file not found: {path}"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    con = duckdb.connect()

    try:

        # ----------------------------------------------------
        # B. Load source datasets
        # ----------------------------------------------------

        print("\n[1] Loading source datasets...")

        con.execute(f"""
            CREATE OR REPLACE VIEW source_2024 AS
            SELECT *
            FROM read_parquet('{sql_path(INPUT_2024)}')
        """)

        con.execute(f"""
            CREATE OR REPLACE VIEW source_2025 AS
            SELECT *
            FROM read_parquet('{sql_path(INPUT_2025)}')
        """)

        count_2024 = con.execute("""
            SELECT COUNT(*) FROM source_2024
        """).fetchone()[0]

        count_2025 = con.execute("""
            SELECT COUNT(*) FROM source_2025
        """).fetchone()[0]

        print(f"2024 source records: {count_2024:,}")
        print(f"2025 source records: {count_2025:,}")

        # ----------------------------------------------------
        # C. Identify physical sites in 2024
        # ----------------------------------------------------

        print("\n[2] Identifying 2024 physical monitoring sites...")

        con.execute("""
            CREATE OR REPLACE TEMP VIEW sites_2024 AS

            SELECT DISTINCT

                TRY_CAST(
                    TRIM("State Code") AS BIGINT
                ) AS state_key,

                TRY_CAST(
                    TRIM("County Code") AS BIGINT
                ) AS county_key,

                TRY_CAST(
                    TRIM("Site Num") AS BIGINT
                ) AS site_key

            FROM source_2024

            WHERE TRY_CAST(
                TRIM("State Code") AS BIGINT
            ) IS NOT NULL

              AND TRY_CAST(
                TRIM("County Code") AS BIGINT
            ) IS NOT NULL

              AND TRY_CAST(
                TRIM("Site Num") AS BIGINT
            ) IS NOT NULL

        """)

        site_count = con.execute("""
            SELECT COUNT(*) FROM sites_2024
        """).fetchone()[0]

        print(f"2024 reference physical sites: {site_count:,}")

        # ----------------------------------------------------
        # D. Create temporal features
        # ----------------------------------------------------

        print("\n[3] Creating temporal features...")

        create_temporal_view(
            con,
            "source_2024",
            "temporal_2024",
            "2024"
        )

        create_temporal_view(
            con,
            "source_2025",
            "temporal_2025",
            "2025"
        )

        # ----------------------------------------------------
        # E. Classify 2025 observations
        # ----------------------------------------------------

        print("\n[4] Classifying 2025 physical monitoring sites...")

        con.execute("""
            CREATE OR REPLACE TEMP VIEW temporal_2025_classified AS

            SELECT

                t.*,

                CASE

                    WHEN s.state_key IS NOT NULL
                    THEN 'shared_site'

                    ELSE 'new_site'

                END AS site_category

            FROM temporal_2025 t

            LEFT JOIN sites_2024 s

                ON t.state_key = s.state_key

                AND t.county_key = s.county_key

                AND t.site_key = s.site_key

        """)

        # ----------------------------------------------------
        # F. Save temporal datasets
        # ----------------------------------------------------

        print("\n[5] Saving temporal datasets...")

        con.execute(f"""
            COPY (
                SELECT *
                FROM temporal_2024
            )

            TO '{sql_path(TRAIN_2024)}'

            (FORMAT PARQUET, COMPRESSION ZSTD)

        """)

        con.execute(f"""
            COPY (
                SELECT *
                FROM temporal_2025_classified
                WHERE site_category = 'shared_site'
            )

            TO '{sql_path(TEST_SHARED_2025)}'

            (FORMAT PARQUET, COMPRESSION ZSTD)

        """)

        con.execute(f"""
            COPY (
                SELECT *
                FROM temporal_2025_classified
                WHERE site_category = 'new_site'
            )

            TO '{sql_path(TEST_NEW_2025)}'

            (FORMAT PARQUET, COMPRESSION ZSTD)

        """)

        print("All three datasets saved.")

        # ----------------------------------------------------
        # G. Verify datasets
        # ----------------------------------------------------

        print("\n[6] Verifying saved datasets...")

        train = summarise(con, TRAIN_2024)

        shared = summarise(con, TEST_SHARED_2025)

        new = summarise(con, TEST_NEW_2025)

        # ----------------------------------------------------
        # H. Verify physical-site separation
        # ----------------------------------------------------

        overlap = con.execute(f"""

            SELECT COUNT(*)

            FROM (

                SELECT DISTINCT
                    state_key,
                    county_key,
                    site_key

                FROM read_parquet(
                    '{sql_path(TEST_SHARED_2025)}'
                )

                INTERSECT

                SELECT DISTINCT
                    state_key,
                    county_key,
                    site_key

                FROM read_parquet(
                    '{sql_path(TEST_NEW_2025)}'
                )

            )

        """).fetchone()[0]

        incorrect_shared = con.execute(f"""

            SELECT COUNT(*)

            FROM (

                SELECT DISTINCT
                    t.state_key,
                    t.county_key,
                    t.site_key

                FROM read_parquet(
                    '{sql_path(TEST_SHARED_2025)}'
                ) t

                ANTI JOIN sites_2024 s

                USING (
                    state_key,
                    county_key,
                    site_key
                )

            )

        """).fetchone()[0]

        incorrect_new = con.execute(f"""

            SELECT COUNT(*)

            FROM (

                SELECT DISTINCT
                    t.state_key,
                    t.county_key,
                    t.site_key

                FROM read_parquet(
                    '{sql_path(TEST_NEW_2025)}'
                ) t

                INNER JOIN sites_2024 s

                USING (
                    state_key,
                    county_key,
                    site_key
                )

            )

        """).fetchone()[0]

        # ----------------------------------------------------
        # I. Print results
        # ----------------------------------------------------

        def print_summary(label, result):

            print(f"\n{label}")

            print(f"Rows: {result[0]:,}")

            print(f"Physical sites: {result[1]:,}")

            print(f"Invalid targets: {result[2]:,}")

            print(
                f"Incomplete predictors: {result[3]:,}"
            )

            print(f"First date: {result[4]}")

            print(f"Last date: {result[5]}")

        print("\n" + "=" * 75)
        print("TEMPORAL DATASET SUMMARY")
        print("=" * 75)

        print_summary("2024 TRAINING DATA", train)

        print_summary(
            "2025 SHARED-SITE TEST DATA",
            shared
        )

        print_summary(
            "2025 NEW-SITE TEST DATA",
            new
        )

        # ----------------------------------------------------
        # J. Final verification
        # ----------------------------------------------------

        checks = {

            "Training contains only 2024": (
                train[4] is not None
                and train[5] is not None
                and str(train[4]) >= "2024-01-01"
                and str(train[5]) <= "2024-12-31"
            ),

            "Shared-site test contains only 2025": (
                shared[4] is not None
                and shared[5] is not None
                and str(shared[4]) >= "2025-01-01"
                and str(shared[5]) <= "2025-12-31"
            ),

            "New-site test contains only 2025": (
                new[4] is not None
                and new[5] is not None
                and str(new[4]) >= "2025-01-01"
                and str(new[5]) <= "2025-12-31"
            ),

            "No invalid targets": (
                train[2] == 0
                and shared[2] == 0
                and new[2] == 0
            ),

            "No incomplete predictors": (
                train[3] == 0
                and shared[3] == 0
                and new[3] == 0
            ),

            "No shared/new site overlap": overlap == 0,

            "Shared sites correctly classified": (
                incorrect_shared == 0
            ),

            "New sites correctly classified": (
                incorrect_new == 0
            ),

            "All datasets contain observations": (
                train[0] > 0
                and shared[0] > 0
                and new[0] > 0
            )

        }

        print("\n" + "=" * 75)
        print("FINAL VERIFICATION")
        print("=" * 75)

        for label, passed in checks.items():

            print(
                f"{label}: "
                f"{'PASS' if passed else 'FAIL'}"
            )

        # ----------------------------------------------------
        # K. Save summary report
        # ----------------------------------------------------

        report_lines = [

            "TEMPORAL DATASET SUMMARY",

            "=" * 75,

            f"2024 source records: {count_2024:,}",

            f"2025 source records: {count_2025:,}",

            f"2024 reference sites: {site_count:,}",

            "",

            f"2024 training: {train}",

            f"2025 shared-site test: {shared}",

            f"2025 new-site test: {new}",

            "",

            f"Shared/new site overlap: {overlap}",

            f"Incorrect shared sites: {incorrect_shared}",

            f"Incorrect new sites: {incorrect_new}",

            "",

            "FINAL VERIFICATION"

        ]

        for label, passed in checks.items():

            report_lines.append(
                f"{label}: {'PASS' if passed else 'FAIL'}"
            )

        SUMMARY_FILE.write_text(
            "\n".join(report_lines),
            encoding="utf-8"
        )

        print(f"\nSummary saved: {SUMMARY_FILE}")

        if not all(checks.values()):

            raise RuntimeError(
                "Temporal dataset verification failed. "
                "Do not proceed to model training."
            )

        print("\nTemporal dataset creation completed successfully.")

        print("\nSaved files:")

        print(TRAIN_2024)

        print(TEST_SHARED_2025)

        print(TEST_NEW_2025)

    finally:

        con.close()


# ============================================================
# 6. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
