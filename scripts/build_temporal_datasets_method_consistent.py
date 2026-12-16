
from pathlib import Path
import duckdb


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_DIR = (
    ROOT / "data" / "processed" / "method_filtered"
)

# New output directory.
# Original matched datasets will remain untouched.
OUTPUT_DIR = (
    ROOT / "data" / "processed"
    / "matched_temporal_dataset_method_consistent"
)

REPORT_DIR = (
    ROOT / "reports"
    / "matched_temporal_analysis_method_consistent"
)

TEMP_DIR = (
    ROOT / "temp"
    / "duckdb_matched_temporal_method_consistent"
)

INPUTS = {
    "2024": INPUT_DIR / "pm25_2024_method_filtered.parquet",
    "2025": INPUT_DIR / "pm25_2025_method_filtered.parquet",
}

OUTPUTS = {
    "2024": OUTPUT_DIR / "matched_train_2024.parquet",
    "shared": OUTPUT_DIR / "matched_test_2025_shared.parquet",
    "new": OUTPUT_DIR / "matched_test_2025_new.parquet",
}

SUMMARY_FILE = REPORT_DIR / "matched_temporal_summary.txt"

EXPECTED_ROWS = {
    "2024": 8_025_705,
    "2025": 8_288_413,
}


def sql_path(path):
    """
    Convert a Windows path into a DuckDB-compatible path.
    """
    return (
        str(path.resolve())
        .replace("\\", "/")
        .replace("'", "''")
    )


# ============================================================
# 2. CREATE OBSERVATION VIEW
# ============================================================

def create_observation_view(con, year):

    source = sql_path(INPUTS[year])

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW observations_{year} AS

        SELECT

            TRIM("State Code") AS state_code,
            TRIM("County Code") AS county_code,
            TRIM("Site Num") AS site_num,
            TRIM("POC") AS poc,

            TRY_CAST(
                "Sample Measurement" AS DOUBLE
            ) AS measurement,

            TRY_CAST(
                CONCAT(
                    TRIM("Date GMT"),
                    ' ',
                    TRIM("Time GMT")
                ) AS TIMESTAMP
            ) AS timestamp_gmt,

            TRY_CAST(
                "Date Local" AS DATE
            ) AS date_local,

            TRY_CAST(
                "Time Local" AS TIME
            ) AS time_local,

            TRY_CAST(
                "Latitude" AS DOUBLE
            ) AS latitude,

            TRY_CAST(
                "Longitude" AS DOUBLE
            ) AS longitude,

            NULLIF(
                TRIM("Qualifier"),
                ''
            ) AS qualifier,

            -- Treat empty Method Codes as NULL.
            NULLIF(
                TRIM("Method Code"),
                ''
            ) AS method_code,

            "Method Name" AS method_name

        FROM read_parquet('{source}')

        WHERE "Parameter Code" = '88101'
    """)


# ============================================================
# 3. CREATE EXACT ONE-HOUR METHOD-CONSISTENT PAIRS
# ============================================================

def create_pair_views(con, year):

    current = f"observations_{year}"

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW all_pairs_{year} AS

        SELECT

            current.state_code,
            current.county_code,
            current.site_num,
            current.poc,

            current.timestamp_gmt AS target_timestamp_gmt,
            previous.timestamp_gmt AS lag_timestamp_gmt,

            current.date_local,
            current.time_local,

            current.measurement AS target_pm25,
            previous.measurement AS lag_pm25,

            current.latitude,
            current.longitude,

            current.qualifier AS target_qualifier,
            previous.qualifier AS lag_qualifier,

            current.method_code AS target_method_code,
            previous.method_code AS lag_method_code,

            current.method_name AS target_method_name,
            previous.method_name AS lag_method_name

        FROM {current} current

        INNER JOIN {current} previous

            ON current.state_code = previous.state_code
            AND current.county_code = previous.county_code
            AND current.site_num = previous.site_num
            AND current.poc = previous.poc

            -- Exact one-hour interval.
            AND current.timestamp_gmt =
                previous.timestamp_gmt + INTERVAL '1 hour'

            -- Both observations must have a valid Method Code.
            AND current.method_code IS NOT NULL
            AND previous.method_code IS NOT NULL

            -- Method Code must remain consistent across the pair.
            AND current.method_code = previous.method_code

        WHERE current.timestamp_gmt IS NOT NULL
          AND previous.timestamp_gmt IS NOT NULL

          AND current.measurement IS NOT NULL
          AND previous.measurement IS NOT NULL

          AND current.date_local IS NOT NULL
          AND current.time_local IS NOT NULL
    """)

    # Primary eligibility:
    # Both target and lag PM2.5 measurements must be nonnegative.

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW eligible_pairs_{year} AS

        SELECT
            *,

            EXTRACT(HOUR FROM time_local) AS hour,

            EXTRACT(DOW FROM date_local) AS day_of_week,

            EXTRACT(MONTH FROM date_local) AS month

        FROM all_pairs_{year}

        WHERE target_pm25 >= 0
          AND lag_pm25 >= 0
    """)


# ============================================================
# 4. IDENTIFY SHARED AND NEW PHYSICAL SITES
# ============================================================

def create_site_classification(con):

    con.execute("""
        CREATE OR REPLACE TEMP VIEW sites_2024 AS

        SELECT DISTINCT

            state_code,
            county_code,
            site_num

        FROM observations_2024

        WHERE state_code IS NOT NULL
          AND county_code IS NOT NULL
          AND site_num IS NOT NULL
    """)

    con.execute("""
        CREATE OR REPLACE TEMP VIEW eligible_2025_classified AS

        SELECT

            p.*,

            CASE

                WHEN s.state_code IS NOT NULL
                    THEN 'shared_site'

                ELSE 'new_site'

            END AS site_category

        FROM eligible_pairs_2025 p

        LEFT JOIN sites_2024 s

            ON p.state_code = s.state_code
            AND p.county_code = s.county_code
            AND p.site_num = s.site_num
    """)


# ============================================================
# 5. SAVE PARQUET DATASETS
# ============================================================

def save_datasets(con):

    print("\nSaving matched datasets...")

    con.execute(f"""
        COPY (

            SELECT *
            FROM eligible_pairs_2024

        )

        TO '{sql_path(OUTPUTS["2024"])}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    con.execute(f"""
        COPY (

            SELECT *
            FROM eligible_2025_classified

            WHERE site_category = 'shared_site'

        )

        TO '{sql_path(OUTPUTS["shared"])}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    con.execute(f"""
        COPY (

            SELECT *
            FROM eligible_2025_classified

            WHERE site_category = 'new_site'

        )

        TO '{sql_path(OUTPUTS["new"])}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    print("All three matched datasets saved.")


# ============================================================
# 6. GENERATE RECONCILIATION REPORT
# ============================================================

def get_pair_summary(con, year):

    return con.execute(f"""

        SELECT

            (
                SELECT COUNT(*)
                FROM all_pairs_{year}
            ) AS exact_method_consistent_pairs,

            (
                SELECT COUNT(*)
                FROM all_pairs_{year}
                WHERE target_pm25 < 0
                   OR lag_pm25 < 0
            ) AS negative_pairs,

            (
                SELECT COUNT(*)
                FROM eligible_pairs_{year}
            ) AS eligible_pairs,

            (
                SELECT COUNT(*)
                FROM eligible_pairs_{year}
                WHERE latitude IS NULL
                   OR longitude IS NULL
                   OR latitude NOT BETWEEN -90 AND 90
                   OR longitude NOT BETWEEN -180 AND 180
            ) AS invalid_coordinates

    """).fetchone()


def get_output_count(con, path):

    return con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(path)]
    ).fetchone()[0]


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    # Create new output directories.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Verify source files exist.
    for path in INPUTS.values():

        if not path.is_file():
            raise FileNotFoundError(
                f"Input Parquet file not found: {path}"
            )

    con = duckdb.connect()

    try:

        # Control resource usage for the 16 GB RAM machine.
        con.execute("SET memory_limit = '8GB'")
        con.execute("SET threads = 4")

        con.execute(
            f"SET temp_directory = '{sql_path(TEMP_DIR)}'"
        )

        con.execute(
            "SET preserve_insertion_order = false"
        )

        print("=" * 75)
        print(
            "METHOD-CONSISTENT MATCHED TEMPORAL DATASET CONSTRUCTION"
        )
        print("=" * 75)

        # ----------------------------------------------------
        # A. Load and verify observations.
        # ----------------------------------------------------

        for year in ("2024", "2025"):

            print(f"\n[{year}] Loading observations...")

            create_observation_view(con, year)

            count = con.execute(
                f"SELECT COUNT(*) FROM observations_{year}"
            ).fetchone()[0]

            print(f"Source rows: {count:,}")

            if count != EXPECTED_ROWS[year]:

                raise ValueError(
                    f"Unexpected {year} row count: "
                    f"{count:,}. "
                    f"Expected: {EXPECTED_ROWS[year]:,}"
                )

        # ----------------------------------------------------
        # B. Construct exact one-hour method-consistent pairs.
        # ----------------------------------------------------

        for year in ("2024", "2025"):

            print(
                f"\n[{year}] Constructing "
                "method-consistent one-hour pairs..."
            )

            create_pair_views(con, year)

            result = get_pair_summary(con, year)

            print(
                f"Eligible method-consistent pairs "
                f"before nonnegative filter: {result[0]:,}"
            )

            print(
                f"Negative pairs excluded: {result[1]:,}"
            )

            print(
                f"Primary eligible pairs: {result[2]:,}"
            )

            print(
                f"Invalid coordinate pairs: {result[3]:,}"
            )

        # ----------------------------------------------------
        # C. Classify shared and new physical sites.
        # ----------------------------------------------------

        print(
            "\nClassifying 2025 shared and new physical sites..."
        )

        create_site_classification(con)

        # ----------------------------------------------------
        # D. Save the three datasets.
        # ----------------------------------------------------

        save_datasets(con)

        # ----------------------------------------------------
        # E. Verify saved output counts.
        # ----------------------------------------------------

        print("\nVerifying saved Parquet datasets...")

        counts = {

            "2024 training": get_output_count(
                con,
                OUTPUTS["2024"]
            ),

            "2025 shared-site test": get_output_count(
                con,
                OUTPUTS["shared"]
            ),

            "2025 new-site test": get_output_count(
                con,
                OUTPUTS["new"]
            ),
        }

        # ----------------------------------------------------
        # F. Count shared and new physical sites.
        # ----------------------------------------------------

        shared_sites = con.execute("""

            SELECT COUNT(DISTINCT (
                state_code,
                county_code,
                site_num
            ))

            FROM read_parquet(?)

        """, [str(OUTPUTS["shared"])]).fetchone()[0]

        new_sites = con.execute("""

            SELECT COUNT(DISTINCT (
                state_code,
                county_code,
                site_num
            ))

            FROM read_parquet(?)

        """, [str(OUTPUTS["new"])]).fetchone()[0]

        # ----------------------------------------------------
        # G. Verify shared/new site separation.
        # ----------------------------------------------------

        overlap = con.execute("""

            SELECT COUNT(*)

            FROM (

                SELECT DISTINCT
                    state_code,
                    county_code,
                    site_num

                FROM read_parquet(?)

                INTERSECT

                SELECT DISTINCT
                    state_code,
                    county_code,
                    site_num

                FROM read_parquet(?)

            )

        """, [

            str(OUTPUTS["shared"]),
            str(OUTPUTS["new"])

        ]).fetchone()[0]

        # ----------------------------------------------------
        # H. Reconcile output counts.
        # ----------------------------------------------------

        summary_2024 = get_pair_summary(con, "2024")
        summary_2025 = get_pair_summary(con, "2025")

        checks = {

            "2024 output matches eligible pairs":

                counts["2024 training"]
                == summary_2024[2],

            "2025 shared and new outputs reconcile":

                counts["2025 shared-site test"]
                + counts["2025 new-site test"]
                == summary_2025[2],

            "No physical-site overlap":

                overlap == 0,

            "2024 output is non-empty":

                counts["2024 training"] > 0,

            "2025 shared output is non-empty":

                counts["2025 shared-site test"] > 0,

            "2025 new output is non-empty":

                counts["2025 new-site test"] > 0,

        }

        # ----------------------------------------------------
        # I. Display final summary.
        # ----------------------------------------------------

        print("\n" + "=" * 75)
        print("FINAL DATASET SUMMARY")
        print("=" * 75)

        for label, count in counts.items():

            print(f"{label}: {count:,}")

        print(
            f"\nShared physical sites: {shared_sites:,}"
        )

        print(
            f"New physical sites: {new_sites:,}"
        )

        print(
            f"Shared/new site overlap: {overlap:,}"
        )

        print("\nFINAL VERIFICATION")

        for label, passed in checks.items():

            print(
                f"{label}: "
                f"{'PASS' if passed else 'FAIL'}"
            )

        # ----------------------------------------------------
        # J. Generate report.
        # ----------------------------------------------------

        report = [

            "METHOD-CONSISTENT MATCHED TEMPORAL DATASET SUMMARY",

            "=" * 75,

            "",

            "PAIR CONSTRUCTION",

            f"2024 method-consistent pairs: {summary_2024[0]:,}",

            f"2024 negative pairs: {summary_2024[1]:,}",

            f"2024 eligible pairs: {summary_2024[2]:,}",

            "",

            f"2025 method-consistent pairs: {summary_2025[0]:,}",

            f"2025 negative pairs: {summary_2025[1]:,}",

            f"2025 eligible pairs: {summary_2025[2]:,}",

            "",

            "OUTPUT DATASETS",

            f"2024 training rows: {counts['2024 training']:,}",

            f"2025 shared rows: {counts['2025 shared-site test']:,}",

            f"2025 new rows: {counts['2025 new-site test']:,}",

            "",

            f"Shared physical sites: {shared_sites:,}",

            f"New physical sites: {new_sites:,}",

            f"Shared/new site overlap: {overlap:,}",

            "",

            "FINAL VERIFICATION",

        ]

        for label, passed in checks.items():

            report.append(
                f"{label}: {'PASS' if passed else 'FAIL'}"
            )

        SUMMARY_FILE.write_text(
            "\n".join(report),
            encoding="utf-8"
        )

        print(
            f"\nReport saved: {SUMMARY_FILE}"
        )

        # ----------------------------------------------------
        # K. Stop if any verification fails.
        # ----------------------------------------------------

        if not all(checks.values()):

            raise RuntimeError(
                "Dataset verification failed. "
                "Do not proceed to model training."
            )

        print(
            "\nMethod-consistent matched temporal "
            "dataset construction completed successfully."
        )

    finally:

        con.close()


if __name__ == "__main__":

    main()
