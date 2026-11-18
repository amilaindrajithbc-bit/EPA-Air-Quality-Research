

from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_FILE = (
    ROOT / "data" / "processed" / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)
SPLIT_FILE = (
    ROOT / "data" / "processed" / "spatial_split"
    / "site_split_2024.csv"
)
OUTPUT_DIR = ROOT / "data" / "processed" / "spatial_dataset"

TRAIN_FILE = OUTPUT_DIR / "spatial_train_2024.parquet"
TEST_FILE = OUTPUT_DIR / "spatial_test_2024.parquet"


def sql_path(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def main():
    print("=" * 70)
    print("BUILD SPATIAL TRAINING AND TEST DATASETS")
    print("=" * 70)

    for path in (INPUT_FILE, SPLIT_FILE):
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    try:
        # ----------------------------------------------------
        # A. Load split manifest and normalise numeric keys
        # ----------------------------------------------------
        manifest_path = sql_path(SPLIT_FILE)

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW manifest_raw AS
            SELECT
                TRIM(state_code) AS state_code_original,
                TRIM(county_code) AS county_code_original,
                TRIM(site_num) AS site_num_original,
                LOWER(TRIM(split)) AS split,

                TRY_CAST(TRIM(state_code) AS BIGINT) AS state_key,
                TRY_CAST(TRIM(county_code) AS BIGINT) AS county_key,
                TRY_CAST(TRIM(site_num) AS BIGINT) AS site_key

            FROM read_csv_auto(
                '{manifest_path}',
                header = true,
                all_varchar = true
            )
        """)

        invalid_manifest = con.execute("""
            SELECT COUNT(*)
            FROM manifest_raw
            WHERE state_key IS NULL
               OR county_key IS NULL
               OR site_key IS NULL
               OR split NOT IN ('train', 'test')
        """).fetchone()[0]

        if invalid_manifest:
            raise ValueError(
                f"Invalid manifest rows: {invalid_manifest}"
            )

        con.execute("""
            CREATE OR REPLACE TEMP VIEW manifest AS
            SELECT
                state_key,
                county_key,
                site_key,
                split
            FROM manifest_raw
        """)

        manifest_stats = con.execute("""
            SELECT
                COUNT(*),
                COUNT(DISTINCT (
                    state_key, county_key, site_key
                )),
                COUNT(*) FILTER (WHERE split = 'train'),
                COUNT(*) FILTER (WHERE split = 'test')
            FROM manifest
        """).fetchone()

        print(f"Manifest rows: {manifest_stats[0]}")
        print(f"Unique physical sites: {manifest_stats[1]}")
        print(f"Training sites: {manifest_stats[2]}")
        print(f"Test sites: {manifest_stats[3]}")

        if manifest_stats[0] != manifest_stats[1]:
            raise ValueError("Duplicate site keys in manifest.")

        # ----------------------------------------------------
        # B. Read source observations
        # ----------------------------------------------------
        input_path = sql_path(INPUT_FILE)

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW observations AS
            SELECT
                *,
                TRY_CAST(TRIM("State Code") AS BIGINT) AS state_key,
                TRY_CAST(TRIM("County Code") AS BIGINT) AS county_key,
                TRY_CAST(TRIM("Site Num") AS BIGINT) AS site_key
            FROM read_parquet('{input_path}')
        """)

        total_rows = con.execute("""
            SELECT COUNT(*) FROM observations
        """).fetchone()[0]

        print(f"\nInput observations: {total_rows:,}")

        invalid_keys = con.execute("""
            SELECT COUNT(*)
            FROM observations
            WHERE state_key IS NULL
               OR county_key IS NULL
               OR site_key IS NULL
        """).fetchone()[0]

        if invalid_keys:
            raise ValueError(
                f"Observations with invalid physical-site keys: {invalid_keys}"
            )

        # ----------------------------------------------------
        # C. Match every observation to exactly one site split
        # ----------------------------------------------------
        duplicate_manifest_keys = con.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT state_key, county_key, site_key
                FROM manifest
                GROUP BY state_key, county_key, site_key
                HAVING COUNT(*) <> 1
            )
        """).fetchone()[0]

        if duplicate_manifest_keys:
            raise ValueError("Manifest site keys are not unique.")

        con.execute("""
            CREATE OR REPLACE TEMP VIEW matched AS
            SELECT
                o.*,
                m.split AS spatial_split
            FROM observations o
            INNER JOIN manifest m
                ON o.state_key = m.state_key
                AND o.county_key = m.county_key
                AND o.site_key = m.site_key
        """)

        matched_rows = con.execute("""
            SELECT COUNT(*) FROM matched
        """).fetchone()[0]

        unmatched_rows = total_rows - matched_rows

        print(f"Matched observations: {matched_rows:,}")
        print(f"Unmatched observations: {unmatched_rows:,}")

        if unmatched_rows != 0 or matched_rows != total_rows:
            raise ValueError(
                "Not every observation matched to the site manifest."
            )

        # ----------------------------------------------------
        # D. Create spatial modelling features
        # ----------------------------------------------------
        # Target is contemporaneous PM2.5.
        # Permitted predictors: hour, day of week, month,
        # latitude and longitude.
        #
        # Site identifiers are retained for audit only.
        # Negative target values and invalid feature rows are
        # excluded from this modelling dataset.

        con.execute("""
            CREATE OR REPLACE TEMP VIEW spatial_features AS
            SELECT
                TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) AS target_pm25,

                EXTRACT(
                    HOUR FROM TRY_CAST("Time Local" AS TIME)
                ) AS hour,

                EXTRACT(
                    DOW FROM TRY_CAST("Date Local" AS DATE)
                ) AS day_of_week,

                EXTRACT(
                    MONTH FROM TRY_CAST("Date Local" AS DATE)
                ) AS month,

                TRY_CAST(Latitude AS DOUBLE) AS latitude,
                TRY_CAST(Longitude AS DOUBLE) AS longitude,

                TRIM("State Code") AS state_code,
                TRIM("County Code") AS county_code,
                TRIM("Site Num") AS site_num,

                state_key,
                county_key,
                site_key,
                spatial_split

            FROM matched

            WHERE TRY_CAST("Sample Measurement" AS DOUBLE) >= 0
              AND TRY_CAST("Date Local" AS DATE) IS NOT NULL
              AND TRY_CAST("Time Local" AS TIME) IS NOT NULL
              AND TRY_CAST(Latitude AS DOUBLE) BETWEEN -90 AND 90
              AND TRY_CAST(Longitude AS DOUBLE) BETWEEN -180 AND 180
        """)

        # ----------------------------------------------------
        # E. Write training and test datasets
        # ----------------------------------------------------
        train_path = sql_path(TRAIN_FILE)
        test_path = sql_path(TEST_FILE)

        con.execute(f"""
            COPY (
                SELECT *
                FROM spatial_features
                WHERE spatial_split = 'train'
            )
            TO '{train_path}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

        con.execute(f"""
            COPY (
                SELECT *
                FROM spatial_features
                WHERE spatial_split = 'test'
            )
            TO '{test_path}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

        # ----------------------------------------------------
        # F. Verify saved datasets
        # ----------------------------------------------------
        def summarise(path):
            p = sql_path(path)
            return con.execute(f"""
                SELECT
                    COUNT(*) AS rows,
                    COUNT(DISTINCT (
                        state_key, county_key, site_key
                    )) AS sites,
                    COUNT(*) FILTER (
                        WHERE target_pm25 < 0
                           OR target_pm25 IS NULL
                    ) AS invalid_targets,
                    COUNT(*) FILTER (
                        WHERE hour IS NULL
                           OR day_of_week IS NULL
                           OR month IS NULL
                           OR latitude IS NULL
                           OR longitude IS NULL
                    ) AS incomplete_features
                FROM read_parquet('{p}')
            """).fetchone()

        train = summarise(TRAIN_FILE)
        test = summarise(TEST_FILE)

        overlap = con.execute(f"""
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT state_key, county_key, site_key
                FROM read_parquet('{train_path}')
                INTERSECT
                SELECT DISTINCT state_key, county_key, site_key
                FROM read_parquet('{test_path}')
            )
        """).fetchone()[0]

        wrong_assignment = con.execute(f"""
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT
                    d.state_key, d.county_key, d.site_key,
                    d.spatial_split, m.split AS expected_split
                FROM (
                    SELECT state_key, county_key, site_key, spatial_split
                    FROM read_parquet('{train_path}')
                    UNION ALL
                    SELECT state_key, county_key, site_key, spatial_split
                    FROM read_parquet('{test_path}')
                ) d
                INNER JOIN manifest m
                    ON d.state_key = m.state_key
                    AND d.county_key = m.county_key
                    AND d.site_key = m.site_key
                WHERE d.spatial_split <> m.split
            )
        """).fetchone()[0]

        print("\n" + "=" * 70)
        print("SPATIAL DATASET SUMMARY")
        print("=" * 70)

        print("\nTRAINING DATA")
        print(f"Rows: {train[0]:,}")
        print(f"Physical sites represented: {train[1]}")
        print(f"Invalid targets: {train[2]}")
        print(f"Incomplete predictor rows: {train[3]}")

        print("\nTEST DATA")
        print(f"Rows: {test[0]:,}")
        print(f"Physical sites represented: {test[1]}")
        print(f"Invalid targets: {test[2]}")
        print(f"Incomplete predictor rows: {test[3]}")

        print(f"\nTrain/test site overlap: {overlap}")
        print(f"Incorrect site assignments: {wrong_assignment}")

        checks = {
            "All observations matched": matched_rows == total_rows,
            "No physical-site overlap": overlap == 0,
            "No invalid targets": train[2] == 0 and test[2] == 0,
            "No incomplete predictors": train[3] == 0 and test[3] == 0,
            "Site assignments match manifest": wrong_assignment == 0,
            "Both datasets contain rows": train[0] > 0 and test[0] > 0,
        }

        print("\nFINAL VERIFICATION")
        for label, passed in checks.items():
            print(f"{label}: {'PASS' if passed else 'FAIL'}")

        if not all(checks.values()):
            raise RuntimeError(
                "Verification failed. Do not proceed to model training."
            )

        print("\nSaved files:")
        print(TRAIN_FILE)
        print(TEST_FILE)
        print("\nSpatial dataset creation completed successfully.")

    finally:
        con.close()


if __name__ == "__main__":
    main()
