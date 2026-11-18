
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

DATA_DIR = ROOT / "data" / "processed" / "method_filtered"
TEMPORAL_DIR = ROOT / "data" / "processed" / "temporal_dataset"

OUTPUT_DIR = (
    ROOT / "reports" / "data_quality_audit"
    / "temporal_site_eligibility"
)

OUTPUT_FILE = OUTPUT_DIR / "temporal_site_eligibility_audit.csv"


def sql_path(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def main():

    inputs = [
        DATA_DIR / "pm25_2024_method_filtered.parquet",
        DATA_DIR / "pm25_2025_method_filtered.parquet",
        TEMPORAL_DIR / "temporal_train_2024.parquet",
        TEMPORAL_DIR / "temporal_test_2025_shared_sites.parquet",
        TEMPORAL_DIR / "temporal_test_2025_new_sites.parquet",
    ]

    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {OUTPUT_FILE}"
        )

    con = duckdb.connect()

    try:
        # 1. Raw 2024 physical sites
        con.execute(f"""
            CREATE TEMP VIEW raw_sites_2024 AS
            SELECT DISTINCT
                TRY_CAST(TRIM("State Code") AS BIGINT) AS state_key,
                TRY_CAST(TRIM("County Code") AS BIGINT) AS county_key,
                TRY_CAST(TRIM("Site Num") AS BIGINT) AS site_key
            FROM read_parquet('{sql_path(inputs[0])}')
            WHERE TRY_CAST(TRIM("State Code") AS BIGINT) IS NOT NULL
              AND TRY_CAST(TRIM("County Code") AS BIGINT) IS NOT NULL
              AND TRY_CAST(TRIM("Site Num") AS BIGINT) IS NOT NULL
        """)

        # 2. Sites that actually contributed eligible 2024 training data
        con.execute(f"""
            CREATE TEMP VIEW eligible_sites_2024 AS
            SELECT DISTINCT state_key, county_key, site_key
            FROM read_parquet('{sql_path(inputs[2])}')
        """)

        # 3. All eligible 2025 sites and their observation counts
        con.execute(f"""
            CREATE TEMP VIEW eligible_2025 AS
            SELECT
                state_key,
                county_key,
                site_key,
                COUNT(*) AS observations
            FROM read_parquet('{sql_path(inputs[3])}')
            GROUP BY state_key, county_key, site_key

            UNION ALL

            SELECT
                state_key,
                county_key,
                site_key,
                COUNT(*) AS observations
            FROM read_parquet('{sql_path(inputs[4])}')
            GROUP BY state_key, county_key, site_key
        """)

        con.execute("""
            CREATE TEMP VIEW sites_2025 AS
            SELECT
                state_key,
                county_key,
                site_key,
                SUM(observations) AS observations
            FROM eligible_2025
            GROUP BY state_key, county_key, site_key
        """)

        # 4. Compare both definitions
        comparison = con.execute("""
            SELECT
                COUNT(*) AS total_2025_sites,

                COUNT(*) FILTER (
                    WHERE r.state_key IS NOT NULL
                ) AS shared_under_raw_definition,

                COUNT(*) FILTER (
                    WHERE e.state_key IS NOT NULL
                ) AS shared_under_eligible_definition,

                COUNT(*) FILTER (
                    WHERE r.state_key IS NULL
                ) AS new_under_raw_definition,

                COUNT(*) FILTER (
                    WHERE e.state_key IS NULL
                ) AS new_under_eligible_definition,

                COUNT(*) FILTER (
                    WHERE r.state_key IS NOT NULL
                      AND e.state_key IS NULL
                ) AS raw_shared_but_no_eligible_2024_training,

                COUNT(*) FILTER (
                    WHERE r.state_key IS NULL
                      AND e.state_key IS NOT NULL
                ) AS raw_new_but_eligible_2024_training

            FROM sites_2025 t

            LEFT JOIN raw_sites_2024 r
                USING (state_key, county_key, site_key)

            LEFT JOIN eligible_sites_2024 e
                USING (state_key, county_key, site_key)
        """).df()

        # 5. Count observations affected by changed classification
        affected = con.execute("""
            SELECT
                COUNT(*) FILTER (
                    WHERE r.state_key IS NOT NULL
                      AND e.state_key IS NULL
                ) AS observations_changing_shared_to_new,

                COUNT(*) FILTER (
                    WHERE r.state_key IS NULL
                      AND e.state_key IS NOT NULL
                ) AS observations_changing_new_to_shared

            FROM sites_2025 t

            LEFT JOIN raw_sites_2024 r
                USING (state_key, county_key, site_key)

            LEFT JOIN eligible_sites_2024 e
                USING (state_key, county_key, site_key)
        """).df()

        # 6. Count sites in each reference population
        populations = con.execute("""
            SELECT
                (SELECT COUNT(*) FROM raw_sites_2024)
                    AS raw_2024_sites,

                (SELECT COUNT(*) FROM eligible_sites_2024)
                    AS eligible_2024_training_sites,

                (SELECT COUNT(*) FROM sites_2025)
                    AS eligible_2025_sites
        """).df()

        result = pd.concat(
            [populations, comparison, affected],
            axis=1
        )

        print("\n" + "=" * 70)
        print("TEMPORAL PHYSICAL-SITE ELIGIBILITY AUDIT")
        print("=" * 70)

        print("\nSite populations:")
        print(populations.to_string(index=False))

        print("\nClassification comparison:")
        print(comparison.to_string(index=False))

        print("\n2025 observations affected:")
        print(affected.to_string(index=False))

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        result.to_csv(OUTPUT_FILE, index=False)

        print(f"\nReport saved: {OUTPUT_FILE}")

    finally:
        con.close()


if __name__ == "__main__":
    main()
