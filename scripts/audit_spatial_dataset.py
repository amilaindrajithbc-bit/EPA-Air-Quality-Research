
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

TRAIN_FILE = (
    ROOT / "data" / "processed" / "spatial_dataset"
    / "spatial_train_2024.parquet"
)
TEST_FILE = (
    ROOT / "data" / "processed" / "spatial_dataset"
    / "spatial_test_2024.parquet"
)

REPORT_DIR = ROOT / "reports" / "data_quality_audit"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def sql_path(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "''")

def main():
    con = duckdb.connect()

    try:
        for path in (TRAIN_FILE, TEST_FILE):
            if not path.exists():
                raise FileNotFoundError(f"Missing dataset: {path}")

        train_path = sql_path(TRAIN_FILE)
        test_path = sql_path(TEST_FILE)

        print("=" * 70)
        print("SPATIAL DATASET DISTRIBUTION AUDIT")
        print("=" * 70)

        for label, path in [
            ("TRAINING", train_path),
            ("TEST", test_path),
        ]:
            print(f"\n{label} DATA")
            print("-" * 70)

            stats = con.execute(f"""
                SELECT
                    COUNT(*) AS rows,
                    COUNT(DISTINCT (
                        state_key, county_key, site_key
                    )) AS sites,
                    MIN(target_pm25) AS minimum,
                    QUANTILE_CONT(target_pm25, 0.25) AS q1,
                    MEDIAN(target_pm25) AS median,
                    AVG(target_pm25) AS mean,
                    QUANTILE_CONT(target_pm25, 0.75) AS q3,
                    MAX(target_pm25) AS maximum,
                    STDDEV_SAMP(target_pm25) AS standard_deviation,
                    COUNT(*) FILTER (
                        WHERE target_pm25 >= 35
                    ) AS readings_ge_35,
                    COUNT(*) FILTER (
                        WHERE target_pm25 >= 100
                    ) AS readings_ge_100
                FROM read_parquet('{path}')
            """).fetchone()

            print(f"Rows: {stats[0]:,}")
            print(f"Physical sites: {stats[1]:,}")
            print(f"Minimum PM2.5: {stats[2]:.3f}")
            print(f"25th percentile: {stats[3]:.3f}")
            print(f"Median PM2.5: {stats[4]:.3f}")
            print(f"Mean PM2.5: {stats[5]:.3f}")
            print(f"75th percentile: {stats[6]:.3f}")
            print(f"Maximum PM2.5: {stats[7]:.3f}")
            print(f"Standard deviation: {stats[8]:.3f}")
            print(f"Readings >= 35: {stats[9]:,}")
            print(f"Readings >= 100: {stats[10]:,}")

        # Check whether some sites contribute much more data
        # than others in each partition.
        for label, path in [
            ("TRAINING", train_path),
            ("TEST", test_path),
        ]:
            print(f"\n{label} OBSERVATIONS PER SITE")
            print("-" * 70)

            rows = con.execute(f"""
                SELECT
                    COUNT(*) AS sites,
                    MIN(n) AS minimum_rows_per_site,
                    MEDIAN(n) AS median_rows_per_site,
                    AVG(n) AS mean_rows_per_site,
                    MAX(n) AS maximum_rows_per_site
                FROM (
                    SELECT
                        state_key, county_key, site_key,
                        COUNT(*) AS n
                    FROM read_parquet('{path}')
                    GROUP BY state_key, county_key, site_key
                )
            """).fetchone()

            print(f"Sites: {rows[0]:,}")
            print(f"Minimum rows/site: {rows[1]:,}")
            print(f"Median rows/site: {rows[2]:,.1f}")
            print(f"Mean rows/site: {rows[3]:,.1f}")
            print(f"Maximum rows/site: {rows[4]:,}")

        print("\nAudit complete. No input data was modified.")

    finally:
        con.close()

if __name__ == "__main__":
    main()
