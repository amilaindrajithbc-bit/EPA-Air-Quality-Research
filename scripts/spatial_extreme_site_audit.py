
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


def sql_path(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    try:
        for label, file_path in [
            ("TRAIN", TRAIN_FILE),
            ("TEST", TEST_FILE),
        ]:
            if not file_path.exists():
                raise FileNotFoundError(file_path)

            p = sql_path(file_path)

            print("\n" + "=" * 70)
            print(f"{label}: EXTREME READING AUDIT")
            print("=" * 70)

            # Counts by threshold
            thresholds = con.execute(f"""
                SELECT
                    COUNT(*) FILTER (WHERE target_pm25 >= 35) AS ge_35,
                    COUNT(*) FILTER (WHERE target_pm25 >= 100) AS ge_100,
                    COUNT(*) FILTER (WHERE target_pm25 >= 500) AS ge_500,
                    COUNT(*) FILTER (WHERE target_pm25 >= 1000) AS ge_1000
                FROM read_parquet('{p}')
            """).fetchone()

            print(f"Readings >= 35: {thresholds[0]:,}")
            print(f"Readings >= 100: {thresholds[1]:,}")
            print(f"Readings >= 500: {thresholds[2]:,}")
            print(f"Readings >= 1000: {thresholds[3]:,}")

            # Sites with the most extreme readings
            print("\nTOP SITES WITH READINGS >= 100")
            print("-" * 70)

            rows = con.execute(f"""
                SELECT
                    state_code,
                    county_code,
                    site_num,
                    COUNT(*) AS extreme_count,
                    MAX(target_pm25) AS maximum_pm25,
                    MEDIAN(target_pm25) AS median_pm25
                FROM read_parquet('{p}')
                WHERE target_pm25 >= 100
                GROUP BY state_code, county_code, site_num
                ORDER BY extreme_count DESC, maximum_pm25 DESC
                LIMIT 20
            """).fetchall()

            if not rows:
                print("No readings >= 100.")
            else:
                for row in rows:
                    print(
                        f"State={row[0]}, County={row[1]}, "
                        f"Site={row[2]}, Count={row[3]:,}, "
                        f"Maximum={row[4]:.2f}, Median={row[5]:.2f}"
                    )

        print("\nAudit complete. No observations were removed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()
