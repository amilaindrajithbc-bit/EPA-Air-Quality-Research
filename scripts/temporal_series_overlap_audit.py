
from pathlib import Path
import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
FILTERED_DIR = PROJECT_DIR / "data" / "processed" / "method_filtered"

con = duckdb.connect()

try:
    for year in ("2024", "2025"):
        path = FILTERED_DIR / f"pm25_{year}_method_filtered.parquet"

        con.execute(f"""
            CREATE OR REPLACE VIEW data_{year} AS
            SELECT *
            FROM read_parquet('{path.as_posix()}')
        """)

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW series_{year} AS
            SELECT DISTINCT
                CAST("State Code" AS VARCHAR) AS state_code,
                CAST("County Code" AS VARCHAR) AS county_code,
                CAST("Site Num" AS VARCHAR) AS site_num,
                CAST("POC" AS VARCHAR) AS poc
            FROM data_{year}
        """)

    result = con.execute("""
        SELECT
            (SELECT COUNT(*) FROM series_2024) AS total_2024,
            (SELECT COUNT(*) FROM series_2025) AS total_2025,

            (
                SELECT COUNT(*)
                FROM series_2024 a
                INNER JOIN series_2025 b
                USING (state_code, county_code, site_num, poc)
            ) AS shared_series,

            (
                SELECT COUNT(*)
                FROM series_2024 a
                ANTI JOIN series_2025 b
                USING (state_code, county_code, site_num, poc)
            ) AS only_2024,

            (
                SELECT COUNT(*)
                FROM series_2025 b
                ANTI JOIN series_2024 a
                USING (state_code, county_code, site_num, poc)
            ) AS only_2025
    """).fetchone()

    labels = [
        "2024 monitoring series",
        "2025 monitoring series",
        "Shared monitoring series",
        "Series only in 2024",
        "Series only in 2025"
    ]

    print("=" * 65)
    print("MONITORING SERIES OVERLAP")
    print("=" * 65)

    for label, value in zip(labels, result):
        print(f"{label:<35}: {value:,}")

finally:
    con.close()
