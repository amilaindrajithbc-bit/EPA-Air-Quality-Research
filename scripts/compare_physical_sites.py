
from pathlib import Path
import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
FILTERED_DIR = PROJECT_DIR / "data" / "processed" / "method_filtered"

con = duckdb.connect()

try:
    for year in ("2024", "2025"):
        path = FILTERED_DIR / f"pm25_{year}_method_filtered.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        con.execute(f"""
            CREATE OR REPLACE VIEW data_{year} AS
            SELECT *
            FROM read_parquet('{path.as_posix()}')
        """)

    # Identify physical sites using all three identifiers.
    for year in ("2024", "2025"):
        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW sites_{year} AS
            SELECT DISTINCT
                CAST("State Code" AS VARCHAR) AS state_code,
                CAST("County Code" AS VARCHAR) AS county_code,
                CAST("Site Num" AS VARCHAR) AS site_num
            FROM data_{year}
        """)

    result = con.execute("""
        SELECT
            (SELECT COUNT(*) FROM sites_2024) AS sites_2024,
            (SELECT COUNT(*) FROM sites_2025) AS sites_2025,

            (
                SELECT COUNT(*)
                FROM sites_2024 a
                INNER JOIN sites_2025 b
                USING (state_code, county_code, site_num)
            ) AS shared_sites,

            (
                SELECT COUNT(*)
                FROM sites_2024 a
                ANTI JOIN sites_2025 b
                USING (state_code, county_code, site_num)
            ) AS only_2024,

            (
                SELECT COUNT(*)
                FROM sites_2025 b
                ANTI JOIN sites_2024 a
                USING (state_code, county_code, site_num)
            ) AS only_2025
    """).fetchone()

    sites_2024, sites_2025, shared, only_2024, only_2025 = result

    print("=" * 65)
    print("PHYSICAL MONITORING SITE OVERLAP")
    print("=" * 65)

    print(f"2024 physical sites:       {sites_2024:,}")
    print(f"2025 physical sites:       {sites_2025:,}")
    print(f"Sites shared by both:      {shared:,}")
    print(f"Sites only in 2024:        {only_2024:,}")
    print(f"Sites only in 2025:        {only_2025:,}")

    print("\nOVERLAP PERCENTAGES")
    print("-" * 65)
    print(f"2024 sites retained in 2025: {shared / sites_2024 * 100:.2f}%")
    print(f"2025 sites already in 2024:  {shared / sites_2025 * 100:.2f}%")

finally:
    con.close()
