
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FILTERED = ROOT / "data" / "processed" / "method_filtered"

con = duckdb.connect()

try:
    for year in ("2024", "2025"):
        raw_path = (RAW / f"hourly_88101_{year}.csv").as_posix()
        filtered_path = (
            FILTERED / f"pm25_{year}_method_filtered.parquet"
        ).as_posix()

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW raw_data AS
            SELECT
                TRY_CAST(TRIM("State Code") AS INTEGER) AS state_code,
                TRY_CAST(TRIM("County Code") AS INTEGER) AS county_code,
                TRY_CAST(TRIM("Site Num") AS INTEGER) AS site_num,
                TRY_CAST(TRIM("POC") AS INTEGER) AS poc
            FROM read_csv_auto(
                '{raw_path}',
                all_varchar = true
            )
        """)

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW filtered_data AS
            SELECT DISTINCT
                TRY_CAST(TRIM("State Code") AS INTEGER) AS state_code,
                TRY_CAST(TRIM("County Code") AS INTEGER) AS county_code,
                TRY_CAST(TRIM("Site Num") AS INTEGER) AS site_num,
                TRY_CAST(TRIM("POC") AS INTEGER) AS poc
            FROM read_parquet('{filtered_path}')
        """)

        print("\\n" + "=" * 65)
        print(f"RAW VS METHOD-FILTERED IDENTIFIERS: {year}")
        print("=" * 65)

        for label, query in [
            (
                "Raw-only physical sites",
                """
                SELECT DISTINCT r.state_code, r.county_code, r.site_num
                FROM raw_data r
                ANTI JOIN filtered_data f
                USING (state_code, county_code, site_num)
                ORDER BY 1, 2, 3
                """
            ),
            (
                "Raw-only monitoring series",
                """
                SELECT DISTINCT r.state_code, r.county_code,
                                r.site_num, r.poc
                FROM raw_data r
                ANTI JOIN filtered_data f
                USING (state_code, county_code, site_num, poc)
                ORDER BY 1, 2, 3, 4
                """
            )
        ]:
            result = con.execute(query).fetchdf()
            print(f"\\n{label}: {len(result)}")
            print(result.to_string(index=False))

finally:
    con.close()
