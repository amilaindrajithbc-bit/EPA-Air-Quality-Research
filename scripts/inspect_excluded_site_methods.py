from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

RAW_DIR = ROOT / "data" / "processed"
FILTERED_DIR = RAW_DIR / "method_filtered"

con = duckdb.connect()

try:
    for year in (2024, 2025):

        source_dir = RAW_DIR / f"parquet_{year}"
        files = sorted(source_dir.glob("part-*.parquet"))

        file_list = "[" + ", ".join(
            "'" + p.as_posix() + "'" for p in files
        ) + "]"

        print("\n" + "=" * 65)
        print(f"EXCLUDED IDENTIFIER METHOD AUDIT: {year}")
        print("=" * 65)

        query = f"""
            SELECT
                "State Code" AS state_code,
                "County Code" AS county_code,
                "Site Num" AS site_num,
                "POC" AS poc,
                "Parameter Code" AS parameter_code,
                "Method Code" AS method_code,
                "Method Name" AS method_name,
                COUNT(*) AS records
            FROM read_parquet({file_list})
            WHERE
                TRY_CAST("State Code" AS INTEGER) = 4
                AND TRY_CAST("County Code" AS INTEGER) = 15
                AND TRY_CAST("Site Num" AS INTEGER) = 1000
                AND TRIM(CAST("Parameter Code" AS VARCHAR)) = '88101'
            GROUP BY ALL
            ORDER BY poc, method_code
        """

        result = con.execute(query).df()

        print("\nRecords for physical site (4, 15, 1000):")
        print(result.to_string(index=False))

        print("\nExcluded method-code counts:")
        excluded = result[
            result["method_code"].astype(str).str.strip().isin(
                ["236", "238"]
            )
        ]

        print(excluded.to_string(index=False))

finally:
    con.close()