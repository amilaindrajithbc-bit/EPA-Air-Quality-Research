
from pathlib import Path
import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
FILTERED_DIR = PROJECT_DIR / "data" / "processed" / "method_filtered"
REPORT_DIR = PROJECT_DIR / "reports" / "temporal_analysis"

CHANGED_FILE = REPORT_DIR / "changed_method_series.csv"
OUTPUT_FILE = REPORT_DIR / "changed_method_timeline.csv"

con = duckdb.connect()

try:
    if not CHANGED_FILE.exists():
        raise FileNotFoundError(CHANGED_FILE)

    changed_path = CHANGED_FILE.as_posix()

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW changed_series AS
        SELECT *
        FROM read_csv_auto('{changed_path}')
    """)

    yearly_queries = []

    for year in ("2024", "2025"):
        path = FILTERED_DIR / f"pm25_{year}_method_filtered.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        yearly_queries.append(f"""
            SELECT
                '{year}' AS year,
                CAST(d."State Code" AS VARCHAR) AS state_code,
                CAST(d."County Code" AS VARCHAR) AS county_code,
                CAST(d."Site Num" AS VARCHAR) AS site_num,
                CAST(d."POC" AS VARCHAR) AS poc,
                CAST(d."Method Code" AS VARCHAR) AS method_code,
                d."Method Name" AS method_name,
                COUNT(*) AS observations,
                MIN(TRY_CAST(d."Date Local" AS DATE)) AS first_date,
                MAX(TRY_CAST(d."Date Local" AS DATE)) AS last_date

            FROM read_parquet('{path.as_posix()}') d

            INNER JOIN changed_series c
                ON CAST(d."State Code" AS VARCHAR) = c.state_code
                AND CAST(d."County Code" AS VARCHAR) = c.county_code
                AND CAST(d."Site Num" AS VARCHAR) = c.site_num
                AND CAST(d."POC" AS VARCHAR) = c.poc

            GROUP BY 1, 2, 3, 4, 5, 6, 7
        """)

    query = " UNION ALL ".join(yearly_queries)

    result = con.execute(query).fetchdf()

    result = result.sort_values(
        ["state_code", "county_code", "site_num",
         "poc", "year", "method_code"]
    )

    result.to_csv(OUTPUT_FILE, index=False)

    print("=" * 75)
    print("CHANGED METHOD TIMELINE ANALYSIS")
    print("=" * 75)

    print(f"Rows in timeline report: {len(result):,}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nMethod usage details:")
    print(result.to_string(index=False))

finally:
    con.close()
