
from pathlib import Path
import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
FILTERED_DIR = PROJECT_DIR / "data" / "processed" / "method_filtered"
REPORT_DIR = PROJECT_DIR / "reports" / "temporal_analysis"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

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
            CREATE OR REPLACE TEMP VIEW methods_{year} AS
            SELECT
                CAST("State Code" AS VARCHAR) AS state_code,
                CAST("County Code" AS VARCHAR) AS county_code,
                CAST("Site Num" AS VARCHAR) AS site_num,
                CAST("POC" AS VARCHAR) AS poc,

                STRING_AGG(
                    DISTINCT CAST("Method Code" AS VARCHAR),
                    ','
                    ORDER BY CAST("Method Code" AS VARCHAR)
                ) AS method_codes

            FROM data_{year}
            GROUP BY 1, 2, 3, 4
        """)

    query = """
        SELECT
            a.state_code,
            a.county_code,
            a.site_num,
            a.poc,
            a.method_codes AS methods_2024,
            b.method_codes AS methods_2025

        FROM methods_2024 a

        INNER JOIN methods_2025 b
        USING (state_code, county_code, site_num, poc)

        WHERE a.method_codes <> b.method_codes

        ORDER BY
            a.state_code,
            a.county_code,
            a.site_num,
            a.poc
    """

    changed = con.execute(query).fetchdf()

    output = REPORT_DIR / "changed_method_series.csv"
    changed.to_csv(output, index=False)

    print("=" * 70)
    print("CHANGED MONITORING SERIES")
    print("=" * 70)

    print(f"Changed series: {len(changed):,}")
    print(f"Report saved: {output}")

    if not changed.empty:
        print("\nChanged series details:")
        print(changed.to_string(index=False))

finally:
    con.close()
