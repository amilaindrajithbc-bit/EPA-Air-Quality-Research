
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

    result = con.execute("""
        SELECT
            COUNT(*) AS total_compared,

            COUNT(*) FILTER (
                WHERE a.method_codes = b.method_codes
            ) AS same_methods,

            COUNT(*) FILTER (
                WHERE a.method_codes <> b.method_codes
            ) AS changed_methods,

            COUNT(*) FILTER (
                WHERE a.method_codes IS NULL
            ) AS only_2025,

            COUNT(*) FILTER (
                WHERE b.method_codes IS NULL
            ) AS only_2024

        FROM methods_2024 a
        FULL OUTER JOIN methods_2025 b
        USING (state_code, county_code, site_num, poc)
    """).fetchone()

    labels = [
        "Total series compared",
        "Same method-code sets",
        "Different method-code sets",
        "Only present in 2025",
        "Only present in 2024"
    ]

    print("=" * 65)
    print("TEMPORAL MEASUREMENT METHOD CONSISTENCY")
    print("=" * 65)

    for label, value in zip(labels, result):
        print(f"{label:<35}: {value:,}")

finally:
    con.close()
