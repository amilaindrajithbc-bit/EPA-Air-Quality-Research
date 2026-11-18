
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

PARQUET_FILE = (
    ROOT / "data" / "processed" / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

MANIFEST_FILE = (
    ROOT / "data" / "processed" / "spatial_split"
    / "site_split_2024.csv"
)


def sql_path(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def main():
    con = duckdb.connect()

    try:
        parquet_path = sql_path(PARQUET_FILE)
        manifest_path = sql_path(MANIFEST_FILE)

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW observations AS
            SELECT
                TRIM("State Code") AS state_code,
                TRIM("County Code") AS county_code,
                TRIM("Site Num") AS site_num
            FROM read_parquet('{parquet_path}')
        """)

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW manifest AS
            SELECT
                TRIM(state_code) AS state_code,
                TRIM(county_code) AS county_code,
                TRIM(site_num) AS site_num,
                split
            FROM read_csv_auto(
                '{manifest_path}',
                header = true,
                all_varchar = true
            )
        """)

        print("=" * 70)
        print("SITE KEY MISMATCH DIAGNOSTIC")
        print("=" * 70)

        print("\n1. PARQUET IDENTIFIER EXAMPLES")
        print("-" * 70)

        rows = con.execute("""
            SELECT DISTINCT state_code, county_code, site_num
            FROM observations
            ORDER BY state_code, county_code, site_num
            LIMIT 15
        """).fetchall()

        for row in rows:
            print(repr(row))

        print("\n2. MANIFEST IDENTIFIER EXAMPLES")
        print("-" * 70)

        rows = con.execute("""
            SELECT state_code, county_code, site_num, split
            FROM manifest
            ORDER BY state_code, county_code, site_num
            LIMIT 15
        """).fetchall()

        for row in rows:
            print(repr(row))

        print("\n3. EXACT MATCH COUNTS")
        print("-" * 70)

        exact = con.execute("""
            SELECT COUNT(*)
            FROM observations o
            INNER JOIN manifest m
                ON o.state_code = m.state_code
                AND o.county_code = m.county_code
                AND o.site_num = m.site_num
        """).fetchone()[0]

        total = con.execute("""
            SELECT COUNT(*) FROM observations
        """).fetchone()[0]

        print(f"Total observations: {total:,}")
        print(f"Exact matching observations: {exact:,}")
        print(f"Unmatched observations: {total - exact:,}")

        print("\n4. MATCH COUNTS AFTER NUMERIC KEY NORMALISATION")
        print("-" * 70)

        # Canonicalise numeric identifiers so values such as
        # 001, 1 and 1.0 can be compared as the same integer.
        # Invalid or non-numeric identifiers become NULL and
        # cannot accidentally match.

        con.execute("""
            CREATE OR REPLACE TEMP VIEW observations_normalised AS
            SELECT
                CASE
                    WHEN TRY_CAST(state_code AS BIGINT) IS NOT NULL
                    THEN CAST(TRY_CAST(state_code AS BIGINT) AS VARCHAR)
                END AS state_code,
                CASE
                    WHEN TRY_CAST(county_code AS BIGINT) IS NOT NULL
                    THEN CAST(TRY_CAST(county_code AS BIGINT) AS VARCHAR)
                END AS county_code,
                CASE
                    WHEN TRY_CAST(site_num AS BIGINT) IS NOT NULL
                    THEN CAST(TRY_CAST(site_num AS BIGINT) AS VARCHAR)
                END AS site_num
            FROM observations
        """)

        con.execute("""
            CREATE OR REPLACE TEMP VIEW manifest_normalised AS
            SELECT
                CASE
                    WHEN TRY_CAST(state_code AS BIGINT) IS NOT NULL
                    THEN CAST(TRY_CAST(state_code AS BIGINT) AS VARCHAR)
                END AS state_code,
                CASE
                    WHEN TRY_CAST(county_code AS BIGINT) IS NOT NULL
                    THEN CAST(TRY_CAST(county_code AS BIGINT) AS VARCHAR)
                END AS county_code,
                CASE
                    WHEN TRY_CAST(site_num AS BIGINT) IS NOT NULL
                    THEN CAST(TRY_CAST(site_num AS BIGINT) AS VARCHAR)
                END AS site_num,
                split
            FROM manifest
        """)

        normalised = con.execute("""
            SELECT COUNT(*)
            FROM observations_normalised o
            INNER JOIN manifest_normalised m
                ON o.state_code = m.state_code
                AND o.county_code = m.county_code
                AND o.site_num = m.site_num
        """).fetchone()[0]

        print(f"Matching after numeric normalisation: {normalised:,}")
        print(f"Still unmatched: {total - normalised:,}")

        print("\n5. EXAMPLES OF UNMATCHED PARQUET KEYS")
        print("-" * 70)

        rows = con.execute("""
            SELECT DISTINCT
                o.state_code,
                o.county_code,
                o.site_num
            FROM observations o
            LEFT JOIN manifest m
                ON o.state_code = m.state_code
                AND o.county_code = m.county_code
                AND o.site_num = m.site_num
            WHERE m.state_code IS NULL
            LIMIT 20
        """).fetchall()

        for row in rows:
            print(repr(row))

        print("\n6. INVALID IDENTIFIER COUNTS")
        print("-" * 70)

        invalid = con.execute("""
            SELECT
                COUNT(*) FILTER (
                    WHERE TRY_CAST(state_code AS BIGINT) IS NULL
                ) AS invalid_state,
                COUNT(*) FILTER (
                    WHERE TRY_CAST(county_code AS BIGINT) IS NULL
                ) AS invalid_county,
                COUNT(*) FILTER (
                    WHERE TRY_CAST(site_num AS BIGINT) IS NULL
                ) AS invalid_site
            FROM observations
        """).fetchone()

        print(f"Invalid state identifiers: {invalid[0]:,}")
        print(f"Invalid county identifiers: {invalid[1]:,}")
        print(f"Invalid site identifiers: {invalid[2]:,}")

        print("\nDiagnostic completed. No input data was modified.")

    finally:
        con.close()


if __name__ == "__main__":
    main()
