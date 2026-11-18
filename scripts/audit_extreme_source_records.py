
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

SOURCE = (
    ROOT / "data" / "processed" / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

MANIFEST = (
    ROOT / "data" / "processed" / "spatial_split"
    / "site_split_2024.csv"
)

REPORT_DIR = ROOT / "reports" / "data_quality_audit"


def sql_path(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    try:
        source_path = sql_path(SOURCE)
        manifest_path = sql_path(MANIFEST)

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW source_data AS
            SELECT
                *,
                TRY_CAST("Sample Measurement" AS DOUBLE) AS pm25,
                TRY_CAST(TRIM("State Code") AS BIGINT) AS state_key,
                TRY_CAST(TRIM("County Code") AS BIGINT) AS county_key,
                TRY_CAST(TRIM("Site Num") AS BIGINT) AS site_key
            FROM read_parquet('{source_path}')
        """)

        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW manifest AS
            SELECT
                TRY_CAST(TRIM(state_code) AS BIGINT) AS state_key,
                TRY_CAST(TRIM(county_code) AS BIGINT) AS county_key,
                TRY_CAST(TRIM(site_num) AS BIGINT) AS site_key,
                LOWER(TRIM(split)) AS spatial_split
            FROM read_csv_auto(
                '{manifest_path}',
                header = true,
                all_varchar = true
            )
        """)

        con.execute("""
            CREATE OR REPLACE TEMP VIEW extreme_records AS
            SELECT
                d."State Code" AS state_code,
                d."County Code" AS county_code,
                d."Site Num" AS site_num,
                d."Date Local" AS date_local,
                d."Time Local" AS time_local,
                d."Date GMT" AS date_gmt,
                d."Time GMT" AS time_gmt,
                d.pm25,
                d.Qualifier AS qualifier,
                d."Method Code" AS method_code,
                d."Method Name" AS method_name,
                m.spatial_split
            FROM source_data d
            INNER JOIN manifest m
                ON d.state_key = m.state_key
                AND d.county_key = m.county_key
                AND d.site_key = m.site_key
            WHERE d.pm25 >= 100
        """)

        print("=" * 70)
        print("EPA EXTREME-RECORD SOURCE AUDIT")
        print("=" * 70)

        # Qualifier distribution for extreme readings
        print("\n1. QUALIFIER DISTRIBUTION: PM2.5 >= 100")
        print("-" * 70)

        rows = con.execute("""
            SELECT
                CASE
                    WHEN qualifier IS NULL OR TRIM(qualifier) = ''
                    THEN '(no qualifier recorded)'
                    ELSE TRIM(qualifier)
                END AS qualifier_group,
                COUNT(*) AS records,
                MIN(pm25) AS minimum,
                MAX(pm25) AS maximum
            FROM extreme_records
            GROUP BY qualifier_group
            ORDER BY records DESC
        """).fetchall()

        for row in rows:
            print(
                f"Qualifier={row[0]!r} | Count={row[1]:,} | "
                f"Min={row[2]:.2f} | Max={row[3]:.2f}"
            )

        # Method distribution
        print("\n2. METHOD DISTRIBUTION: PM2.5 >= 100")
        print("-" * 70)

        rows = con.execute("""
            SELECT
                "Method Code",
                "Method Name",
                COUNT(*) AS records,
                MAX(pm25) AS maximum
            FROM source_data d
            WHERE pm25 >= 100
            GROUP BY "Method Code", "Method Name"
            ORDER BY records DESC
        """).fetchall()

        for row in rows:
            print(
                f"Method={row[0]!r} | Name={row[1]!r} | "
                f"Count={row[2]:,} | Max={row[3]:.2f}"
            )

        # Extreme observations for manual review
        print("\n3. RECORDS WITH PM2.5 >= 500")
        print("-" * 70)

        rows = con.execute("""
            SELECT
                state_code,
                county_code,
                site_num,
                date_local,
                time_local,
                pm25,
                qualifier,
                method_code,
                spatial_split
            FROM extreme_records
            WHERE pm25 >= 500
            ORDER BY pm25 DESC
        """).fetchall()

        print(f"Records found: {len(rows)}")

        for row in rows:
            print(
                f"Site=({row[0]}, {row[1]}, {row[2]}) | "
                f"Local={row[3]} {row[4]} | PM2.5={row[5]:.2f} | "
                f"Qualifier={row[6]!r} | Method={row[7]!r} | "
                f"Split={row[8]}"
            )

        print("\nAudit complete. No source observations were removed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()
