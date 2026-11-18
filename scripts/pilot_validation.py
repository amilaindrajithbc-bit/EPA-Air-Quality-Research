from pathlib import Path
import duckdb

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------
PROJECT_DIR = Path(r"D:\EPA_Air_Quality_Research")

PARQUET_2024 = (
    PROJECT_DIR / "data" / "processed" / "parquet_2024" / "*.parquet"
)
PARQUET_2025 = (
    PROJECT_DIR / "data" / "processed" / "parquet_2025" / "*.parquet"
)

REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

def check_files():
    for path in (PARQUET_2024, PARQUET_2025):
        if not list(path.parent.glob("*.parquet")):
            raise FileNotFoundError(
                f"No Parquet files found in: {path.parent}"
            )

def quote_identifier(name):
    """Safely quote a database column name."""
    return '"' + name.replace('"', '""') + '"'

def main():
    check_files()

    print("=" * 70)
    print("PM2.5 PILOT VALIDATION")
    print("=" * 70)

    # --------------------------------------------------
    # 2. Inspect schema before making assumptions
    # --------------------------------------------------
    for year, path in [
        (2024, PARQUET_2024),
        (2025, PARQUET_2025),
    ]:
        print(f"\n--- {year}: SCHEMA ---")

        schema = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{path}')"
        ).fetchdf()

        print(schema.to_string(index=False))

    # --------------------------------------------------
    # 3. Detect expected columns
    # --------------------------------------------------
    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{PARQUET_2024}')"
    ).fetchdf()

    columns = set(schema["column_name"].tolist())

    required = {
        "State Code",
        "County Code",
        "Site Num",
        "Parameter Code",
        "POC",
        "Date Local",
        "Time Local",
        "Sample Measurement",
        "Qualifier",
        "Method Code",
    }

    missing = required - columns

    if missing:
        raise ValueError(
            "Expected columns are missing. "
            f"Review the printed schema: {sorted(missing)}"
        )

    print("\nRequired columns found.")

    # --------------------------------------------------
    # 4. Check timestamp parsing and measurements
    # --------------------------------------------------
    for year, path in [
        (2024, PARQUET_2024),
        (2025, PARQUET_2025),
    ]:
        print(f"\n--- {year}: DATA VALIDATION ---")

        result = con.execute(f"""
            WITH raw AS (
                SELECT
                    *,
                    COALESCE(
                        TRY_CAST("Date Local" AS DATE),
                        CAST(
                            TRY_STRPTIME(
                                "Date Local", '%m/%d/%Y'
                            ) AS DATE
                        ),
                        CAST(
                            TRY_STRPTIME(
                                "Date Local", '%Y/%m/%d'
                            ) AS DATE
                        )
                    ) AS parsed_date,

                    COALESCE(
                        TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ),
                        TRY_CAST(
                            REPLACE(
                                "Sample Measurement", ',', ''
                            ) AS DOUBLE
                        )
                    ) AS measurement
                FROM read_parquet('{path}')
            )
            SELECT
                COUNT(*) AS total_rows,
                COUNT(parsed_date) AS parsed_dates,
                COUNT(measurement) AS parsed_measurements,
                COUNT(*) FILTER (
                    WHERE parsed_date IS NULL
                ) AS invalid_dates,
                COUNT(*) FILTER (
                    WHERE measurement IS NULL
                ) AS invalid_measurements,
                COUNT(*) FILTER (
                    WHERE measurement < 0
                ) AS negative_measurements,
                MIN(parsed_date) AS first_date,
                MAX(parsed_date) AS last_date
            FROM raw
        """).fetchdf()

        print(result.to_string(index=False))

    # --------------------------------------------------
    # 5. Investigate duplicate site/time/series keys
    # --------------------------------------------------
    # This is a diagnostic, not an instruction to delete
    # repeated records. Method and qualifier differences
    # must be examined before selecting a target series.

    print("\n--- 2024: REPEATED SERIES/TIME KEYS ---")

    duplicate_summary = con.execute(f"""
        WITH parsed AS (
            SELECT
                "State Code",
                "County Code",
                "Site Num",
                "Parameter Code",
                "POC",
                "Date Local",
                "Time Local",
                "Sample Measurement",
                "Method Code",
                "Qualifier"
            FROM read_parquet('{PARQUET_2024}')
            WHERE "Parameter Code" = '88101'
        ),
        grouped AS (
            SELECT
                "State Code",
                "County Code",
                "Site Num",
                "Parameter Code",
                "POC",
                "Date Local",
                "Time Local",
                COUNT(*) AS row_count,
                COUNT(DISTINCT "Sample Measurement")
                    AS distinct_measurements,
                COUNT(DISTINCT "Method Code")
                    AS distinct_methods,
                COUNT(DISTINCT "Qualifier")
                    AS distinct_qualifiers
            FROM parsed
            GROUP BY ALL
            HAVING COUNT(*) > 1
        )
        SELECT
            COUNT(*) AS repeated_keys,
            SUM(row_count - 1) AS additional_rows,
            COUNT(*) FILTER (
                WHERE distinct_measurements > 1
            ) AS keys_with_different_measurements,
            COUNT(*) FILTER (
                WHERE distinct_methods > 1
            ) AS keys_with_different_methods,
            COUNT(*) FILTER (
                WHERE distinct_qualifiers > 1
            ) AS keys_with_different_qualifiers
        FROM grouped
    """).fetchdf()

    print(duplicate_summary.to_string(index=False))

    # --------------------------------------------------
    # 6. Save a small machine-readable report
    # --------------------------------------------------
    report_path = REPORT_DIR / "pilot_validation_started.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(
            "Pilot validation ran successfully through the "
            "initial data checks.\n"
        )
        file.write(
            "Review console output before defining the "
            "final target series and modelling splits.\n"
        )

    print(f"\nInitial report saved to: {report_path}")
    print("\nPilot audit completed. Review all results above.")

if __name__ == "__main__":
    main()