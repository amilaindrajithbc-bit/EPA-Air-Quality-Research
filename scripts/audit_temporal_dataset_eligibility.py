
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

DATA_DIR = ROOT / "data" / "processed" / "method_filtered"

OUTPUT_DIR = (
    ROOT / "reports" / "data_quality_audit"
    / "temporal_eligibility"
)

YEARS = [2024, 2025]

OUTPUT_FILE = OUTPUT_DIR / "temporal_eligibility_audit.csv"


def audit_year(con, year):

    source = DATA_DIR / f"pm25_{year}_method_filtered.parquet"
    path = str(source.resolve()).replace("\\", "/")

    if not source.exists():
        raise FileNotFoundError(source)

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW raw AS
        SELECT
            TRY_CAST("Sample Measurement" AS DOUBLE) AS target,
            TRY_CAST("Date Local" AS DATE) AS local_date,
            TRY_CAST("Time Local" AS TIME) AS local_time,
            TRY_CAST(Latitude AS DOUBLE) AS latitude,
            TRY_CAST(Longitude AS DOUBLE) AS longitude,
            TRY_CAST(TRIM("State Code") AS BIGINT) AS state_key,
            TRY_CAST(TRIM("County Code") AS BIGINT) AS county_key,
            TRY_CAST(TRIM("Site Num") AS BIGINT) AS site_key
        FROM read_parquet('{path}')
    """)

    # Count each individual condition.
    # These counts may overlap; they are not additive exclusions.

    checks = con.execute(f"""
        SELECT
            COUNT(*) AS source_records,

            COUNT(*) FILTER (
                WHERE target IS NULL
            ) AS unparseable_measurements,

            COUNT(*) FILTER (
                WHERE target < 0
            ) AS negative_measurements,

            COUNT(*) FILTER (
                WHERE local_date IS NULL
            ) AS invalid_local_dates,

            COUNT(*) FILTER (
                WHERE local_time IS NULL
            ) AS invalid_local_times,

            COUNT(*) FILTER (
                WHERE latitude IS NULL
                   OR latitude NOT BETWEEN -90 AND 90
            ) AS invalid_latitudes,

            COUNT(*) FILTER (
                WHERE longitude IS NULL
                   OR longitude NOT BETWEEN -180 AND 180
            ) AS invalid_longitudes,

            COUNT(*) FILTER (
                WHERE state_key IS NULL
            ) AS invalid_state_keys,

            COUNT(*) FILTER (
                WHERE county_key IS NULL
            ) AS invalid_county_keys,

            COUNT(*) FILTER (
                WHERE site_key IS NULL
            ) AS invalid_site_keys,

            COUNT(*) FILTER (
                WHERE local_date IS NOT NULL
                  AND EXTRACT(YEAR FROM local_date) != {year}
            ) AS wrong_local_calendar_year,

            COUNT(*) FILTER (
                WHERE target >= 0
                  AND local_date IS NOT NULL
                  AND local_time IS NOT NULL
                  AND latitude BETWEEN -90 AND 90
                  AND longitude BETWEEN -180 AND 180
                  AND state_key IS NOT NULL
                  AND county_key IS NOT NULL
                  AND site_key IS NOT NULL
            ) AS eligible_records

        FROM raw
    """).df()

    # Exact builder eligibility condition.
    # Invalid targets and all incomplete features are excluded.

    print(f"\n{'=' * 60}")
    print(f"TEMPORAL ELIGIBILITY AUDIT: {year}")
    print("=" * 60)
    print(checks.to_string(index=False))

    # Count records excluded by the combined condition.
    excluded = con.execute("""
        SELECT COUNT(*)
        FROM raw
        WHERE NOT (
            target >= 0
            AND local_date IS NOT NULL
            AND local_time IS NOT NULL
            AND latitude BETWEEN -90 AND 90
            AND longitude BETWEEN -180 AND 180
            AND state_key IS NOT NULL
            AND county_key IS NOT NULL
            AND site_key IS NOT NULL
        )
    """).fetchone()[0]

    total = int(checks.iloc[0]["source_records"])
    eligible = int(checks.iloc[0]["eligible_records"])

    print(f"\nCombined exclusions: {excluded:,}")
    print(f"Eligible records:    {eligible:,}")
    print(f"Reconciliation:      {total == eligible + excluded}")

    result = checks.iloc[0].to_dict()
    result["year"] = year
    result["combined_exclusions"] = excluded
    result["reconciliation_pass"] = (
        total == eligible + excluded
    )

    return result


def main():

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {OUTPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    try:
        results = []

        for year in YEARS:
            results.append(audit_year(con, year))

        report = pd.DataFrame(results)

        report.to_csv(OUTPUT_FILE, index=False)

        print("\n" + "=" * 60)
        print("FINAL TEMPORAL ELIGIBILITY AUDIT")
        print("=" * 60)
        print(report.to_string(index=False))

        print(f"\nReport saved: {OUTPUT_FILE}")

    finally:
        con.close()


if __name__ == "__main__":
    main()
