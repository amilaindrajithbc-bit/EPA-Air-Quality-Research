
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUTS = {
    2024: ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    2025: ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
}

OUTPUT_DIR = ROOT / "reports/data_quality_audit/negative_measurement_investigation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

for year, path in INPUTS.items():
    print(f"\n{'=' * 70}")
    print(f"NEGATIVE MEASUREMENT INVESTIGATION: {year}")
    print(f"{'=' * 70}")

    if not path.exists():
        raise FileNotFoundError(f"Missing input: {path}")

    source = str(path).replace("\\", "/").replace("'", "''")

    # Restrict the investigation to PM2.5 and the GMT calendar year.
    base_query = f"""
        SELECT
            TRY_CAST("Sample Measurement" AS DOUBLE) AS measurement,
            NULLIF(TRIM(CAST("Method Code" AS VARCHAR)), '') AS method_code,
            NULLIF(TRIM(CAST("Qualifier" AS VARCHAR)), '') AS qualifier,
            CAST("State Code" AS VARCHAR) AS state_code,
            CAST("County Code" AS VARCHAR) AS county_code,
            CAST("Site Num" AS VARCHAR) AS site_num,
            CAST("POC" AS VARCHAR) AS poc,
            TRY_CAST("Date GMT" AS TIMESTAMP) AS date_gmt
        FROM read_parquet('{source}')
        WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
          AND TRY_CAST("Date GMT" AS TIMESTAMP) >=
              TIMESTAMP '{year}-01-01 00:00:00'
          AND TRY_CAST("Date GMT" AS TIMESTAMP) <
              TIMESTAMP '{year + 1}-01-01 00:00:00'
    """

    # 1. Summary by measurement method.
    method_summary = con.execute(f"""
        WITH data AS ({base_query})
        SELECT
            method_code,
            COUNT(*) AS total_records,
            COUNT(*) FILTER (WHERE measurement < 0) AS negative_records,
            ROUND(
                100.0 * COUNT(*) FILTER (WHERE measurement < 0)
                / NULLIF(COUNT(*), 0), 4
            ) AS negative_percentage,
            MIN(measurement) FILTER (WHERE measurement < 0)
                AS minimum_negative,
            COUNT(*) FILTER (WHERE measurement <= -1) AS at_or_below_minus_1,
            COUNT(*) FILTER (WHERE measurement <= -5) AS at_or_below_minus_5,
            COUNT(*) FILTER (WHERE measurement <= -9) AS at_or_below_minus_9
        FROM data
        GROUP BY method_code
        ORDER BY negative_records DESC
    """).fetchdf()

    method_summary.to_csv(
        OUTPUT_DIR / f"negative_by_method_{year}.csv", index=False
    )
    print("\nNegative values by method:")
    print(method_summary.to_string(index=False))

    # 2. Summary by method and qualifier.
    method_qualifier = con.execute(f"""
        WITH data AS ({base_query})
        SELECT
            method_code,
            COALESCE(qualifier, '(blank)') AS qualifier,
            COUNT(*) AS total_records,
            COUNT(*) FILTER (WHERE measurement < 0) AS negative_records,
            ROUND(
                100.0 * COUNT(*) FILTER (WHERE measurement < 0)
                / NULLIF(COUNT(*), 0), 4
            ) AS negative_percentage,
            MIN(measurement) FILTER (WHERE measurement < 0)
                AS minimum_negative,
            COUNT(*) FILTER (WHERE measurement <= -5) AS at_or_below_minus_5
        FROM data
        GROUP BY method_code, qualifier
        HAVING COUNT(*) FILTER (WHERE measurement < 0) > 0
        ORDER BY negative_records DESC
    """).fetchdf()

    method_qualifier.to_csv(
        OUTPUT_DIR / f"negative_by_method_and_qualifier_{year}.csv",
        index=False,
    )
    print("\nTop 20 method/qualifier groups with negative measurements:")
    print(method_qualifier.head(20).to_string(index=False))

    # 3. Negative values by physical site.
    site_summary = con.execute(f"""
        WITH data AS ({base_query})
        SELECT
            state_code,
            county_code,
            site_num,
            method_code,
            COUNT(*) AS total_records,
            COUNT(*) FILTER (WHERE measurement < 0) AS negative_records,
            MIN(measurement) FILTER (WHERE measurement < 0)
                AS minimum_negative,
            COUNT(*) FILTER (WHERE measurement <= -5) AS at_or_below_minus_5,
            COUNT(*) FILTER (WHERE measurement <= -9) AS at_or_below_minus_9
        FROM data
        GROUP BY state_code, county_code, site_num, method_code
        HAVING COUNT(*) FILTER (WHERE measurement < 0) > 0
        ORDER BY negative_records DESC
    """).fetchdf()

    site_summary.to_csv(
        OUTPUT_DIR / f"negative_by_site_and_method_{year}.csv",
        index=False,
    )
    print("\nTop 20 site/method groups with negative measurements:")
    print(site_summary.head(20).to_string(index=False))

    # 4. Inspect the most negative individual records.
    worst_records = con.execute(f"""
        WITH data AS ({base_query})
        SELECT
            measurement,
            method_code,
            qualifier,
            state_code,
            county_code,
            site_num,
            poc,
            date_gmt
        FROM data
        WHERE measurement < 0
        ORDER BY measurement ASC, date_gmt ASC
        LIMIT 200
    """).fetchdf()

    worst_records.to_csv(
        OUTPUT_DIR / f"most_negative_records_{year}.csv",
        index=False,
    )
    print("\nMost negative values:")
    print(worst_records.head(10).to_string(index=False))

    # 5. Overall negative-value distribution.
    distribution = con.execute(f"""
        WITH data AS ({base_query})
        SELECT
            COUNT(*) FILTER (WHERE measurement < 0) AS negative_total,
            COUNT(*) FILTER (
                WHERE measurement < 0 AND measurement > -1
            ) AS between_minus_1_and_0,
            COUNT(*) FILTER (
                WHERE measurement <= -1 AND measurement > -5
            ) AS between_minus_5_and_minus_1,
            COUNT(*) FILTER (
                WHERE measurement <= -5 AND measurement > -9
            ) AS between_minus_9_and_minus_5,
            COUNT(*) FILTER (
                WHERE measurement <= -9 AND measurement > -10
            ) AS between_minus_10_and_minus_9,
            COUNT(*) FILTER (WHERE measurement = -10)
                AS exactly_minus_10,
            MIN(measurement) AS minimum_all_measurements,
            MAX(measurement) AS maximum_all_measurements
        FROM data
    """).fetchdf()

    distribution.insert(0, "year", year)
    distribution.to_csv(
        OUTPUT_DIR / f"negative_value_distribution_{year}.csv",
        index=False,
    )
    print("\nOverall negative-value distribution:")
    print(distribution.to_string(index=False))

    print(f"\nReports saved under: {OUTPUT_DIR}")

con.close()
print("\nNegative-measurement investigation completed.")
