
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")
SOURCE_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "reports" / "data_quality_audit" / "method_code_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Monitoring series found in the raw CSV but absent from
# the method-filtered Parquet datasets.
EXCLUDED_SERIES = {
    2024: [
        (4, 15, 1000, 1),
        (5, 119, 7, 3),
        (6, 27, 1018, 1),
        (6, 27, 1023, 1),
        (6, 27, 1033, 2),
        (6, 65, 500, 1),
        (6, 73, 1201, 1),
        (25, 9, 5006, 3),
        (49, 19, 7, 6),
    ],
    2025: [
        (4, 15, 1000, 1),
        (5, 119, 7, 3),
        (6, 27, 1018, 1),
        (6, 27, 1023, 1),
        (6, 27, 1033, 2),
        (6, 65, 500, 1),
        (6, 73, 1201, 1),
        (25, 9, 2007, 3),
        (25, 9, 5006, 3),
        (25, 17, 11, 3),
        (49, 19, 7, 6),
    ],
}

con = duckdb.connect()
all_results = []

try:
    for year, series_list in EXCLUDED_SERIES.items():

        source_dir = SOURCE_DIR / f"parquet_{year}"
        files = sorted(source_dir.glob("part-*.parquet"))

        if not files:
            raise FileNotFoundError(
                f"No source Parquet files found for {year}"
            )

        file_list = "[" + ", ".join(
            "'" + p.as_posix() + "'" for p in files
        ) + "]"

        print("\n" + "=" * 75)
        print(f"EXCLUDED MONITORING SERIES AUDIT: {year}")
        print("=" * 75)

        values = ", ".join(
            f"({state}, {county}, {site}, {poc})"
            for state, county, site, poc in series_list
        )

        query = f"""
            WITH excluded_series(
                state_code, county_code, site_num, poc
            ) AS (
                VALUES {values}
            )
            SELECT
                TRY_CAST(d."State Code" AS INTEGER) AS state_code,
                TRY_CAST(d."County Code" AS INTEGER) AS county_code,
                TRY_CAST(d."Site Num" AS INTEGER) AS site_num,
                TRY_CAST(d."POC" AS INTEGER) AS poc,
                TRIM(CAST(d."Parameter Code" AS VARCHAR))
                    AS parameter_code,
                TRIM(CAST(d."Method Code" AS VARCHAR))
                    AS method_code,
                d."Method Name" AS method_name,
                COUNT(*) AS records
            FROM read_parquet({file_list}) d
            INNER JOIN excluded_series e
                ON TRY_CAST(d."State Code" AS INTEGER)
                    = e.state_code
                AND TRY_CAST(d."County Code" AS INTEGER)
                    = e.county_code
                AND TRY_CAST(d."Site Num" AS INTEGER)
                    = e.site_num
                AND TRY_CAST(d."POC" AS INTEGER)
                    = e.poc
            WHERE TRIM(CAST(d."Parameter Code" AS VARCHAR))
                    = '88101'
            GROUP BY ALL
            ORDER BY state_code, county_code, site_num,
                     poc, method_code
        """

        result = con.execute(query).df()

        if result.empty:
            print("WARNING: No matching records found.")
            continue

        result["year"] = year
        all_results.append(result)

        print(result.to_string(index=False))

        print("\nSummary by method code:")
        summary = (
            result.groupby(
                ["method_code", "method_name"],
                dropna=False
            )["records"]
            .sum()
            .reset_index()
            .sort_values("method_code")
        )
        print(summary.to_string(index=False))

        print("\nSeries verification:")
        found = result[
            ["state_code", "county_code", "site_num", "poc"]
        ].drop_duplicates()

        print(f"Expected series: {len(series_list)}")
        print(f"Found series:    {len(found)}")

        if len(found) == len(series_list):
            print("PASS: All expected series were found.")
        else:
            print("WARNING: Series count does not match.")

    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)

        output_file = OUTPUT_DIR / "excluded_series_method_audit.csv"
        final_df.to_csv(output_file, index=False)

        print("\n" + "=" * 75)
        print("AUDIT COMPLETED")
        print("=" * 75)
        print(f"Report saved to:\n{output_file}")

finally:
    con.close()
