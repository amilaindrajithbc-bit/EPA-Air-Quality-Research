from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILTERED_DIR = ROOT / "data" / "processed" / "method_filtered"

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "data_quality_audit"
    / "gmt_year_reconciliation"
)

YEARS = [2024, 2025]


def reconcile_year(year: int) -> dict:

    parquet_file = (
        FILTERED_DIR / f"pm25_{year}_method_filtered.parquet"
    )

    if not parquet_file.exists():
        raise FileNotFoundError(parquet_file)

    parquet_path = str(parquet_file).replace("\\", "/")

    con = duckdb.connect()

    try:
        con.execute(f"""
            CREATE TEMP VIEW classified AS

            WITH parsed AS (
                SELECT
                    TRY_CAST(
                        CONCAT(
                            TRIM(CAST("Date GMT" AS VARCHAR)),
                            ' ',
                            TRIM(CAST("Time GMT" AS VARCHAR))
                        ) AS TIMESTAMP
                    ) AS timestamp_gmt,

                    TRIM(
                        CAST("Parameter Code" AS VARCHAR)
                    ) AS parameter_code

                FROM read_parquet('{parquet_path}')
            )

            SELECT
                CASE
                    WHEN timestamp_gmt IS NULL
                        THEN 'invalid_gmt_timestamp'

                    WHEN EXTRACT(YEAR FROM timestamp_gmt) != {year}
                        THEN 'valid_timestamp_wrong_gmt_year'

                    WHEN parameter_code != '88101'
                         OR parameter_code IS NULL
                        THEN 'target_year_non_88101_parameter'

                    ELSE 'included_in_audit'
                END AS category

            FROM parsed
        """)

        results = con.execute("""
            SELECT
                category,
                COUNT(*) AS records

            FROM classified

            GROUP BY category
            ORDER BY category
        """).df()

        total = con.execute("""
            SELECT COUNT(*) FROM classified
        """).fetchone()[0]

        included = con.execute("""
            SELECT COUNT(*)
            FROM classified
            WHERE category = 'included_in_audit'
        """).fetchone()[0]

        excluded = total - included

        results.insert(0, "year", year)

        print("\n" + "=" * 65)
        print(f"GMT YEAR POPULATION RECONCILIATION: {year}")
        print("=" * 65)

        print(results.to_string(index=False))

        print("\nReconciliation:")
        print(f"Total Parquet records:       {total:,}")
        print(f"Included in quality audit:   {included:,}")
        print(f"Excluded from quality audit: {excluded:,}")
        print(f"Check (total = included + excluded): "
              f"{total == included + excluded}")

        return {
            "year": year,
            "total_parquet_records": total,
            "included_in_audit": included,
            "excluded_from_audit": excluded,
            "reconciliation_pass": total == included + excluded,
            **{
                row["category"]: row["records"]
                for _, row in results.iterrows()
            }
        }

    finally:
        con.close()


if __name__ == "__main__":

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        OUTPUT_DIR / "gmt_year_population_reconciliation.csv"
    )

    if output_file.exists():
        raise FileExistsError(
            f"Output already exists. Not overwriting: {output_file}"
        )

    summaries = []

    for year in YEARS:
        summaries.append(reconcile_year(year))

    combined = pd.DataFrame(summaries)

    combined.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("FINAL RECONCILIATION")
    print("=" * 65)

    print(combined.to_string(index=False))

    print(f"\nReport saved to: {output_file}")