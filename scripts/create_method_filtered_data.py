
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(r"D:\EPA_Air_Quality_Research")

SOURCE_DIRS = {
    2024: ROOT / "data" / "processed" / "parquet_2024",
    2025: ROOT / "data" / "processed" / "parquet_2025",
}

OUTPUT_DIR = ROOT / "data" / "processed" / "method_filtered"
REPORT_DIR = (
    ROOT / "reports" / "data_quality_audit" / "method_code_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def filter_year(year):
    files = sorted(SOURCE_DIRS[year].glob("part-*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No source Parquet files found for {year}"
        )

    file_list = "[" + ", ".join(
        "'" + str(p).replace("\\", "/") + "'"
        for p in files
    ) + "]"

    output_file = OUTPUT_DIR / f"pm25_{year}_method_filtered.parquet"

    if output_file.exists():
        raise FileExistsError(
            f"Output already exists: {output_file}\n"
            "Move or rename it before rerunning this script."
        )

    con = duckdb.connect()

    try:
        con.execute(f"""
            CREATE TEMP VIEW source_data AS
            SELECT *
            FROM read_parquet({file_list})
        """)

        before_count = con.execute(
            "SELECT COUNT(*) FROM source_data"
        ).fetchone()[0]

        # Report the original method counts before filtering.
        original_counts = con.execute("""
            SELECT
                TRIM(CAST("Method Code" AS VARCHAR)) AS method_code,
                COUNT(*) AS records
            FROM source_data
            WHERE TRIM(CAST("Method Code" AS VARCHAR))
                  IN ('236', '238')
            GROUP BY 1
            ORDER BY 1
        """).df()

        excluded_count = int(
            original_counts["records"].sum()
        ) if not original_counts.empty else 0

        # EPA-recommended exclusion: original T640/T640X methods.
        # Source files are not modified.
        con.execute(f"""
            COPY (
                SELECT *
                FROM source_data
                WHERE NOT (
                    TRIM(CAST("Parameter Code" AS VARCHAR)) = '88101'
                    AND TRIM(CAST("Method Code" AS VARCHAR))
                        IN ('236', '238')
                )
            )
            TO '{str(output_file).replace(chr(92), "/")}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

        after_count = con.execute(f"""
            SELECT COUNT(*)
            FROM read_parquet(
                '{str(output_file).replace(chr(92), "/")}'
            )
        """).fetchone()[0]

        print(f"\n{'=' * 55}")
        print(f"METHOD FILTER: {year}")
        print("=" * 55)
        print(f"Source records: {before_count:,}")
        print(f"Excluded records: {excluded_count:,}")
        print(f"Output records: {after_count:,}")

        if before_count - excluded_count != after_count:
            raise RuntimeError(
                "Row-count verification failed. "
                "Inspect the output before proceeding."
            )

        print("PASS: Row counts reconcile.")

        if not original_counts.empty:
            print("\nExcluded original method records:")
            print(original_counts.to_string(index=False))

        print(f"\nDerived Parquet saved to:\n{output_file}")

        return {
            "year": year,
            "source_records": before_count,
            "excluded_records": excluded_count,
            "output_records": after_count,
            "row_count_check": "PASS",
            "output_file": str(output_file),
        }

    finally:
        con.close()


if __name__ == "__main__":
    summaries = []

    for year in [2024, 2025]:
        summaries.append(filter_year(year))

    summary_df = pd.DataFrame(summaries)
    summary_path = REPORT_DIR / "method_filter_row_counts.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSummary saved to:\n{summary_path}")
    print("\nMethod-filtering step completed.")
