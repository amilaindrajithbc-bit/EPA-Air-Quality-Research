
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

SOURCE_DIRS = {
    2024: ROOT / "data" / "processed" / "parquet_2024",
    2025: ROOT / "data" / "processed" / "parquet_2025",
}

FILTERED_DIR = ROOT / "data" / "processed" / "method_filtered"

EXPECTED_ROWS = {
    2024: 8_025_705,
    2025: 8_288_413,
}


def file_list_sql(paths):
    return "[" + ", ".join(
        "'" + str(p).replace("\\", "/") + "'"
        for p in paths
    ) + "]"


def verify_year(year):
    source_files = sorted(SOURCE_DIRS[year].glob("part-*.parquet"))
    filtered_file = (
        FILTERED_DIR / f"pm25_{year}_method_filtered.parquet"
    )

    if not source_files:
        raise FileNotFoundError(f"No source files for {year}")

    if not filtered_file.exists():
        raise FileNotFoundError(f"Filtered file missing: {filtered_file}")

    con = duckdb.connect()

    try:
        source_sql = file_list_sql(source_files)
        filtered_path = str(filtered_file).replace("\\", "/")

        source_count = con.execute(
            f"SELECT COUNT(*) FROM read_parquet({source_sql})"
        ).fetchone()[0]

        filtered_count = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{filtered_path}')"
        ).fetchone()[0]

        remaining_original = con.execute(f"""
            SELECT COUNT(*)
            FROM read_parquet('{filtered_path}')
            WHERE TRIM(CAST("Parameter Code" AS VARCHAR)) = '88101'
              AND TRIM(CAST("Method Code" AS VARCHAR)) IN ('236', '238')
        """).fetchone()[0]

        # Verify that records using other method codes have not
        # been removed by the filtering rule.
        source_other_methods = con.execute(f"""
            SELECT COUNT(*)
            FROM read_parquet({source_sql})
            WHERE NOT (
                TRIM(CAST("Parameter Code" AS VARCHAR)) = '88101'
                AND TRIM(CAST("Method Code" AS VARCHAR))
                    IN ('236', '238')
            )
        """).fetchone()[0]

        filtered_other_methods = con.execute(f"""
            SELECT COUNT(*)
            FROM read_parquet('{filtered_path}')
            WHERE NOT (
                TRIM(CAST("Parameter Code" AS VARCHAR)) = '88101'
                AND TRIM(CAST("Method Code" AS VARCHAR))
                    IN ('236', '238')
            )
        """).fetchone()[0]

        print(f"\n{'=' * 50}")
        print(f"VERIFY FILTERED DATA: {year}")
        print("=" * 50)
        print(f"Source rows: {source_count:,}")
        print(f"Filtered rows: {filtered_count:,}")
        print(f"Expected filtered rows: {EXPECTED_ROWS[year]:,}")
        print(f"Excluded methods still present: {remaining_original:,}")
        print(f"Source rows outside exclusion rule: {source_other_methods:,}")
        print(f"Filtered rows outside exclusion rule: {filtered_other_methods:,}")

        checks = {
            "expected_row_count": filtered_count == EXPECTED_ROWS[year],
            "excluded_methods_removed": remaining_original == 0,
            "other_rows_preserved": (
                source_other_methods == filtered_other_methods
            ),
            "row_difference_reconciles": (
                source_count - filtered_count
                == source_count - source_other_methods
            ),
        }

        for name, passed in checks.items():
            print(f"{'PASS' if passed else 'FAIL'}: {name}")

        return {
            "year": year,
            "source_rows": source_count,
            "filtered_rows": filtered_count,
            "remaining_original_methods": remaining_original,
            "source_other_method_rows": source_other_methods,
            "filtered_other_method_rows": filtered_other_methods,
            **checks,
        }

    finally:
        con.close()


if __name__ == "__main__":
    results = [verify_year(year) for year in [2024, 2025]]

    report = (
        ROOT / "reports" / "data_quality_audit"
        / "method_code_audit" / "method_filter_verification.csv"
    )
    pd.DataFrame(results).to_csv(report, index=False)

    print(f"\nVerification report saved to:\n{report}")
