
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

ORIGINAL_DIRS = {
    2024: ROOT / "data" / "processed" / "parquet_2024",
    2025: ROOT / "data" / "processed" / "parquet_2025",
}

FILTERED_FILES = {
    2024: (
        ROOT / "data" / "processed" / "method_filtered"
        / "pm25_2024_method_filtered.parquet"
    ),
    2025: (
        ROOT / "data" / "processed" / "method_filtered"
        / "pm25_2025_method_filtered.parquet"
    ),
}

OUTPUT_DIR = (
    ROOT / "reports" / "data_quality_audit"
    / "method_filter_verification"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_PARAMETER = 88101

EPA_ORIGINAL_CODES = {"236", "238"}

EPA_UPDATED_CODES = {"636", "638", "736", "738"}


# ============================================================
# 2. HELPERS
# ============================================================

def sql_path(path):
    """Escape a filesystem path for a DuckDB SQL string."""
    return str(path).replace("\\", "/").replace("'", "''")


def get_source_pattern(year):
    """Validate the original Parquet directory and return its pattern."""
    directory = ORIGINAL_DIRS[year]

    if not directory.exists():
        raise FileNotFoundError(
            f"Original Parquet directory not found: {directory}"
        )

    files = list(directory.glob("part-*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No part-*.parquet files found in {directory}"
        )

    print(f"Original Parquet parts for {year}: {len(files)}")

    return sql_path(directory / "part-*.parquet")


def count_by_parameter_and_method(con, source):
    """Count observations by parameter and method code."""

    query = f"""
        SELECT
            COALESCE(
                TRIM(CAST("Parameter Code" AS VARCHAR)),
                '(null)'
            ) AS parameter_code,

            COALESCE(
                TRIM(CAST("Method Code" AS VARCHAR)),
                '(null)'
            ) AS method_code,

            COUNT(*) AS record_count

        FROM read_parquet('{source}')

        GROUP BY 1, 2
    """

    return con.execute(query).df()


def count_total_records(con, source):
    """Count total rows and rows for the target parameter."""

    query = f"""
        SELECT
            COUNT(*) AS all_parameter_records,

            SUM(
                CASE
                    WHEN TRY_CAST(
                        "Parameter Code" AS INTEGER
                    ) = {TARGET_PARAMETER}
                    THEN 1
                    ELSE 0
                END
            ) AS target_parameter_records

        FROM read_parquet('{source}')
    """

    return con.execute(query).df().iloc[0].to_dict()


# ============================================================
# 3. VERIFY EACH YEAR
# ============================================================

def audit_year(con, year):
    print("\n" + "=" * 75)
    print(f"METHOD FILTER VERIFICATION: {year}")
    print("=" * 75)

    original_pattern = get_source_pattern(year)
    filtered_file = FILTERED_FILES[year]

    if not filtered_file.exists():
        raise FileNotFoundError(
            f"Filtered Parquet file not found: {filtered_file}"
        )

    filtered_source = sql_path(filtered_file)

    # Count all original and filtered records.
    original_totals = count_total_records(
        con, original_pattern
    )

    filtered_totals = count_total_records(
        con, filtered_source
    )

    print("\nOriginal dataset totals:")
    print(original_totals)

    print("\nFiltered dataset totals:")
    print(filtered_totals)

    # Group original and filtered data by parameter/method.
    original_counts = count_by_parameter_and_method(
        con, original_pattern
    )

    filtered_counts = count_by_parameter_and_method(
        con, filtered_source
    )

    # Rename counts so they can be compared.
    original_counts = original_counts.rename(
        columns={"record_count": "original_count"}
    )

    filtered_counts = filtered_counts.rename(
        columns={"record_count": "filtered_count"}
    )

    comparison = original_counts.merge(
        filtered_counts,
        on=["parameter_code", "method_code"],
        how="outer",
    )

    comparison["original_count"] = (
        comparison["original_count"].fillna(0).astype("int64")
    )

    comparison["filtered_count"] = (
        comparison["filtered_count"].fillna(0).astype("int64")
    )

    comparison["removed_count"] = (
        comparison["original_count"]
        - comparison["filtered_count"]
    )

    # Negative removed counts indicate a mismatch requiring review.
    comparison["count_check"] = comparison[
        "removed_count"
    ].map(
        lambda value: (
            "OK" if value >= 0
            else "CHECK: filtered exceeds original"
        )
    )

    # Isolate parameter 88101.
    target = comparison[
        comparison["parameter_code"].astype(str)
        == str(TARGET_PARAMETER)
    ].copy()

    # Label the methods relevant to the EPA advisory.
    def method_group(code):
        if code in EPA_ORIGINAL_CODES:
            return "Original T640/T640X (236/238)"
        if code in EPA_UPDATED_CODES:
            return "Updated/aligned T640/T640X (636/638/736/738)"
        return "Other method"

    target["method_group"] = target["method_code"].map(
        method_group
    )

    # Save full comparison, including any other parameters.
    comparison["year"] = year

    full_output = (
        OUTPUT_DIR / f"method_counts_all_parameters_{year}.csv"
    )

    comparison.to_csv(full_output, index=False)

    # Save the detailed comparison for PM2.5 parameter 88101.
    target["year"] = year

    target_output = (
        OUTPUT_DIR / f"method_counts_88101_{year}.csv"
    )

    target.to_csv(target_output, index=False)

    # Summarise the six methods of particular interest.
    key_methods = target[
        target["method_code"].isin(
            EPA_ORIGINAL_CODES | EPA_UPDATED_CODES
        )
    ].copy()

    key_output = (
        OUTPUT_DIR / f"method_236_238_636_638_736_738_{year}.csv"
    )

    key_methods.to_csv(key_output, index=False)

    print("\nPM2.5 parameter 88101: counts by method")
    print(
        target.sort_values(
            ["original_count", "method_code"],
            ascending=[False, True],
        ).to_string(index=False)
    )

    print("\nEPA-related method codes:")
    if key_methods.empty:
        print("No matching method codes found.")
    else:
        print(
            key_methods[
                [
                    "method_code",
                    "original_count",
                    "filtered_count",
                    "removed_count",
                    "count_check",
                ]
            ].sort_values("method_code").to_string(index=False)
        )

    # Calculate removal totals for target parameter 88101.
    original_target = int(
        original_totals["target_parameter_records"] or 0
    )

    filtered_target = int(
        filtered_totals["target_parameter_records"] or 0
    )

    removed_target = original_target - filtered_target

    print("\nReconciliation for parameter 88101:")
    print(f"Original rows: {original_target:,}")
    print(f"Filtered rows: {filtered_target:,}")
    print(f"Rows removed:  {removed_target:,}")

    print("\nSaved:")
    print(full_output)
    print(target_output)
    print(key_output)

    return {
        "year": year,
        "original_all_records": int(
            original_totals["all_parameter_records"]
        ),
        "filtered_all_records": int(
            filtered_totals["all_parameter_records"]
        ),
        "original_88101_records": original_target,
        "filtered_88101_records": filtered_target,
        "removed_88101_records": removed_target,
    }


# ============================================================
# 4. MAIN
# ============================================================

def main():
    con = duckdb.connect()

    try:
        annual_results = []

        for year in (2024, 2025):
            result = audit_year(con, year)
            annual_results.append(result)

    finally:
        con.close()

    summary = pd.DataFrame(annual_results)

    summary_output = (
        OUTPUT_DIR / "method_filter_annual_reconciliation.csv"
    )

    summary.to_csv(summary_output, index=False)

    print("\n" + "=" * 75)
    print("ANNUAL METHOD FILTER RECONCILIATION")
    print("=" * 75)

    print(summary.to_string(index=False))
    print(f"\nSaved: {summary_output}")

    print(
        "\nAudit completed. Original and filtered Parquet "
        "files were read only; no source files were modified."
    )


if __name__ == "__main__":
    main()
