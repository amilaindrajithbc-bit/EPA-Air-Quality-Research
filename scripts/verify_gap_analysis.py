
from pathlib import Path

import duckdb
import pandas as pd


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT = Path(r"D:\EPA_Air_Quality_Research")

GAP_DIR = (
    ROOT / "reports" / "data_quality_audit" / "gap_duration"
)

COMPLETENESS_DIR = (
    ROOT / "reports" / "data_quality_audit" / "hourly_completeness"
)

PARQUET_DIRS = {
    2024: ROOT / "data" / "processed" / "parquet_2024",
    2025: ROOT / "data" / "processed" / "parquet_2025",
}


# --------------------------------------------------
# 2. Compare previous audit results
# --------------------------------------------------

def verify_year(year: int) -> None:
    print(f"\n{'=' * 60}")
    print(f"VERIFYING {year}")
    print("=" * 60)

    gap_summary_path = GAP_DIR / f"gap_duration_summary_{year}.csv"
    completeness_path = (
        COMPLETENESS_DIR
        / f"hourly_completeness_summary_{year}.csv"
    )

    gap_summary = pd.read_csv(gap_summary_path).iloc[0]
    completeness = pd.read_csv(completeness_path).iloc[0]

    gap_missing = int(gap_summary["total_missing_hours"])
    completeness_missing = int(
        completeness["total_missing_hours_between_series_bounds"]
    )

    print(f"Gap analysis missing hours: {gap_missing:,}")
    print(f"Completeness audit missing hours: {completeness_missing:,}")

    if gap_missing == completeness_missing:
        print("PASS: Missing-hour totals match.")
    else:
        print(
            "FAIL: Missing-hour totals differ by "
            f"{abs(gap_missing - completeness_missing):,} hours."
        )

    # The longest-gap detail must agree with the summary.
    detail_path = GAP_DIR / f"gap_duration_by_series_{year}.csv"
    details = pd.read_csv(detail_path)

    detail_max = int(details["longest_gap_hours"].max())
    summary_max = int(gap_summary["maximum_gap_hours"])

    print(f"Longest gap in detail file: {detail_max:,} hours")
    print(f"Longest gap in summary file: {summary_max:,} hours")

    if detail_max == summary_max:
        print("PASS: Longest-gap values match.")
    else:
        print("FAIL: Longest-gap values do not match.")

    # Display the series with the longest gap.
    longest = details.loc[
        details["longest_gap_hours"].idxmax()
    ]

    print("\nSeries with the longest gap:")
    print(
        "Series key: "
        f"{longest['state_code']}-"
        f"{longest['county_code']}-"
        f"{longest['site_num']}-"
        f"{longest['parameter_code']}-"
        f"{longest['poc']}"
    )
    print(f"Longest gap: {int(longest['longest_gap_hours']):,} hours")
    print(f"First observation: {longest['first_timestamp_gmt']}")
    print(f"Last observation: {longest['last_timestamp_gmt']}")


# --------------------------------------------------
# 3. Inspect matching POC statistics
# --------------------------------------------------

def inspect_matching_pocs() -> None:
    year = 2025
    details_path = GAP_DIR / f"gap_duration_by_series_{year}.csv"
    details = pd.read_csv(details_path)

    selected = details[
        (details["state_code"].astype(str).str.zfill(2) == "06")
        & (details["county_code"].astype(str).str.zfill(3) == "027")
        & (details["site_num"].astype(str).str.zfill(4) == "1033")
        & (details["parameter_code"].astype(str) == "88101")
        & (details["poc"].astype(str).isin(["2", "22"]))
    ]

    print(f"\n{'=' * 60}")
    print("2025 SITE 06-027-1033: POC COMPARISON")
    print("=" * 60)

    columns = [
        "state_code",
        "county_code",
        "site_num",
        "parameter_code",
        "poc",
        "observed_records",
        "number_of_gaps",
        "total_missing_hours",
        "longest_gap_hours",
        "first_timestamp_gmt",
        "last_timestamp_gmt",
    ]

    if selected.empty:
        print("No matching POC records found.")
    else:
        print(selected[columns].to_string(index=False))


# --------------------------------------------------
# 4. Run verification
# --------------------------------------------------

if __name__ == "__main__":
    for year in [2024, 2025]:
        verify_year(year)

    inspect_matching_pocs()

    print("\nVerification checks completed.")
