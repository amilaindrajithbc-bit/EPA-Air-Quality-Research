
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

EPA_FILES = {
    2024: (
        ROOT / "data" / "processed" / "method_filtered"
        / "pm25_2024_method_filtered.parquet"
    ),
    2025: (
        ROOT / "data" / "processed" / "method_filtered"
        / "pm25_2025_method_filtered.parquet"
    )
}

NASA_FILES = {
    2024: (
        ROOT / "data" / "raw" / "nasa_power"
        / "full_year_10_sites" / "2024"
        / "nasa_power_10_sites_2024.csv"
    ),
    2025: (
        ROOT / "data" / "raw" / "nasa_power"
        / "full_year_10_sites" / "2025"
        / "nasa_power_10_sites_2025.csv"
    )
}

OUTPUT_DIR = (
    ROOT / "reports" / "environmental_data_audit"
    / "epa_nasa_exact_timestamp_matching"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SITE_IDS = [
    "02-170-0010",
    "06-029-0018",
    "13-069-0002",
    "15-001-2021",
    "18-035-0006",
    "27-013-5510",
    "34-041-0007",
    "48-349-1051",
    "53-077-0005",
    "56-037-0007"
]

NASA_VARIABLES = [
    "T2M",
    "RH2M",
    "WS10M",
    "WD10M",
    "PRECTOTCORR"
]

SERIES_KEYS = [
    "epa_site_id",
    "poc",
    "method_code"
]

con = duckdb.connect()


# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

print("=" * 80)
print("EPA - NASA POWER EXACT UTC TIMESTAMP MATCHING AUDIT")
print("=" * 80)

for year in [2024, 2025]:

    if not EPA_FILES[year].exists():
        raise FileNotFoundError(
            f"EPA file not found: {EPA_FILES[year]}"
        )

    if not NASA_FILES[year].exists():
        raise FileNotFoundError(
            f"NASA file not found: {NASA_FILES[year]}"
        )


# ============================================================
# 3. LOAD EPA DATA
# ============================================================

def load_epa(year):

    print(f"\nLoading EPA {year}...")

    query = """
    SELECT

        lpad(trim("State Code"), 2, '0')
        || '-'
        || lpad(trim("County Code"), 3, '0')
        || '-'
        || lpad(trim("Site Num"), 4, '0')
            AS epa_site_id,

        trim("State Code") AS state_code,
        trim("County Code") AS county_code,
        trim("Site Num") AS site_num,

        trim("Parameter Code") AS parameter_code,

        trim("POC") AS poc,

        trim("Method Code") AS method_code,

        trim("Method Type") AS method_type,

        "Date GMT" AS date_gmt,

        "Time GMT" AS time_gmt,

        "Date Local" AS date_local,

        "Time Local" AS time_local,

        "Sample Measurement" AS sample_measurement,

        "Units of Measure" AS units_of_measure,

        "Qualifier" AS qualifier,

        "Latitude" AS latitude,

        "Longitude" AS longitude

    FROM read_parquet(?)

    WHERE
        lpad(trim("State Code"), 2, '0')
        || '-'
        || lpad(trim("County Code"), 3, '0')
        || '-'
        || lpad(trim("Site Num"), 4, '0')
        IN (SELECT unnest(?))
    """

    df = con.execute(
        query,
        [
            str(EPA_FILES[year]),
            SITE_IDS
        ]
    ).df()

    # Construct timestamp from EPA GMT fields.
    timestamp_text = (
        df["date_gmt"].astype("string").str.strip()
        + " "
        + df["time_gmt"].astype("string").str.strip()
    )

    df["timestamp_utc"] = pd.to_datetime(
        timestamp_text,
        format="%Y-%m-%d %H:%M",
        errors="coerce",
        utc=True
    )

    df["sample_measurement"] = pd.to_numeric(
        df["sample_measurement"],
        errors="coerce"
    )

    df["year"] = year

    print("EPA records:", len(df))

    print(
        "Invalid GMT timestamps:",
        int(df["timestamp_utc"].isna().sum())
    )

    print(
        "Physical sites:",
        df["epa_site_id"].nunique()
    )

    return df


# ============================================================
# 4. LOAD NASA POWER DATA
# ============================================================

def load_nasa(year):

    print(f"\nLoading NASA POWER {year}...")

    df = pd.read_csv(
        NASA_FILES[year]
    )

    required_columns = [
        "epa_site_id",
        "timestamp_utc"
    ] + NASA_VARIABLES

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"NASA {year} missing columns: {missing_columns}"
        )

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True,
        errors="coerce"
    )

    if df["timestamp_utc"].isna().any():

        raise ValueError(
            f"NASA {year} contains invalid timestamps."
        )

    duplicate_count = int(
        df.duplicated(
            subset=[
                "epa_site_id",
                "timestamp_utc"
            ]
        ).sum()
    )

    print("NASA records:", len(df))

    print(
        "NASA physical sites:",
        df["epa_site_id"].nunique()
    )

    print(
        "NASA duplicate site/timestamp records:",
        duplicate_count
    )

    if duplicate_count > 0:

        raise ValueError(
            f"NASA {year} contains duplicate site/timestamp records."
        )

    return df


# ============================================================
# 5. MATCH EPA AND NASA DATA
# ============================================================

def match_epa_nasa(epa, nasa, year):

    print("\nMatching exact UTC timestamps...")

    epa_valid = epa[
        epa["timestamp_utc"].notna()
    ].copy()

    epa_valid["timestamp_year"] = (
        epa_valid["timestamp_utc"].dt.year
    )

    epa_valid["within_requested_year"] = (
        epa_valid["timestamp_year"] == year
    )

    # Keep the NASA data as a unique lookup table.
    nasa_keys = nasa[
        ["epa_site_id", "timestamp_utc"]
        + NASA_VARIABLES
    ].copy()

    nasa_keys["nasa_match"] = True

    matched = epa_valid.merge(
        nasa_keys,
        on=[
            "epa_site_id",
            "timestamp_utc"
        ],
        how="left",
        validate="many_to_one"
    )

    # Important: explicitly convert to Boolean.
    matched["nasa_match"] = (
        matched["nasa_match"]
        .fillna(False)
        .astype(bool)
    )

    matched["within_requested_year"] = (
        matched["within_requested_year"]
        .astype(bool)
    )

    print("EPA valid timestamp records:", len(matched))

    print(
        "Matched records:",
        int(matched["nasa_match"].sum())
    )

    print(
        "Unmatched records:",
        int((~matched["nasa_match"]).sum())
    )

    return matched


# ============================================================
# 6. YEAR-BOUNDARY INVESTIGATION
# ============================================================

def audit_year_boundaries(matched, year):

    print("\nYEAR-BOUNDARY INVESTIGATION")
    print("-" * 65)

    boundary_records = matched[
        ~matched["within_requested_year"]
    ].copy()

    boundary_records = boundary_records.sort_values(
        [
            "epa_site_id",
            "timestamp_utc"
        ]
    )

    print(
        "Records outside requested calendar year:",
        len(boundary_records)
    )

    if not boundary_records.empty:

        print(
            boundary_records[
                [
                    "epa_site_id",
                    "poc",
                    "method_code",
                    "date_local",
                    "time_local",
                    "date_gmt",
                    "time_gmt",
                    "timestamp_utc",
                    "sample_measurement",
                    "nasa_match"
                ]
            ].to_string(index=False)
        )

    output_file = (
        OUTPUT_DIR
        / f"epa_year_boundary_records_{year}.csv"
    )

    boundary_records.to_csv(
        output_file,
        index=False
    )

    print("Boundary report:", output_file)

    return boundary_records


# ============================================================
# 7. SITE-LEVEL MATCHING SUMMARY
# ============================================================

def build_site_summary(matched, year):

    results = []

    for site_id, group in matched.groupby(
        "epa_site_id"
    ):

        total = len(group)

        matched_count = int(
            group["nasa_match"].sum()
        )

        unmatched_count = (
            total - matched_count
        )

        boundary_count = int(
            (~group["within_requested_year"]).sum()
        )

        results.append({

            "year": year,

            "epa_site_id": site_id,

            "epa_records": total,

            "matched_records": matched_count,

            "unmatched_records": unmatched_count,

            "records_outside_requested_year": boundary_count,

            "matching_percentage": (
                matched_count / total * 100
                if total else 0
            )

        })

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / f"site_timestamp_matching_{year}.csv"
    )

    result_df.to_csv(
        output_file,
        index=False
    )

    print("\nSITE-LEVEL MATCHING SUMMARY")
    print(result_df.to_string(index=False))

    print("Saved:", output_file)

    return result_df


# ============================================================
# 8. MEASUREMENT-SERIES MATCHING SUMMARY
# ============================================================

def build_series_summary(matched, year):

    results = []

    for key, group in matched.groupby(
        SERIES_KEYS,
        dropna=False
    ):

        site_id, poc, method_code = key

        total = len(group)

        matched_count = int(
            group["nasa_match"].sum()
        )

        unmatched_count = (
            total - matched_count
        )

        duplicate_count = int(
            group.duplicated(
                subset=["timestamp_utc"],
                keep=False
            ).sum()
        )

        results.append({

            "year": year,

            "epa_site_id": site_id,

            "poc": poc,

            "method_code": method_code,

            "method_type": (
                group["method_type"].dropna().iloc[0]
                if group["method_type"].notna().any()
                else None
            ),

            "epa_records": total,

            "unique_timestamps": (
                group["timestamp_utc"].nunique()
            ),

            "duplicate_rows_within_series": duplicate_count,

            "matched_records": matched_count,

            "unmatched_records": unmatched_count,

            "matching_percentage": (
                matched_count / total * 100
                if total else 0
            ),

            "records_outside_requested_year": int(
                (~group["within_requested_year"]).sum()
            ),

            "missing_measurements": int(
                group["sample_measurement"].isna().sum()
            )

        })

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / f"measurement_series_matching_{year}.csv"
    )

    result_df.to_csv(
        output_file,
        index=False
    )

    print("\nMEASUREMENT-SERIES SUMMARY")
    print(result_df.to_string(index=False))

    print("Saved:", output_file)

    return result_df


# ============================================================
# 9. DUPLICATE EPA SERIES TIMESTAMP AUDIT
# ============================================================

def audit_duplicate_series_timestamps(matched, year):

    duplicate_records = matched[
        matched.duplicated(
            subset=SERIES_KEYS + ["timestamp_utc"],
            keep=False
        )
    ].copy()

    output_file = (
        OUTPUT_DIR
        / f"epa_duplicate_series_timestamps_{year}.csv"
    )

    duplicate_records.to_csv(
        output_file,
        index=False
    )

    print("\nDUPLICATE SERIES TIMESTAMP AUDIT")

    print(
        "Duplicate rows:",
        len(duplicate_records)
    )

    print("Saved:", output_file)

    return duplicate_records


# ============================================================
# 10. SITE 27-013-5510 DETAILED INVESTIGATION
# ============================================================

def investigate_site_27(matched, year):

    site_data = matched[
        matched["epa_site_id"] == "27-013-5510"
    ].copy()

    if site_data.empty:

        print(
            f"Site 27-013-5510 not found in {year}."
        )

        return None

    detail = (
        site_data.groupby(
            [
                "poc",
                "method_code",
                "method_type"
            ],
            dropna=False
        )
        .agg(

            records=(
                "timestamp_utc",
                "size"
            ),

            unique_timestamps=(
                "timestamp_utc",
                "nunique"
            ),

            matched_records=(
                "nasa_match",
                "sum"
            ),

            unmatched_records=(
                "nasa_match",
                lambda x: int((~x).sum())
            ),

            first_timestamp=(
                "timestamp_utc",
                "min"
            ),

            last_timestamp=(
                "timestamp_utc",
                "max"
            )

        )
        .reset_index()
    )

    detail_file = (
        OUTPUT_DIR
        / f"site_27_series_detail_{year}.csv"
    )

    detail.to_csv(
        detail_file,
        index=False
    )

    print("\nSITE 27-013-5510 DETAILS")
    print(detail.to_string(index=False))

    print("Saved:", detail_file)

    return detail


# ============================================================
# 11. EPA TIMESTAMP / POC / METHOD SUMMARY
# ============================================================

def build_timestamp_summary(matched, year):

    result = (
        matched.groupby(
            [
                "epa_site_id",
                "timestamp_utc"
            ],
            dropna=False
        )
        .agg(

            epa_rows=(
                "epa_site_id",
                "size"
            ),

            matched_rows=(
                "nasa_match",
                "sum"
            ),

            poc_count=(
                "poc",
                "nunique"
            ),

            method_count=(
                "method_code",
                "nunique"
            )

        )
        .reset_index()
    )

    result["year"] = year

    output_file = (
        OUTPUT_DIR
        / f"epa_timestamp_poc_method_summary_{year}.csv"
    )

    result.to_csv(
        output_file,
        index=False
    )

    return result


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    all_site_results = []

    all_series_results = []

    all_year_results = []

    for year in [2024, 2025]:

        print("\n\n")

        print("=" * 80)

        print(
            f"EXACT UTC MATCHING AUDIT: {year}"
        )

        print("=" * 80)

        # Load data.
        epa = load_epa(year)

        nasa = load_nasa(year)

        # Match exact site and UTC timestamp.
        matched = match_epa_nasa(
            epa,
            nasa,
            year
        )

        # Save matched audit records.
        matched_file = (
            OUTPUT_DIR
            / f"epa_nasa_matching_records_{year}.csv"
        )

        matched.to_csv(
            matched_file,
            index=False
        )

        print(
            "\nMatching records saved:",
            matched_file
        )

        # Boundary investigation.
        boundary_df = audit_year_boundaries(
            matched,
            year
        )

        # Site-level summary.
        site_df = build_site_summary(
            matched,
            year
        )

        all_site_results.append(site_df)

        # Measurement-series summary.
        series_df = build_series_summary(
            matched,
            year
        )

        all_series_results.append(series_df)

        # Duplicate audit.
        duplicate_df = audit_duplicate_series_timestamps(
            matched,
            year
        )

        # Special site investigation.
        investigate_site_27(
            matched,
            year
        )

        # Timestamp summary.
        timestamp_df = build_timestamp_summary(
            matched,
            year
        )

        # Overall yearly totals.
        total = len(matched)

        matched_count = int(
            matched["nasa_match"].sum()
        )

        unmatched_count = (
            total - matched_count
        )

        boundary_count = len(boundary_df)

        all_year_results.append({

            "year": year,

            "epa_records": total,

            "matched_records": matched_count,

            "unmatched_records": unmatched_count,

            "matching_percentage": (
                matched_count / total * 100
                if total else 0
            ),

            "boundary_records": boundary_count,

            "duplicate_series_rows": len(duplicate_df),

            "measurement_series": len(series_df)

        })

        print("\nYEAR SUMMARY")
        print("-" * 65)

        print("EPA records:", total)

        print("Matched:", matched_count)

        print("Unmatched:", unmatched_count)

        print(
            "Matching percentage:",
            round(
                matched_count / total * 100,
                6
            )
        )

        print("Boundary records:", boundary_count)

        print(
            "Duplicate series rows:",
            len(duplicate_df)
        )

    # --------------------------------------------------------
    # Consolidated reports
    # --------------------------------------------------------

    all_sites = pd.concat(
        all_site_results,
        ignore_index=True
    )

    all_series = pd.concat(
        all_series_results,
        ignore_index=True
    )

    yearly_summary = pd.DataFrame(
        all_year_results
    )

    all_sites.to_csv(
        OUTPUT_DIR / "site_timestamp_matching_summary.csv",
        index=False
    )

    all_series.to_csv(
        OUTPUT_DIR / "measurement_series_matching_summary.csv",
        index=False
    )

    yearly_summary.to_csv(
        OUTPUT_DIR / "yearly_matching_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n")

    print("=" * 80)

    print("CONSOLIDATED MATCHING RESULTS")

    print("=" * 80)

    print(
        yearly_summary.to_string(index=False)
    )

    print("\nTotal EPA records:")

    print(
        int(yearly_summary["epa_records"].sum())
    )

    print("\nTotal matched records:")

    print(
        int(yearly_summary["matched_records"].sum())
    )

    print("\nTotal unmatched records:")

    print(
        int(yearly_summary["unmatched_records"].sum())
    )

    print("\nOutput directory:")

    print(OUTPUT_DIR)

    print("\nOriginal EPA and NASA files were not modified.")

    print("\n" + "=" * 80)

    print("EPA-NASA EXACT UTC MATCHING AUDIT COMPLETED")

    print("=" * 80)


# ============================================================
# 13. RUN
# ============================================================

if __name__ == "__main__":

    main()
