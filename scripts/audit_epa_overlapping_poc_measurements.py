
from pathlib import Path
from itertools import combinations

import duckdb
import pandas as pd
import numpy as np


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

OUTPUT_DIR = (
    ROOT / "reports" / "environmental_data_audit"
    / "poc_overlap_audit"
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

# Tolerance used only to describe numerical agreement.
# It does not modify or average measurements.
AGREEMENT_TOLERANCE = 0.1

con = duckdb.connect()


# ============================================================
# 2. LOAD EPA DATA
# ============================================================

def load_epa_data(year):

    print(f"\nLoading EPA {year}...")

    path = EPA_FILES[year]

    if not path.exists():
        raise FileNotFoundError(path)

    query = """
    SELECT

        lpad(trim("State Code"), 2, '0')
        || '-'
        || lpad(trim("County Code"), 3, '0')
        || '-'
        || lpad(trim("Site Num"), 4, '0')
            AS epa_site_id,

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
        [str(path), SITE_IDS]
    ).df()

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

    df["series_id"] = (
        df["epa_site_id"].astype(str)
        + "|POC:"
        + df["poc"].astype(str)
        + "|METHOD:"
        + df["method_code"].astype(str)
    )

    print("Records:", len(df))
    print("Physical sites:", df["epa_site_id"].nunique())
    print("Measurement series:", df["series_id"].nunique())
    print(
        "Invalid timestamps:",
        int(df["timestamp_utc"].isna().sum())
    )

    return df


# ============================================================
# 3. BASIC SERIES SUMMARY
# ============================================================

def create_series_summary(df, year):

    result = (
        df.groupby(
            [
                "epa_site_id",
                "poc",
                "method_code",
                "method_type"
            ],
            dropna=False
        )
        .agg(
            records=("timestamp_utc", "size"),
            unique_timestamps=("timestamp_utc", "nunique"),
            first_timestamp=("timestamp_utc", "min"),
            last_timestamp=("timestamp_utc", "max"),
            missing_measurements=(
                "sample_measurement",
                lambda x: int(x.isna().sum())
            )
        )
        .reset_index()
    )

    result["year"] = year

    return result


# ============================================================
# 4. IDENTIFY PHYSICAL SITE / UTC HOUR OVERLAPS
# ============================================================

def identify_overlapping_timestamps(df, year):

    print("\nIdentifying overlapping site timestamps...")

    valid = df[
        df["timestamp_utc"].notna()
        & df["sample_measurement"].notna()
    ].copy()

    # Number of measurement records at each physical site/hour.
    timestamp_counts = (
        valid.groupby(
            [
                "epa_site_id",
                "timestamp_utc"
            ]
        )
        .agg(
            measurement_rows=("series_id", "size"),
            distinct_series=("series_id", "nunique"),
            distinct_poc=("poc", "nunique"),
            distinct_methods=("method_code", "nunique")
        )
        .reset_index()
    )

    overlapping_keys = timestamp_counts[
        timestamp_counts["distinct_series"] > 1
    ].copy()

    # Preserve all original measurements for overlapping hours.
    overlapping_details = valid.merge(
        overlapping_keys[
            [
                "epa_site_id",
                "timestamp_utc",
                "measurement_rows",
                "distinct_series",
                "distinct_poc",
                "distinct_methods"
            ]
        ],
        on=[
            "epa_site_id",
            "timestamp_utc"
        ],
        how="inner",
        validate="many_to_one"
    )

    overlapping_details = overlapping_details.sort_values(
        [
            "epa_site_id",
            "timestamp_utc",
            "poc",
            "method_code"
        ]
    )

    overlapping_keys["year"] = year
    overlapping_details["year"] = year

    print("Unique site/hour combinations:", len(timestamp_counts))

    print("Overlapping site/hour combinations:", len(overlapping_keys))

    print(
        "Rows involved in overlapping hours:",
        len(overlapping_details)
    )

    return (
        timestamp_counts,
        overlapping_keys,
        overlapping_details
    )


# ============================================================
# 5. PAIRWISE POC / METHOD COMPARISON
# ============================================================

def compare_series_pairs(df, year):

    print("\nComparing overlapping measurement-series pairs...")

    valid = df[
        df["timestamp_utc"].notna()
        & df["sample_measurement"].notna()
    ].copy()

    results = []
    pair_details = []

    for site_id, site_df in valid.groupby("epa_site_id"):

        series_list = []

        for series_id, series_df in site_df.groupby("series_id"):

            series_df = series_df[
                [
                    "timestamp_utc",
                    "sample_measurement",
                    "poc",
                    "method_code",
                    "method_type",
                    "qualifier"
                ]
            ].copy()

            # Ensure one observation per series and timestamp.
            duplicate_count = int(
                series_df["timestamp_utc"].duplicated().sum()
            )

            if duplicate_count > 0:

                print(
                    f"WARNING: {site_id}, {series_id}: "
                    f"{duplicate_count} duplicate timestamps."
                )

                continue

            series_list.append(
                (series_id, series_df)
            )

        for (series_a, data_a), (series_b, data_b) in combinations(
            series_list,
            2
        ):

            merged = data_a.merge(
                data_b,
                on="timestamp_utc",
                how="inner",
                suffixes=("_a", "_b"),
                validate="one_to_one"
            )

            if merged.empty:
                continue

            values_a = merged["sample_measurement_a"]
            values_b = merged["sample_measurement_b"]

            difference = values_a - values_b

            absolute_difference = difference.abs()

            # Correlation is only descriptive and is undefined
            # when either series has no variation.
            correlation = (
                values_a.corr(values_b)
                if len(merged) >= 2
                and values_a.nunique() > 1
                and values_b.nunique() > 1
                else np.nan
            )

            result = {

                "year": year,

                "epa_site_id": site_id,

                "series_a": series_a,

                "series_b": series_b,

                "poc_a": merged["poc_a"].iloc[0],

                "method_a": merged["method_code_a"].iloc[0],

                "poc_b": merged["poc_b"].iloc[0],

                "method_b": merged["method_code_b"].iloc[0],

                "overlapping_hours": len(merged),

                "mean_measurement_a": values_a.mean(),

                "mean_measurement_b": values_b.mean(),

                "mean_signed_difference_a_minus_b": difference.mean(),

                "mean_absolute_difference": absolute_difference.mean(),

                "median_absolute_difference": absolute_difference.median(),

                "maximum_absolute_difference": absolute_difference.max(),

                "correlation": correlation,

                "within_tolerance_count": int(
                    (absolute_difference <= AGREEMENT_TOLERANCE).sum()
                ),

                "within_tolerance_percentage": (
                    absolute_difference.le(
                        AGREEMENT_TOLERANCE
                    ).mean() * 100
                ),

                "exactly_equal_count": int(
                    values_a.eq(values_b).sum()
                ),

                "negative_measurement_a_count": int(
                    (values_a < 0).sum()
                ),

                "negative_measurement_b_count": int(
                    (values_b < 0).sum()
                )

            }

            results.append(result)

            # Keep detailed observation-level comparisons.
            detail = merged.copy()

            detail["year"] = year
            detail["epa_site_id"] = site_id
            detail["series_a"] = series_a
            detail["series_b"] = series_b

            detail["difference_a_minus_b"] = difference

            detail["absolute_difference"] = absolute_difference

            detail["within_tolerance"] = (
                absolute_difference <= AGREEMENT_TOLERANCE
            )

            pair_details.append(detail)

    summary_df = pd.DataFrame(results)

    if pair_details:

        detail_df = pd.concat(
            pair_details,
            ignore_index=True
        )

    else:

        detail_df = pd.DataFrame()

    return summary_df, detail_df


# ============================================================
# 6. CHECK SAME POC WITH DIFFERENT METHODS
# ============================================================

def same_poc_different_methods(pair_summary):

    if pair_summary.empty:
        return pd.DataFrame()

    result = pair_summary[
        pair_summary["poc_a"] == pair_summary["poc_b"]
    ].copy()

    return result


# ============================================================
# 7. CHECK DIFFERENT POC WITH SAME METHOD
# ============================================================

def different_poc_same_method(pair_summary):

    if pair_summary.empty:
        return pd.DataFrame()

    result = pair_summary[
        (pair_summary["poc_a"] != pair_summary["poc_b"])
        & (pair_summary["method_a"] == pair_summary["method_b"])
    ].copy()

    return result


# ============================================================
# 8. QUALIFIER DISTRIBUTION FOR OVERLAPPING OBSERVATIONS
# ============================================================

def qualifier_audit(overlap_details, year):

    result = (
        overlap_details.groupby(
            [
                "epa_site_id",
                "poc",
                "method_code",
                "qualifier"
            ],
            dropna=False
        )
        .size()
        .reset_index(name="records")
    )

    result["year"] = year

    return result


# ============================================================
# 9. SITE-LEVEL OVERLAP SUMMARY
# ============================================================

def site_overlap_summary(
    timestamp_counts,
    overlapping_keys,
    year
):

    results = []

    for site_id, group in timestamp_counts.groupby(
        "epa_site_id"
    ):

        overlap_count = int(
            (group["distinct_series"] > 1).sum()
        )

        total_hours = len(group)

        results.append({

            "year": year,

            "epa_site_id": site_id,

            "unique_site_hours": total_hours,

            "overlapping_site_hours": overlap_count,

            "overlap_percentage": (
                overlap_count / total_hours * 100
                if total_hours else 0
            ),

            "maximum_series_at_one_hour": int(
                group["distinct_series"].max()
            )

        })

    return pd.DataFrame(results)


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    all_series_summaries = []
    all_overlap_summaries = []
    all_pair_summaries = []
    all_pair_details = []
    all_site_summaries = []
    all_qualifier_summaries = []

    for year in [2024, 2025]:

        print("\n\n")

        print("=" * 80)
        print(f"EPA POC OVERLAP AUDIT: {year}")
        print("=" * 80)

        df = load_epa_data(year)

        # Basic series inventory.
        series_summary = create_series_summary(
            df,
            year
        )

        all_series_summaries.append(
            series_summary
        )

        # Identify simultaneous observations.
        (
            timestamp_counts,
            overlapping_keys,
            overlap_details
        ) = identify_overlapping_timestamps(
            df,
            year
        )

        all_overlap_summaries.append(
            overlapping_keys
        )

        # Pairwise comparison.
        pair_summary, pair_details = compare_series_pairs(
            df,
            year
        )

        all_pair_summaries.append(
            pair_summary
        )

        if not pair_details.empty:

            all_pair_details.append(
                pair_details
            )

        # Same POC, different methods.
        same_poc = same_poc_different_methods(
            pair_summary
        )

        # Different POC, same method.
        different_poc = different_poc_same_method(
            pair_summary
        )

        # Site-level overlap summary.
        site_summary = site_overlap_summary(
            timestamp_counts,
            overlapping_keys,
            year
        )

        all_site_summaries.append(
            site_summary
        )

        # Qualifier audit.
        qualifier_summary = qualifier_audit(
            overlap_details,
            year
        )

        all_qualifier_summaries.append(
            qualifier_summary
        )

        # ----------------------------------------------------
        # SAVE YEAR-SPECIFIC REPORTS
        # ----------------------------------------------------

        series_summary.to_csv(
            OUTPUT_DIR / f"series_inventory_{year}.csv",
            index=False
        )

        timestamp_counts.to_csv(
            OUTPUT_DIR / f"site_timestamp_counts_{year}.csv",
            index=False
        )

        overlapping_keys.to_csv(
            OUTPUT_DIR / f"overlapping_site_hours_{year}.csv",
            index=False
        )

        overlap_details.to_csv(
            OUTPUT_DIR / f"overlapping_measurements_{year}.csv",
            index=False
        )

        pair_summary.to_csv(
            OUTPUT_DIR / f"poc_pair_comparison_{year}.csv",
            index=False
        )

        if not pair_details.empty:

            pair_details.to_csv(
                OUTPUT_DIR / f"poc_pair_observation_details_{year}.csv",
                index=False
            )

        same_poc.to_csv(
            OUTPUT_DIR / f"same_poc_different_methods_{year}.csv",
            index=False
        )

        different_poc.to_csv(
            OUTPUT_DIR / f"different_poc_same_method_{year}.csv",
            index=False
        )

        site_summary.to_csv(
            OUTPUT_DIR / f"site_overlap_summary_{year}.csv",
            index=False
        )

        qualifier_summary.to_csv(
            OUTPUT_DIR / f"overlap_qualifier_summary_{year}.csv",
            index=False
        )

        # ----------------------------------------------------
        # DISPLAY SUMMARY
        # ----------------------------------------------------

        print("\nSITE OVERLAP SUMMARY")

        print(
            site_summary.to_string(index=False)
        )

        print("\nPOC/METHOD PAIR COMPARISON")

        if pair_summary.empty:

            print("No overlapping series pairs found.")

        else:

            print(
                pair_summary.to_string(index=False)
            )

        print("\nSame POC, different methods:", len(same_poc))

        print("Different POC, same method:", len(different_poc))

        print(
            "Overlapping site/hour combinations:",
            len(overlapping_keys)
        )

        print(
            "Rows involved in overlapping hours:",
            len(overlap_details)
        )

    # ========================================================
    # CONSOLIDATED REPORTS
    # ========================================================

    def combine(frames):

        nonempty = [
            frame for frame in frames
            if not frame.empty
        ]

        if nonempty:

            return pd.concat(
                nonempty,
                ignore_index=True
            )

        return pd.DataFrame()

    consolidated_series = combine(
        all_series_summaries
    )

    consolidated_overlap = combine(
        all_overlap_summaries
    )

    consolidated_pairs = combine(
        all_pair_summaries
    )

    consolidated_details = combine(
        all_pair_details
    )

    consolidated_sites = combine(
        all_site_summaries
    )

    consolidated_qualifiers = combine(
        all_qualifier_summaries
    )

    consolidated_series.to_csv(
        OUTPUT_DIR / "consolidated_series_inventory.csv",
        index=False
    )

    consolidated_overlap.to_csv(
        OUTPUT_DIR / "consolidated_overlapping_site_hours.csv",
        index=False
    )

    consolidated_pairs.to_csv(
        OUTPUT_DIR / "consolidated_poc_pair_comparison.csv",
        index=False
    )

    consolidated_details.to_csv(
        OUTPUT_DIR / "consolidated_poc_pair_observation_details.csv",
        index=False
    )

    consolidated_sites.to_csv(
        OUTPUT_DIR / "consolidated_site_overlap_summary.csv",
        index=False
    )

    consolidated_qualifiers.to_csv(
        OUTPUT_DIR / "consolidated_overlap_qualifiers.csv",
        index=False
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")

    print("=" * 80)
    print("CONSOLIDATED EPA POC OVERLAP AUDIT")
    print("=" * 80)

    print("\nSite overlap summary:")

    print(
        consolidated_sites.to_string(index=False)
    )

    print("\nPairwise comparison count:")

    print(len(consolidated_pairs))

    print("\nOverlapping site/hour combinations:")

    print(len(consolidated_overlap))

    if not consolidated_pairs.empty:

        print("\nAverage absolute difference by year:")

        print(
            consolidated_pairs.groupby("year")[
                "mean_absolute_difference"
            ].mean().to_string()
        )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nOriginal EPA data were not modified.")

    print("\n" + "=" * 80)
    print("EPA POC OVERLAP AUDIT COMPLETED")
    print("=" * 80)


# ============================================================
# 11. RUN
# ============================================================

if __name__ == "__main__":

    main()
