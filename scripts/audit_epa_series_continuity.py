
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

EPA_FILES = {
    2024: ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    2025: ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet"
}

OUTPUT_DIR = (
    ROOT / "reports/environmental_data_audit/series_continuity"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SITES = [
    "13-069-0002",
    "27-013-5510"
]

con = duckdb.connect()


# ============================================================
# 2. LOAD TARGET-SITE EPA RECORDS
# ============================================================

def load_data(year):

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

        "Sample Measurement" AS measurement,

        "Qualifier" AS qualifier,

        "Units of Measure" AS units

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
        [str(path), TARGET_SITES]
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

    df["measurement"] = pd.to_numeric(
        df["measurement"],
        errors="coerce"
    )

    df["year"] = year

    df["series_id"] = (
        df["epa_site_id"]
        + "|POC:"
        + df["poc"].astype(str)
        + "|METHOD:"
        + df["method_code"].astype(str)
    )

    df = df.sort_values(
        ["epa_site_id", "series_id", "timestamp_utc"]
    )

    print("Records:", len(df))
    print("Sites:", df["epa_site_id"].nunique())
    print("Series:", df["series_id"].nunique())
    print("Invalid UTC timestamps:", df["timestamp_utc"].isna().sum())

    return df


# ============================================================
# 3. SERIES START AND END DATES
# ============================================================

def create_series_inventory(df):

    valid = df.dropna(subset=["timestamp_utc"]).copy()

    inventory = (
        valid.groupby(
            [
                "epa_site_id",
                "poc",
                "method_code",
                "method_type",
                "series_id"
            ],
            dropna=False
        )
        .agg(
            record_count=("timestamp_utc", "size"),
            unique_hours=("timestamp_utc", "nunique"),
            first_timestamp_utc=("timestamp_utc", "min"),
            last_timestamp_utc=("timestamp_utc", "max"),
            missing_measurements=("measurement", lambda x: x.isna().sum()),
            negative_measurements=("measurement", lambda x: (x < 0).sum())
        )
        .reset_index()
    )

    inventory["duration_days"] = (
        inventory["last_timestamp_utc"]
        - inventory["first_timestamp_utc"]
    ).dt.total_seconds() / 86400

    return inventory


# ============================================================
# 4. MONTHLY SERIES COVERAGE
# ============================================================

def create_monthly_coverage(df):

    valid = df.dropna(subset=["timestamp_utc"]).copy()

    valid["month"] = (
        valid["timestamp_utc"]
        .dt.strftime("%Y-%m")
    )

    monthly = (
        valid.groupby(
            [
                "epa_site_id",
                "series_id",
                "poc",
                "method_code",
                "month"
            ]
        )
        .agg(
            records=("timestamp_utc", "size"),
            first_timestamp=("timestamp_utc", "min"),
            last_timestamp=("timestamp_utc", "max")
        )
        .reset_index()
    )

    return monthly


# ============================================================
# 5. SERIES-LEVEL TIME GAPS
# ============================================================

def create_gap_report(df):

    valid = df.dropna(subset=["timestamp_utc"]).copy()

    valid = valid.sort_values(
        [
            "epa_site_id",
            "series_id",
            "timestamp_utc"
        ]
    )

    valid["previous_timestamp"] = (
        valid.groupby(
            ["epa_site_id", "series_id"]
        )["timestamp_utc"].shift(1)
    )

    valid["gap_hours"] = (
        valid["timestamp_utc"]
        - valid["previous_timestamp"]
    ).dt.total_seconds() / 3600

    # A gap greater than one hour means at least one
    # hourly timestamp is absent between consecutive records.
    gaps = valid[
        valid["gap_hours"] > 1
    ].copy()

    gaps["missing_hours_between_records"] = (
        gaps["gap_hours"] - 1
    )

    return gaps[
        [
            "epa_site_id",
            "series_id",
            "poc",
            "method_code",
            "previous_timestamp",
            "timestamp_utc",
            "gap_hours",
            "missing_hours_between_records"
        ]
    ]


# ============================================================
# 6. COMPARE SERIES WINDOWS AT EACH PHYSICAL SITE
# ============================================================

def create_series_window_comparison(inventory):

    results = []

    for site_id, site_df in inventory.groupby("epa_site_id"):

        rows = site_df.to_dict("records")

        for i in range(len(rows)):

            for j in range(i + 1, len(rows)):

                a = rows[i]
                b = rows[j]

                overlap_start = max(
                    a["first_timestamp_utc"],
                    b["first_timestamp_utc"]
                )

                overlap_end = min(
                    a["last_timestamp_utc"],
                    b["last_timestamp_utc"]
                )

                if overlap_start <= overlap_end:

                    relationship = "Overlapping date ranges"

                elif (
                    a["last_timestamp_utc"]
                    < b["first_timestamp_utc"]
                ):

                    relationship = "Series A ends before Series B starts"

                else:

                    relationship = "Series B ends before Series A starts"

                results.append({

                    "epa_site_id": site_id,

                    "series_a": a["series_id"],

                    "series_b": b["series_id"],

                    "series_a_start": a["first_timestamp_utc"],

                    "series_a_end": a["last_timestamp_utc"],

                    "series_b_start": b["first_timestamp_utc"],

                    "series_b_end": b["last_timestamp_utc"],

                    "relationship": relationship,

                    "overlap_start": (
                        overlap_start
                        if overlap_start <= overlap_end
                        else pd.NaT
                    ),

                    "overlap_end": (
                        overlap_end
                        if overlap_start <= overlap_end
                        else pd.NaT
                    )

                })

    return pd.DataFrame(results)


# ============================================================
# 7. DETECT SERIES TRANSITIONS
# ============================================================

def create_transition_report(inventory):

    results = []

    for site_id, site_df in inventory.groupby("epa_site_id"):

        ordered = site_df.sort_values(
            "first_timestamp_utc"
        ).reset_index(drop=True)

        for i in range(len(ordered) - 1):

            current = ordered.iloc[i]
            following = ordered.iloc[i + 1]

            gap_hours = (
                following["first_timestamp_utc"]
                - current["last_timestamp_utc"]
            ).total_seconds() / 3600

            if gap_hours < 0:

                status = "Date-range overlap"

            elif gap_hours == 0:

                status = "Same boundary timestamp"

            elif gap_hours <= 1:

                status = "Continuous boundary"

            else:

                status = "Gap between series"

            results.append({

                "epa_site_id": site_id,

                "previous_series": current["series_id"],

                "next_series": following["series_id"],

                "previous_series_last_timestamp": (
                    current["last_timestamp_utc"]
                ),

                "next_series_first_timestamp": (
                    following["first_timestamp_utc"]
                ),

                "gap_hours": gap_hours,

                "transition_status": status

            })

    return pd.DataFrame(results)


# ============================================================
# 8. CROSS-YEAR CONTINUITY
# ============================================================

def create_cross_year_report(all_data):

    valid = all_data.dropna(
        subset=["timestamp_utc"]
    ).copy()

    inventory = create_series_inventory(valid)

    results = []

    for site_id in TARGET_SITES:

        site_df = inventory[
            inventory["epa_site_id"] == site_id
        ]

        for series_id, series_df in site_df.groupby("series_id"):

            years = sorted(
                set(
                    all_data.loc[
                        all_data["series_id"] == series_id,
                        "year"
                    ]
                )
            )

            results.append({

                "epa_site_id": site_id,

                "series_id": series_id,

                "years_present": ",".join(
                    str(year) for year in years
                ),

                "present_in_2024": 2024 in years,

                "present_in_2025": 2025 in years,

                "first_timestamp_utc": (
                    series_df["first_timestamp_utc"].min()
                ),

                "last_timestamp_utc": (
                    series_df["last_timestamp_utc"].max()
                )

            })

    return pd.DataFrame(results)


# ============================================================
# 9. PRINT SITE-SPECIFIC SUMMARY
# ============================================================

def print_site_summary(inventory, transitions, year):

    print("\n" + "=" * 80)
    print(f"SERIES CONTINUITY SUMMARY: {year}")
    print("=" * 80)

    for site_id in TARGET_SITES:

        print(f"\nSITE: {site_id}")

        site_inventory = inventory[
            inventory["epa_site_id"] == site_id
        ]

        if site_inventory.empty:

            print("No records found.")
            continue

        print("\nSeries inventory:")

        print(
            site_inventory[
                [
                    "poc",
                    "method_code",
                    "record_count",
                    "first_timestamp_utc",
                    "last_timestamp_utc"
                ]
            ].to_string(index=False)
        )

        site_transitions = transitions[
            transitions["epa_site_id"] == site_id
        ]

        print("\nTransitions:")

        if site_transitions.empty:

            print("No transitions identified.")

        else:

            print(
                site_transitions.to_string(index=False)
            )


# ============================================================
# 10. MAIN
# ============================================================

def main():

    yearly_data = []

    for year in [2024, 2025]:

        print("\nLoading year:", year)

        df = load_data(year)

        yearly_data.append(df)

        inventory = create_series_inventory(df)

        monthly = create_monthly_coverage(df)

        gaps = create_gap_report(df)

        windows = create_series_window_comparison(
            inventory
        )

        transitions = create_transition_report(
            inventory
        )

        # Save year-specific outputs.
        inventory.to_csv(
            OUTPUT_DIR / f"series_inventory_{year}.csv",
            index=False
        )

        monthly.to_csv(
            OUTPUT_DIR / f"monthly_series_coverage_{year}.csv",
            index=False
        )

        gaps.to_csv(
            OUTPUT_DIR / f"series_gaps_{year}.csv",
            index=False
        )

        windows.to_csv(
            OUTPUT_DIR / f"series_window_comparison_{year}.csv",
            index=False
        )

        transitions.to_csv(
            OUTPUT_DIR / f"series_transitions_{year}.csv",
            index=False
        )

        print_site_summary(
            inventory,
            transitions,
            year
        )

        print("\nGap count:", len(gaps))

    # --------------------------------------------------------
    # COMBINE 2024 AND 2025
    # --------------------------------------------------------

    all_data = pd.concat(
        yearly_data,
        ignore_index=True
    )

    combined_inventory = create_series_inventory(
        all_data
    )

    cross_year = create_cross_year_report(
        all_data
    )

    combined_inventory.to_csv(
        OUTPUT_DIR / "combined_series_inventory.csv",
        index=False
    )

    cross_year.to_csv(
        OUTPUT_DIR / "cross_year_series_continuity.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("CROSS-YEAR SERIES CONTINUITY")
    print("=" * 80)

    print(
        cross_year.to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nOriginal EPA Parquet files were not modified.")

    print("\nSERIES CONTINUITY AUDIT COMPLETED")


if __name__ == "__main__":

    main()
