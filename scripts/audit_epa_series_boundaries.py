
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
    ROOT / "reports/environmental_data_audit/series_boundaries"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

# Windows are centred around the relevant transition dates.
# All timestamps are UTC.

BOUNDARY_WINDOWS = [
    {
        "name": "site13_poc23_to_poc3_2024",
        "year": 2024,
        "site": "13-069-0002",
        "start": "2024-08-03 00:00:00",
        "end": "2024-08-07 23:00:00"
    },
    {
        "name": "site27_poc23_to_poc3_2025",
        "year": 2025,
        "site": "27-013-5510",
        "start": "2025-07-21 00:00:00",
        "end": "2025-07-25 23:00:00"
    },
    {
        "name": "site13_poc3_poc4_start_2024",
        "year": 2024,
        "site": "13-069-0002",
        "start": "2024-10-15 00:00:00",
        "end": "2024-10-20 23:00:00"
    },
    {
        "name": "site13_poc3_poc4_end_2025",
        "year": 2025,
        "site": "13-069-0002",
        "start": "2025-07-27 00:00:00",
        "end": "2025-07-31 23:00:00"
    }
]


# ============================================================
# 2. LOAD OBSERVATIONS AROUND A BOUNDARY
# ============================================================

def load_boundary_data(config):

    year = config["year"]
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

        "Units of Measure" AS units,

        "Qualifier" AS qualifier

    FROM read_parquet(?)

    WHERE
        lpad(trim("State Code"), 2, '0')
        || '-'
        || lpad(trim("County Code"), 3, '0')
        || '-'
        || lpad(trim("Site Num"), 4, '0')
        = ?
    """

    df = con.execute(
        query,
        [str(path), config["site"]]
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

    start = pd.Timestamp(
        config["start"],
        tz="UTC"
    )

    end = pd.Timestamp(
        config["end"],
        tz="UTC"
    )

    df = df[
        df["timestamp_utc"].between(start, end)
    ].copy()

    df["series_id"] = (
        df["epa_site_id"]
        + "|POC:"
        + df["poc"].astype(str)
        + "|METHOD:"
        + df["method_code"].astype(str)
    )

    df["boundary_name"] = config["name"]

    df["year"] = year

    return df.sort_values(
        ["timestamp_utc", "poc", "method_code"]
    )


# ============================================================
# 3. SUMMARISE SERIES WITHIN EACH BOUNDARY WINDOW
# ============================================================

def create_window_summary(df, config):

    results = []

    for series_id, group in df.groupby("series_id"):

        measurements = group["measurement"].dropna()

        results.append({

            "boundary_name": config["name"],

            "year": config["year"],

            "site": config["site"],

            "series_id": series_id,

            "poc": group["poc"].iloc[0],

            "method_code": group["method_code"].iloc[0],

            "record_count": len(group),

            "valid_measurement_count": len(measurements),

            "first_timestamp_utc": group["timestamp_utc"].min(),

            "last_timestamp_utc": group["timestamp_utc"].max(),

            "mean_pm25": (
                measurements.mean()
                if len(measurements) else None
            ),

            "median_pm25": (
                measurements.median()
                if len(measurements) else None
            ),

            "minimum_pm25": (
                measurements.min()
                if len(measurements) else None
            ),

            "maximum_pm25": (
                measurements.max()
                if len(measurements) else None
            )

        })

    return pd.DataFrame(results)


# ============================================================
# 4. COMPARE POC 3 AND POC 4 AT IDENTICAL TIMESTAMPS
# ============================================================

def compare_poc3_poc4(df, config):

    poc3 = df[
        df["poc"] == "3"
    ][
        ["timestamp_utc", "measurement", "qualifier"]
    ].copy()

    poc4 = df[
        df["poc"] == "4"
    ][
        ["timestamp_utc", "measurement", "qualifier"]
    ].copy()

    if poc3.empty or poc4.empty:
        return pd.DataFrame()

    paired = poc3.merge(
        poc4,
        on="timestamp_utc",
        how="inner",
        suffixes=("_poc3", "_poc4"),
        validate="one_to_one"
    )

    if paired.empty:
        return paired

    paired["difference_poc3_minus_poc4"] = (
        paired["measurement_poc3"]
        - paired["measurement_poc4"]
    )

    paired["absolute_difference"] = (
        paired["difference_poc3_minus_poc4"].abs()
    )

    paired["boundary_name"] = config["name"]

    paired["epa_site_id"] = config["site"]

    return paired


# ============================================================
# 5. COMBINE ALL BOUNDARY WINDOWS
# ============================================================

def main():

    all_observations = []
    all_summaries = []
    all_paired = []

    for config in BOUNDARY_WINDOWS:

        print("\n" + "=" * 80)
        print("BOUNDARY:", config["name"])
        print("=" * 80)

        df = load_boundary_data(config)

        summary = create_window_summary(
            df,
            config
        )

        paired = compare_poc3_poc4(
            df,
            config
        )

        all_observations.append(df)
        all_summaries.append(summary)

        if not paired.empty:
            all_paired.append(paired)

        # Save each boundary separately.
        df.to_csv(
            OUTPUT_DIR / f"{config['name']}_observations.csv",
            index=False
        )

        summary.to_csv(
            OUTPUT_DIR / f"{config['name']}_summary.csv",
            index=False
        )

        if not paired.empty:

            paired.to_csv(
                OUTPUT_DIR / f"{config['name']}_poc3_poc4_comparison.csv",
                index=False
            )

        print("\nSeries summary:")

        if summary.empty:
            print("No records found.")
        else:
            print(summary.to_string(index=False))

        print("\nNumber of records:", len(df))

        if not paired.empty:

            print("\nPOC 3 / POC 4 simultaneous comparison:")

            print("Paired hours:", len(paired))

            print(
                "Mean signed difference:",
                paired["difference_poc3_minus_poc4"].mean()
            )

            print(
                "Mean absolute difference:",
                paired["absolute_difference"].mean()
            )

    # --------------------------------------------------------
    # CONSOLIDATED OUTPUTS
    # --------------------------------------------------------

    observations = pd.concat(
        all_observations,
        ignore_index=True
    )

    summaries = pd.concat(
        all_summaries,
        ignore_index=True
    )

    observations.to_csv(
        OUTPUT_DIR / "all_boundary_observations.csv",
        index=False
    )

    summaries.to_csv(
        OUTPUT_DIR / "all_boundary_summaries.csv",
        index=False
    )

    if all_paired:

        paired_all = pd.concat(
            all_paired,
            ignore_index=True
        )

        paired_all.to_csv(
            OUTPUT_DIR / "all_poc3_poc4_boundary_comparisons.csv",
            index=False
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("EPA SERIES BOUNDARY AUDIT COMPLETED")
    print("=" * 80)

    print("\nTotal observations extracted:", len(observations))

    print("Boundary windows:", len(BOUNDARY_WINDOWS))

    print("\nBoundary summary:")

    print(summaries.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nOriginal EPA data were not modified.")


if __name__ == "__main__":

    main()
