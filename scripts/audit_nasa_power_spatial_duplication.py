
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

PARAMETERS = [
    "T2M",
    "RH2M",
    "WS10M",
    "WD10M",
    "PRECTOTCORR"
]

FILES = {
    "2024": (
        ROOT
        / "data"
        / "raw"
        / "nasa_power"
        / "spatial_pilot_2024_2025_v2"
        / "nasa_power_10_shared_site_pilot_2024.csv"
    ),

    "2025": (
        ROOT
        / "data"
        / "raw"
        / "nasa_power"
        / "spatial_pilot_2025_v1"
        / "nasa_power_10_shared_site_pilot_2025.csv"
    )
}

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "environmental_data_audit"
    / "spatial_duplication_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def load_environmental_data(year, file_path):

    print(f"\nLoading {year} data...")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [
        "epa_site_id",
        "timestamp_utc",
        "epa_latitude",
        "epa_longitude"
    ] + PARAMETERS

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{year}: Missing columns {missing_columns}"
        )

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True,
        errors="raise"
    )

    for column in PARAMETERS:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    if df.duplicated(
        subset=["epa_site_id", "timestamp_utc"]
    ).any():
        raise ValueError(
            f"{year}: Duplicate site/timestamp records."
        )

    if df[PARAMETERS].isna().any().any():
        raise ValueError(
            f"{year}: Missing environmental values."
        )

    if (df[PARAMETERS] == -999).any().any():
        raise ValueError(
            f"{year}: NASA POWER fill values detected."
        )

    print("Shape:", df.shape)
    print("Sites:", df["epa_site_id"].nunique())
    print("Timestamps:", df["timestamp_utc"].nunique())

    return df


def get_site_series(df, site_id):

    site_df = (
        df[df["epa_site_id"] == site_id]
        .sort_values("timestamp_utc")
    )

    return (
        site_df
        .set_index("timestamp_utc")[PARAMETERS]
    )


def compare_site_pair(df, site_a, site_b, year):

    a = get_site_series(df, site_a)
    b = get_site_series(df, site_b)

    if not a.index.equals(b.index):
        raise ValueError(
            f"Timestamp mismatch: {site_a} and {site_b}"
        )

    variable_results = {}

    for parameter in PARAMETERS:

        values_a = a[parameter].to_numpy()
        values_b = b[parameter].to_numpy()

        variable_results[parameter] = bool(
            np.array_equal(values_a, values_b)
        )

    all_variables_identical = all(
        variable_results.values()
    )

    return {
        "year": year,
        "site_a": site_a,
        "site_b": site_b,
        "identical_T2M": variable_results["T2M"],
        "identical_RH2M": variable_results["RH2M"],
        "identical_WS10M": variable_results["WS10M"],
        "identical_WD10M": variable_results["WD10M"],
        "identical_PRECTOTCORR": variable_results["PRECTOTCORR"],
        "all_five_variables_identical": all_variables_identical
    }


# ============================================================
# 3. LOAD BOTH YEARS
# ============================================================

print("=" * 75)
print("NASA POWER SPATIAL DUPLICATION AUDIT")
print("=" * 75)

data_by_year = {}

for year, file_path in FILES.items():

    data_by_year[year] = load_environmental_data(
        year,
        file_path
    )


# ============================================================
# 4. BASIC SITE SUMMARY
# ============================================================

print("\n1. SITE SUMMARY")
print("-" * 55)

site_summaries = []

for year, df in data_by_year.items():

    for site_id, site_df in df.groupby("epa_site_id"):

        site_summaries.append({
            "year": year,
            "epa_site_id": site_id,
            "latitude": site_df["epa_latitude"].iloc[0],
            "longitude": site_df["epa_longitude"].iloc[0],
            "records": len(site_df),
            "unique_timestamps": (
                site_df["timestamp_utc"].nunique()
            )
        })

site_summary_df = pd.DataFrame(site_summaries)

print(site_summary_df.to_string(index=False))

site_summary_file = (
    OUTPUT_DIR
    / "site_summary.csv"
)

site_summary_df.to_csv(
    site_summary_file,
    index=False
)


# ============================================================
# 5. PAIRWISE DUPLICATION AUDIT
# ============================================================

print("\n2. PAIRWISE ENVIRONMENTAL SERIES COMPARISON")
print("-" * 55)

pairwise_results = []

for year, df in data_by_year.items():

    site_ids = sorted(
        df["epa_site_id"].unique()
    )

    print(
        f"\nYear {year}: "
        f"{len(site_ids)} sites, "
        f"{len(list(combinations(site_ids, 2)))} pairs"
    )

    for site_a, site_b in combinations(site_ids, 2):

        result = compare_site_pair(
            df,
            site_a,
            site_b,
            year
        )

        pairwise_results.append(result)

pairwise_df = pd.DataFrame(pairwise_results)

pairwise_file = (
    OUTPUT_DIR
    / "pairwise_duplication_results.csv"
)

pairwise_df.to_csv(
    pairwise_file,
    index=False
)

# Identify pairs where all five variables match
fully_identical_pairs = pairwise_df[
    pairwise_df["all_five_variables_identical"]
].copy()

print("\nFully identical site pairs:")
print(len(fully_identical_pairs))

if not fully_identical_pairs.empty:

    print(
        fully_identical_pairs[
            ["year", "site_a", "site_b"]
        ].to_string(index=False)
    )

else:

    print("No fully identical site pairs found.")


# ============================================================
# 6. VARIABLE-LEVEL DUPLICATION SUMMARY
# ============================================================

print("\n3. VARIABLE-LEVEL DUPLICATION SUMMARY")
print("-" * 55)

variable_summary = []

for year, pair_df in pairwise_df.groupby("year"):

    for parameter in PARAMETERS:

        column = f"identical_{parameter}"

        identical_count = int(
            pair_df[column].sum()
        )

        total_pairs = len(pair_df)

        variable_summary.append({
            "year": year,
            "parameter": parameter,
            "identical_pairs": identical_count,
            "total_pairs": total_pairs,
            "identical_pair_percentage": (
                identical_count / total_pairs * 100
                if total_pairs else 0
            )
        })

variable_summary_df = pd.DataFrame(
    variable_summary
)

print(variable_summary_df.to_string(index=False))

variable_summary_file = (
    OUTPUT_DIR
    / "variable_duplication_summary.csv"
)

variable_summary_df.to_csv(
    variable_summary_file,
    index=False
)


# ============================================================
# 7. IDENTIFY EXACT DUPLICATE MULTIVARIABLE SERIES
# ============================================================

print("\n4. IDENTICAL FIVE-VARIABLE TIME SERIES")
print("-" * 55)

fingerprint_results = []

for year, df in data_by_year.items():

    fingerprints = {}

    for site_id in sorted(df["epa_site_id"].unique()):

        site_data = get_site_series(
            df,
            site_id
        )

        # Include timestamps and all five parameter values.
        fingerprint = pd.util.hash_pandas_object(
            site_data,
            index=True
        ).values.tobytes()

        fingerprints[site_id] = fingerprint

    groups = {}

    for site_id, fingerprint in fingerprints.items():

        groups.setdefault(
            fingerprint,
            []
        ).append(site_id)

    for group in groups.values():

        if len(group) > 1:

            fingerprint_results.append({
                "year": year,
                "sites": ";".join(group),
                "number_of_sites": len(group)
            })

if fingerprint_results:

    fingerprint_df = pd.DataFrame(
        fingerprint_results
    )

    print(fingerprint_df.to_string(index=False))

else:

    fingerprint_df = pd.DataFrame(
        columns=[
            "year",
            "sites",
            "number_of_sites"
        ]
    )

    print("No identical multivariable time-series groups found.")

fingerprint_file = (
    OUTPUT_DIR
    / "identical_multivariable_series_groups.csv"
)

fingerprint_df.to_csv(
    fingerprint_file,
    index=False
)


# ============================================================
# 8. CROSS-YEAR SITE CONSISTENCY CHECK
# ============================================================

print("\n5. CROSS-YEAR DATA COVERAGE")
print("-" * 55)

sites_2024 = set(
    data_by_year["2024"]["epa_site_id"].unique()
)

sites_2025 = set(
    data_by_year["2025"]["epa_site_id"].unique()
)

print("2024 sites:", len(sites_2024))
print("2025 sites:", len(sites_2025))
print("Shared sites:", len(sites_2024 & sites_2025))
print("2024-only sites:", len(sites_2024 - sites_2025))
print("2025-only sites:", len(sites_2025 - sites_2024))


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n6. FINAL AUDIT SUMMARY")
print("-" * 55)

for year, df in data_by_year.items():

    print(f"\nYear {year}")

    print("Sites:", df["epa_site_id"].nunique())
    print("Rows:", len(df))

    print(
        "Missing environmental cells:",
        int(df[PARAMETERS].isna().sum().sum())
    )

    print(
        "Fill-value cells:",
        int((df[PARAMETERS] == -999).sum().sum())
    )

    print(
        "Duplicate site/timestamp records:",
        int(
            df.duplicated(
                subset=["epa_site_id", "timestamp_utc"]
            ).sum()
        )
    )

print("\nTotal pairwise comparisons:", len(pairwise_df))

print(
    "Fully identical pairs:",
    len(fully_identical_pairs)
)

print(
    "Identical multivariable groups:",
    len(fingerprint_df)
)

print("\nOUTPUT FILES")
print("-" * 55)
print("Site summary:", site_summary_file)
print("Pairwise results:", pairwise_file)
print("Variable summary:", variable_summary_file)
print("Identical series groups:", fingerprint_file)

print("\nOriginal NASA POWER and EPA data were not modified.")

print("\n" + "=" * 75)
print("SPATIAL DUPLICATION AUDIT COMPLETED")
print("=" * 75)
