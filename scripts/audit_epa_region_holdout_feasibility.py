
"""
A12.9 - EPA Regional Holdout Feasibility Audit

Purpose:
    Assess whether the ten EPA administrative regions are suitable
    candidates for a supplementary regional holdout experiment.

Inputs:
    data/processed/method_filtered/pm25_2024_method_filtered.parquet

Outputs:
    reports/a12_9_epa_region_feasibility/
        region_feasibility_summary.csv
        region_state_distribution.csv
        region_state_dominance.csv
        unmapped_sites.csv

Important:
    - Physical sites are identified using State Code, County Code,
      and Site Num.
    - Mexico (State Code 80) is retained in the overall dataset.
    - Mexico is excluded from the ten-region US EPA assessment.
    - No dataset modification, split generation or model training
      is performed.
"""

from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PARQUET = Path(
    "data/processed/method_filtered/pm25_2024_method_filtered.parquet"
)

OUTPUT_DIR = Path(
    "reports/a12_9_epa_region_feasibility"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CORRECT EPA STATE-TO-REGION MAPPING
# ============================================================

EPA_REGIONS = {

    # Region 1 - New England
    9: 1,       # Connecticut
    23: 1,      # Maine
    25: 1,      # Massachusetts
    33: 1,      # New Hampshire
    44: 1,      # Rhode Island
    50: 1,      # Vermont

    # Region 2 - New York / Caribbean
    34: 2,      # New Jersey
    36: 2,      # New York
    72: 2,      # Puerto Rico
    78: 2,      # US Virgin Islands

    # Region 3 - Mid-Atlantic
    10: 3,      # Delaware
    11: 3,      # District of Columbia
    24: 3,      # Maryland
    42: 3,      # Pennsylvania
    51: 3,      # Virginia
    54: 3,      # West Virginia

    # Region 4 - Southeast
    1: 4,       # Alabama
    12: 4,      # Florida
    13: 4,      # Georgia
    21: 4,      # Kentucky
    28: 4,      # Mississippi
    37: 4,      # North Carolina
    45: 4,      # South Carolina
    47: 4,      # Tennessee

    # Region 5 - Great Lakes
    17: 5,      # Illinois
    18: 5,      # Indiana
    26: 5,      # Michigan
    27: 5,      # Minnesota
    39: 5,      # Ohio
    55: 5,      # Wisconsin

    # Region 6 - South Central
    5: 6,       # Arkansas
    22: 6,      # Louisiana
    35: 6,      # New Mexico
    40: 6,      # Oklahoma
    48: 6,      # Texas

    # Region 7 - Central Plains
    19: 7,      # Iowa
    20: 7,      # Kansas
    29: 7,      # Missouri
    31: 7,      # Nebraska

    # Region 8 - Mountain / Northern Plains
    8: 8,       # Colorado
    30: 8,      # Montana
    38: 8,      # North Dakota
    46: 8,      # South Dakota
    49: 8,      # Utah
    56: 8,      # Wyoming

    # Region 9 - Pacific / Southwest
    4: 9,       # Arizona
    6: 9,       # California
    15: 9,      # Hawaii
    32: 9,      # Nevada

    # Region 10 - Pacific Northwest / Alaska
    2: 10,      # Alaska
    16: 10,     # Idaho
    41: 10,     # Oregon
    53: 10,     # Washington
}


REGION_NAMES = {
    1: "New England",
    2: "New York / Caribbean",
    3: "Mid-Atlantic",
    4: "Southeast",
    5: "Great Lakes",
    6: "South Central",
    7: "Central Plains",
    8: "Mountain / Northern Plains",
    9: "Pacific / Southwest",
    10: "Pacific Northwest / Alaska",
}


# ============================================================
# 3. VALIDATE CONFIGURATION AND INPUT
# ============================================================

if not PARQUET.exists():
    raise FileNotFoundError(
        f"Input Parquet file not found: {PARQUET}"
    )

if set(EPA_REGIONS.values()) != set(range(1, 11)):
    raise ValueError(
        "EPA mapping does not contain all ten regions."
    )

if set(REGION_NAMES) != set(range(1, 11)):
    raise ValueError(
        "Region names are incomplete."
    )

print("=" * 70)
print("A12.9 - EPA REGIONAL HOLDOUT FEASIBILITY AUDIT")
print("=" * 70)

print("\nInput:", PARQUET)
print("Output directory:", OUTPUT_DIR)


# ============================================================
# 4. LOAD PHYSICAL-SITE AGGREGATES
# ============================================================

print("\nReading and aggregating physical monitoring sites...")

con = duckdb.connect()

query = """
SELECT
    TRY_CAST(
        TRIM(CAST("State Code" AS VARCHAR))
        AS INTEGER
    ) AS state_code,

    TRIM(CAST("County Code" AS VARCHAR))
        AS county_code,

    TRIM(CAST("Site Num" AS VARCHAR))
        AS site_num,

    COUNT(*) AS observations

FROM read_parquet(?)

GROUP BY
    1, 2, 3

ORDER BY
    1, 2, 3
"""

try:
    sites = con.execute(
        query,
        [str(PARQUET)]
    ).fetchdf()

finally:
    con.close()


# ============================================================
# 5. VALIDATE PHYSICAL-SITE IDENTIFIERS
# ============================================================

sites["state_code"] = pd.to_numeric(
    sites["state_code"],
    errors="coerce"
).astype("Int64")

sites["observations"] = sites[
    "observations"
].astype("int64")

invalid_keys = sites[
    sites[
        ["state_code", "county_code", "site_num"]
    ].isna().any(axis=1)
]

if not invalid_keys.empty:
    print("\nWARNING: Invalid physical-site identifiers found.")
    print(invalid_keys.to_string(index=False))

    raise ValueError(
        "Cannot complete regional audit with invalid physical-site keys."
    )

if sites.duplicated(
    subset=["state_code", "county_code", "site_num"]
).any():
    raise ValueError(
        "Duplicate physical-site keys found after aggregation."
    )

print("Physical-site aggregation completed.")
print("Unique physical sites:", len(sites))


# ============================================================
# 6. ASSIGN EPA ADMINISTRATIVE REGIONS
# ============================================================

sites["epa_region"] = sites["state_code"].map(
    EPA_REGIONS
)

sites["region_name"] = sites["epa_region"].map(
    REGION_NAMES
)

# Sites not belonging to the ten mapped US EPA regions.
unmapped = sites[
    sites["epa_region"].isna()
].copy()

# Sites assigned to one of the ten US EPA regions.
mapped = sites[
    sites["epa_region"].notna()
].copy()

mapped["epa_region"] = mapped[
    "epa_region"
].astype(int)


# ============================================================
# 7. UNMAPPED SITE REPORT
# ============================================================

print("\n" + "=" * 70)
print("UNMAPPED PHYSICAL SITES")
print("=" * 70)

if unmapped.empty:
    print("No unmapped physical sites.")

else:
    print(
        unmapped.to_string(index=False)
    )


# ============================================================
# 8. REGION-LEVEL FEASIBILITY SUMMARY
# ============================================================

region_summary = (
    mapped.groupby(
        ["epa_region", "region_name"]
    )
    .agg(
        physical_sites=("site_num", "size"),
        observations=("observations", "sum"),
        states=("state_code", "nunique"),
    )
    .reset_index()
    .sort_values("epa_region")
)

# Include all ten regions, even if a region has no sites.
all_regions = pd.DataFrame({
    "epa_region": list(range(1, 11)),
    "region_name": [
        REGION_NAMES[i]
        for i in range(1, 11)
    ],
})

region_summary = all_regions.merge(
    region_summary,
    on=["epa_region", "region_name"],
    how="left"
)

for column in [
    "physical_sites",
    "observations",
    "states",
]:
    region_summary[column] = (
        region_summary[column]
        .fillna(0)
        .astype(int)
    )

total_mapped_sites = int(
    region_summary["physical_sites"].sum()
)

total_mapped_observations = int(
    region_summary["observations"].sum()
)

if total_mapped_sites > 0:
    region_summary["site_share_pct"] = (
        region_summary["physical_sites"]
        / total_mapped_sites
        * 100
    )
else:
    region_summary["site_share_pct"] = 0.0

if total_mapped_observations > 0:
    region_summary["observation_share_pct"] = (
        region_summary["observations"]
        / total_mapped_observations
        * 100
    )
else:
    region_summary["observation_share_pct"] = 0.0


print("\n" + "=" * 70)
print("REGION-LEVEL FEASIBILITY")
print("=" * 70)

print(
    region_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 9. STATE-LEVEL DISTRIBUTION WITHIN EACH REGION
# ============================================================

state_summary = (
    mapped.groupby(
        [
            "epa_region",
            "region_name",
            "state_code",
        ]
    )
    .agg(
        physical_sites=("site_num", "size"),
        observations=("observations", "sum"),
    )
    .reset_index()
)

state_summary = state_summary.sort_values(
    ["epa_region", "observations"],
    ascending=[True, False]
)

# Percentage of observations contributed by each state
# within its assigned EPA region.
state_summary["region_observation_share_pct"] = (
    state_summary["observations"]
    /
    state_summary.groupby(
        "epa_region"
    )["observations"].transform("sum")
    * 100
)

# Percentage of physical sites contributed by each state
# within its assigned EPA region.
state_summary["region_site_share_pct"] = (
    state_summary["physical_sites"]
    /
    state_summary.groupby(
        "epa_region"
    )["physical_sites"].transform("sum")
    * 100
)


print("\n" + "=" * 70)
print("STATE DISTRIBUTION WITHIN EACH REGION")
print("=" * 70)

print(
    state_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 10. LARGEST STATE CONTRIBUTION IN EACH REGION
# ============================================================

dominance = (
    state_summary.sort_values(
        [
            "epa_region",
            "region_observation_share_pct",
        ],
        ascending=[True, False]
    )
    .groupby(
        "epa_region",
        as_index=False
    )
    .head(1)
    .copy()
)

dominance = dominance[
    [
        "epa_region",
        "region_name",
        "state_code",
        "physical_sites",
        "observations",
        "region_observation_share_pct",
        "region_site_share_pct",
    ]
].sort_values("epa_region")


print("\n" + "=" * 70)
print("LARGEST STATE CONTRIBUTION IN EACH REGION")
print("=" * 70)

print(
    dominance.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 11. RECONCILIATION
# ============================================================

total_sites = len(sites)

mapped_sites = len(mapped)

unmapped_sites = len(unmapped)

total_observations = int(
    sites["observations"].sum()
)

mapped_observations = int(
    mapped["observations"].sum()
)

unmapped_observations = int(
    unmapped["observations"].sum()
)

print("\n" + "=" * 70)
print("RECONCILIATION")
print("=" * 70)

print("Total physical sites:", total_sites)
print("Mapped US physical sites:", mapped_sites)
print("Unmapped physical sites:", unmapped_sites)

print("Total observations:", total_observations)
print("Mapped observations:", mapped_observations)
print("Unmapped observations:", unmapped_observations)

print(
    "\nSite reconciliation:",
    mapped_sites + unmapped_sites == total_sites
)

print(
    "Observation reconciliation:",
    mapped_observations + unmapped_observations
    == total_observations
)

print(
    "Regional site reconciliation:",
    int(region_summary["physical_sites"].sum())
    == mapped_sites
)

print(
    "Regional observation reconciliation:",
    int(region_summary["observations"].sum())
    == mapped_observations
)


# ============================================================
# 12. VALIDATE EXPECTED MAPPING COUNTS
# ============================================================

EXPECTED_REGION_SITES = {
    1: 55,
    2: 34,
    3: 92,
    4: 143,
    5: 162,
    6: 90,
    7: 34,
    8: 102,
    9: 168,
    10: 43,
}

actual_region_sites = dict(
    zip(
        region_summary["epa_region"],
        region_summary["physical_sites"]
    )
)

print("\n" + "=" * 70)
print("REGIONAL SITE-COUNT VALIDATION")
print("=" * 70)

for region in range(1, 11):

    expected = EXPECTED_REGION_SITES[region]

    actual = int(
        actual_region_sites.get(region, 0)
    )

    status = (
        "PASS"
        if expected == actual
        else "CHECK"
    )

    print(
        f"Region {region}: "
        f"Expected={expected}, "
        f"Actual={actual}, "
        f"Status={status}"
    )


# ============================================================
# 13. SAVE OUTPUT FILES
# ============================================================

region_summary.to_csv(
    OUTPUT_DIR / "region_feasibility_summary.csv",
    index=False
)

state_summary.to_csv(
    OUTPUT_DIR / "region_state_distribution.csv",
    index=False
)

dominance.to_csv(
    OUTPUT_DIR / "region_state_dominance.csv",
    index=False
)

unmapped.to_csv(
    OUTPUT_DIR / "unmapped_sites.csv",
    index=False
)


# ============================================================
# 14. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("OUTPUT FILES")
print("=" * 70)

for filename in [
    "region_feasibility_summary.csv",
    "region_state_distribution.csv",
    "region_state_dominance.csv",
    "unmapped_sites.csv",
]:
    print(OUTPUT_DIR / filename)


print("\n" + "=" * 70)
print("A12.9 DIAGNOSTIC COMPLETED")
print("=" * 70)

print("No original dataset was modified.")
print("No spatial split was modified.")
print("No model was trained.")
print("No predictions were generated.")

print("\nNext step: assess regional holdout suitability.")
