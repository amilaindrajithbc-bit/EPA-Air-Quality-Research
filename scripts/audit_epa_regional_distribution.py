
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# A12.8: EPA REGIONAL DISTRIBUTION AUDIT
#
# Read-only analysis of 2024 method-filtered EPA data.
# No split creation, dataset modification or model training.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed" / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

OUTPUT_DIR = ROOT / "reports" / "spatial_modeling"


# EPA region assignments using state FIPS-style codes.
# Unrecognised codes remain unassigned.

EPA_REGIONS = {
    1: {
        9, 23, 25, 33, 44, 50
    },
    2: {
        34, 36, 72, 78
    },
    3: {
        10, 11, 24, 42, 51, 54
    },
    4: {
        1, 12, 13, 21, 28, 37, 45, 47
    },
    5: {
        17, 18, 26, 27, 39, 55
    },
    6: {
        5, 22, 35, 40, 48
    },
    7: {
        19, 20, 29, 31
    },
    8: {
        8, 30, 38, 46, 49, 56
    },
    9: {
        4, 6, 15, 32
    },
    10: {
        2, 16, 41, 53
    },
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


def get_region(state_code):
    for region, codes in EPA_REGIONS.items():
        if state_code in codes:
            return region

    return None


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")

    try:
        print("=" * 72)
        print("A12.8 EPA REGIONAL DISTRIBUTION AUDIT")
        print("=" * 72)

        # ----------------------------------------------------
        # 1. Aggregate observations and physical sites by state
        # ----------------------------------------------------

        query = """
            SELECT
                TRY_CAST(TRIM("State Code") AS INTEGER)
                    AS state_code,

                COUNT(*) AS observations,

                COUNT(DISTINCT (
                    TRY_CAST(TRIM("State Code") AS INTEGER),
                    TRY_CAST(TRIM("County Code") AS INTEGER),
                    TRY_CAST(TRIM("Site Num") AS INTEGER)
                )) AS physical_sites

            FROM read_parquet(?)

            GROUP BY 1

            ORDER BY 1
        """

        state_df = con.execute(
            query,
            [str(INPUT_FILE)]
        ).df()

        if state_df["state_code"].isna().any():
            raise ValueError(
                "Missing or invalid state codes detected"
            )

        state_df["state_code"] = (
            state_df["state_code"].astype(int)
        )

        state_df["epa_region"] = (
            state_df["state_code"].map(get_region)
        )

        state_df["region_name"] = (
            state_df["epa_region"].map(REGION_NAMES)
        )

        # ----------------------------------------------------
        # 2. Validate site coordinates
        # ----------------------------------------------------

        coordinate_query = """
            SELECT
                TRY_CAST(TRIM("State Code") AS INTEGER)
                    AS state_code,

                TRY_CAST(TRIM("County Code") AS INTEGER)
                    AS county_code,

                TRY_CAST(TRIM("Site Num") AS INTEGER)
                    AS site_num,

                COUNT(DISTINCT (
                    TRY_CAST(TRIM("Latitude") AS DOUBLE),
                    TRY_CAST(TRIM("Longitude") AS DOUBLE)
                )) AS coordinate_pairs

            FROM read_parquet(?)

            GROUP BY 1, 2, 3

            HAVING COUNT(DISTINCT (
                TRY_CAST(TRIM("Latitude") AS DOUBLE),
                TRY_CAST(TRIM("Longitude") AS DOUBLE)
            )) <> 1
        """

        inconsistent = con.execute(
            coordinate_query,
            [str(INPUT_FILE)]
        ).df()

        print("\nCOORDINATE VALIDATION")
        print("Sites with inconsistent coordinate pairs:",
              len(inconsistent))

        # ----------------------------------------------------
        # 3. Unmapped state codes
        # ----------------------------------------------------

        unmapped = state_df[
            state_df["epa_region"].isna()
        ].copy()

        print("\nUNMAPPED STATE CODES")

        if unmapped.empty:
            print("None")
        else:
            print(unmapped.to_string(index=False))

        # ----------------------------------------------------
        # 4. State-level results
        # ----------------------------------------------------

        print("\nSTATE-LEVEL DISTRIBUTION")

        print(
            state_df.to_string(index=False)
        )

        # ----------------------------------------------------
        # 5. EPA regional summary
        # ----------------------------------------------------

        mapped = state_df[
            state_df["epa_region"].notna()
        ].copy()

        mapped["epa_region"] = (
            mapped["epa_region"].astype(int)
        )

        region_df = (
            mapped.groupby(
                ["epa_region", "region_name"]
            )
            .agg(
                observations=("observations", "sum"),
                physical_sites=("physical_sites", "sum"),
                represented_states=("state_code", "nunique"),
            )
            .reset_index()
            .sort_values("epa_region")
        )

        region_df["observation_percentage"] = (
            region_df["observations"]
            / mapped["observations"].sum()
            * 100
        )

        region_df["site_percentage"] = (
            region_df["physical_sites"]
            / mapped["physical_sites"].sum()
            * 100
        )

        print("\nEPA REGIONAL SUMMARY")

        print(
            region_df.to_string(index=False)
        )

        # ----------------------------------------------------
        # 6. Remote geographical areas
        # ----------------------------------------------------

        print("\nREMOTE GEOGRAPHICAL AREAS")

        remote_codes = {
            2: "Alaska",
            15: "Hawaii",
            72: "Puerto Rico",
            78: "U.S. Virgin Islands",
        }

        for code, name in remote_codes.items():

            rows = state_df[
                state_df["state_code"] == code
            ]

            if rows.empty:
                print(f"{name}: no observations")
            else:
                row = rows.iloc[0]

                print(
                    f"{name}: "
                    f"region={row['epa_region']}, "
                    f"sites={row['physical_sites']}, "
                    f"observations={row['observations']:,}"
                )

        # ----------------------------------------------------
        # 7. Totals and reconciliation
        # ----------------------------------------------------

        total_observations = int(
            state_df["observations"].sum()
        )

        total_sites = int(
            state_df["physical_sites"].sum()
        )

        mapped_observations = int(
            mapped["observations"].sum()
        )

        mapped_sites = int(
            mapped["physical_sites"].sum()
        )

        unmapped_observations = int(
            unmapped["observations"].sum()
        )

        unmapped_sites = int(
            unmapped["physical_sites"].sum()
        )

        print("\nRECONCILIATION")

        print("Total observations:", total_observations)
        print("Mapped observations:", mapped_observations)
        print("Unmapped observations:", unmapped_observations)

        print("Total physical sites:", total_sites)
        print("Mapped physical sites:", mapped_sites)
        print("Unmapped physical sites:", unmapped_sites)

        # ----------------------------------------------------
        # 8. Save outputs
        # ----------------------------------------------------

        state_file = (
            OUTPUT_DIR / "epa_region_state_distribution.csv"
        )

        region_file = (
            OUTPUT_DIR / "epa_region_summary_2024.csv"
        )

        unmapped_file = (
            OUTPUT_DIR / "epa_region_unmapped_codes.csv"
        )

        coordinate_file = (
            OUTPUT_DIR / "epa_region_coordinate_exceptions.csv"
        )

        report_file = (
            OUTPUT_DIR / "epa_regional_feasibility_report.txt"
        )

        state_df.to_csv(state_file, index=False)
        region_df.to_csv(region_file, index=False)
        unmapped.to_csv(unmapped_file, index=False)
        inconsistent.to_csv(coordinate_file, index=False)

        report_lines = [
            "A12.8 EPA REGIONAL DISTRIBUTION AUDIT",
            "=" * 60,
            f"Total observations: {total_observations}",
            f"Total physical sites: {total_sites}",
            f"Mapped observations: {mapped_observations}",
            f"Unmapped observations: {unmapped_observations}",
            f"Mapped physical sites: {mapped_sites}",
            f"Unmapped physical sites: {unmapped_sites}",
            (
                "Sites with inconsistent coordinate pairs: "
                f"{len(inconsistent)}"
            ),
            "",
            "EPA REGIONAL SUMMARY",
            region_df.to_string(index=False),
            "",
            "UNMAPPED STATE CODES",
            unmapped.to_string(index=False),
            "",
            "Regional assignment source:",
            "EPA Regional and Geographic Offices",
            "https://www.epa.gov/aboutepa/regional-and-geographic-offices",
            "",
            "This is an administrative regional audit.",
            "It does not establish geographical contiguity.",
            "No model or original split was modified.",
        ]

        report_file.write_text(
            "\n".join(report_lines),
            encoding="utf-8",
        )

        print("\nOUTPUT FILES")

        for path in [
            state_file,
            region_file,
            unmapped_file,
            coordinate_file,
            report_file,
        ]:
            print(path)

        print("\nA12.8 AUDIT COMPLETE")

    finally:
        con.close()


if __name__ == "__main__":
    main()
