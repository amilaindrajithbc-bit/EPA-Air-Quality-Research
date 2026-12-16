
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster


# ============================================================
# A12.6: SPATIAL BLOCK CANDIDATE ASSESSMENT
#
# Read-only diagnostic.
# No split creation or model training.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

OUTPUT_DIR = ROOT / "reports" / "spatial_modeling"

EARTH_RADIUS_KM = 6371.0088

CANDIDATE_DIAMETERS_KM = [50, 100, 150]

PHYSICAL_KEY = [
    "state_code",
    "county_code",
    "site_num",
]


def load_sites():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    con = duckdb.connect(database=":memory:")

    try:
        sql = """
            SELECT
                TRY_CAST(TRIM("State Code") AS INTEGER)
                    AS state_code,

                TRY_CAST(TRIM("County Code") AS INTEGER)
                    AS county_code,

                TRY_CAST(TRIM("Site Num") AS INTEGER)
                    AS site_num,

                MIN(TRY_CAST(TRIM("Latitude") AS DOUBLE))
                    AS latitude,

                MIN(TRY_CAST(TRIM("Longitude") AS DOUBLE))
                    AS longitude,

                COUNT(DISTINCT (
                    TRY_CAST(TRIM("Latitude") AS DOUBLE),
                    TRY_CAST(TRIM("Longitude") AS DOUBLE)
                )) AS coordinate_pair_count

            FROM read_parquet(?)

            GROUP BY 1, 2, 3

            ORDER BY 1, 2, 3
        """

        sites = con.execute(
            sql,
            [str(INPUT_FILE)]
        ).df()

    finally:
        con.close()

    if sites[PHYSICAL_KEY].isna().any().any():
        raise ValueError("Missing physical-site identifiers")

    if sites[["latitude", "longitude"]].isna().any().any():
        raise ValueError("Missing coordinates")

    if (sites["coordinate_pair_count"] != 1).any():
        raise ValueError("Inconsistent coordinates")

    if not sites["latitude"].between(-90, 90).all():
        raise ValueError("Invalid latitude")

    if not sites["longitude"].between(-180, 180).all():
        raise ValueError("Invalid longitude")

    return sites.drop(columns="coordinate_pair_count")


def unit_sphere_coordinates(sites):
    lat = np.radians(sites["latitude"].to_numpy())
    lon = np.radians(sites["longitude"].to_numpy())

    return np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])


def km_to_chord(distance_km):
    arc_radians = distance_km / EARTH_RADIUS_KM
    return 2 * np.sin(arc_radians / 2)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("A12.6 SPATIAL BLOCK CANDIDATE ASSESSMENT")
    print("=" * 72)

    sites = load_sites()

    print(f"\nValidated physical sites: {len(sites):,}")

    xyz = unit_sphere_coordinates(sites)

    # Euclidean chord distances on the unit sphere.
    # This is monotonic with spherical great-circle distance.
    print("\nCalculating pairwise geographic distances...")

    condensed_distances = pdist(xyz, metric="euclidean")

    print("Constructing complete-linkage hierarchy...")

    hierarchy = linkage(
        condensed_distances,
        method="complete",
    )

    summary_rows = []
    state_rows = []
    cluster_outputs = {}

    for diameter_km in CANDIDATE_DIAMETERS_KM:

        print("\n" + "=" * 65)
        print(f"CANDIDATE MAXIMUM DIAMETER: {diameter_km} KM")
        print("=" * 65)

        threshold = km_to_chord(diameter_km)

        labels = fcluster(
            hierarchy,
            t=threshold,
            criterion="distance",
        )

        result = sites.copy()
        result["cluster_id"] = labels

        cluster_sizes = (
            result.groupby("cluster_id")
            .size()
            .sort_values(ascending=False)
        )

        number_clusters = len(cluster_sizes)
        singleton_count = int((cluster_sizes == 1).sum())

        largest_cluster = int(cluster_sizes.max())

        median_cluster = float(cluster_sizes.median())

        largest_percentage = (
            largest_cluster / len(result) * 100
        )

        print(f"Number of clusters: {number_clusters}")
        print(f"Singleton clusters: {singleton_count}")
        print(f"Smallest cluster: {cluster_sizes.min()}")
        print(f"Median cluster size: {median_cluster:.1f}")
        print(f"Largest cluster: {largest_cluster}")
        print(
            f"Largest cluster share: "
            f"{largest_percentage:.2f}%"
        )

        # ----------------------------------------------------
        # Cluster state composition
        # ----------------------------------------------------

        state_counts = (
            result.groupby(["cluster_id", "state_code"])
            .size()
            .reset_index(name="sites")
        )

        clusters_with_multiple_states = (
            state_counts.groupby("cluster_id")
            .size()
        )

        multi_state_count = int(
            (clusters_with_multiple_states > 1).sum()
        )

        print(
            "Clusters containing multiple states:",
            multi_state_count,
        )

        # ----------------------------------------------------
        # Alaska and Puerto Rico cluster membership
        # ----------------------------------------------------

        for region_code, region_name in [
            (2, "Alaska"),
            (72, "Puerto Rico"),
        ]:

            region = result[
                result["state_code"] == region_code
            ]

            if region.empty:
                print(f"{region_name}: no sites found")
                continue

            region_clusters = sorted(
                region["cluster_id"].unique().tolist()
            )

            print(
                f"{region_name}: "
                f"{len(region)} sites in "
                f"{len(region_clusters)} clusters"
            )

            for cluster_id in region_clusters:
                cluster_states = sorted(
                    result.loc[
                        result["cluster_id"] == cluster_id,
                        "state_code",
                    ].unique().tolist()
                )

                print(
                    f"  Cluster {cluster_id}: "
                    f"states {cluster_states}"
                )

        summary_rows.append({
            "diameter_km": diameter_km,
            "number_clusters": number_clusters,
            "singleton_clusters": singleton_count,
            "minimum_cluster_size": int(cluster_sizes.min()),
            "median_cluster_size": median_cluster,
            "maximum_cluster_size": largest_cluster,
            "largest_cluster_percentage": largest_percentage,
            "multi_state_clusters": multi_state_count,
        })

        state_counts["diameter_km"] = diameter_km
        state_rows.append(state_counts)

        result["candidate_diameter_km"] = diameter_km
        cluster_outputs[diameter_km] = result

    # --------------------------------------------------------
    # Save diagnostic outputs
    # --------------------------------------------------------

    summary_df = pd.DataFrame(summary_rows)

    state_df = pd.concat(
        state_rows,
        ignore_index=True,
    )

    summary_file = (
        OUTPUT_DIR / "spatial_block_candidate_summary.csv"
    )

    state_file = (
        OUTPUT_DIR / "spatial_block_candidate_state_composition.csv"
    )

    summary_df.to_csv(summary_file, index=False)
    state_df.to_csv(state_file, index=False)

    for diameter, result in cluster_outputs.items():

        output_file = (
            OUTPUT_DIR
            / f"spatial_block_candidates_{diameter}km.csv"
        )

        result.to_csv(output_file, index=False)

    print("\n" + "=" * 72)
    print("CANDIDATE COMPARISON")
    print("=" * 72)

    print(summary_df.to_string(index=False))

    print("\nOUTPUT FILES")
    print(summary_file)
    print(state_file)

    for diameter in CANDIDATE_DIAMETERS_KM:
        print(
            OUTPUT_DIR
            / f"spatial_block_candidates_{diameter}km.csv"
        )

    print("\nA12.6 DIAGNOSTIC COMPLETE")
    print("No datasets, splits or models were modified.")


if __name__ == "__main__":
    main()
