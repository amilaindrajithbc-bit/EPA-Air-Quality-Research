
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans


# ============================================================
# A12.7: SPHERICAL SPATIAL REGION ASSESSMENT
#
# Read-only diagnostic.
# No train/test split or model training.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed" / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

OUTPUT_DIR = ROOT / "reports" / "spatial_modeling"

EARTH_RADIUS_KM = 6371.0088

RANDOM_STATE = 42

CANDIDATE_REGIONS = [5, 6, 8]

PHYSICAL_KEY = ["state_code", "county_code", "site_num"]


# ============================================================
# LOAD AND VALIDATE PHYSICAL SITES
# ============================================================

def load_sites():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    con = duckdb.connect(database=":memory:")

    try:
        query = """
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
            query,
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


# ============================================================
# GEOGRAPHIC COORDINATES
# ============================================================

def unit_sphere_coordinates(sites):
    lat = np.radians(sites["latitude"].to_numpy())
    lon = np.radians(sites["longitude"].to_numpy())

    return np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])


def chord_to_km(chord):
    chord = np.clip(chord, 0.0, 2.0)
    arc = 2 * np.arcsin(chord / 2)

    return arc * EARTH_RADIUS_KM


# ============================================================
# SPHERICAL K-MEANS
# ============================================================

def spherical_kmeans(xyz, n_clusters):
    """
    Initialise using sklearn KMeans on unit-sphere coordinates,
    then refine using cosine similarity and normalised centroids.

    This performs spherical K-means refinement.
    """

    initial = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=20,
        max_iter=300,
    )

    initial.fit(xyz)

    centers = initial.cluster_centers_

    norms = np.linalg.norm(centers, axis=1)

    if np.any(norms == 0):
        raise ValueError("Zero-length initial cluster centre")

    centers = centers / norms[:, None]

    labels = None

    for iteration in range(300):

        similarities = xyz @ centers.T
        new_labels = np.argmax(similarities, axis=1)

        if len(np.unique(new_labels)) != n_clusters:
            raise ValueError(
                "Empty region encountered during spherical refinement"
            )

        new_centers = []

        for cluster_id in range(n_clusters):

            members = xyz[new_labels == cluster_id]

            centre = members.mean(axis=0)
            norm = np.linalg.norm(centre)

            if norm == 0:
                raise ValueError(
                    f"Invalid centre for cluster {cluster_id}"
                )

            new_centers.append(centre / norm)

        new_centers = np.asarray(new_centers)

        if labels is not None and np.array_equal(
            labels, new_labels
        ):
            labels = new_labels
            centers = new_centers
            break

        labels = new_labels
        centers = new_centers

    return labels, centers


# ============================================================
# REGION DIAGNOSTICS
# ============================================================

def region_diameter_km(xyz):
    if len(xyz) <= 1:
        return 0.0

    distances = pdist(xyz, metric="euclidean")

    return float(chord_to_km(distances.max()))


def assess_regions(sites, xyz, labels, n_clusters):

    result = sites.copy()
    result["region_id"] = labels + 1

    region_rows = []

    for region_id, group in result.groupby("region_id"):

        indices = group.index.to_numpy()

        region_xyz = xyz[indices]

        states = sorted(
            group["state_code"].unique().tolist()
        )

        state_counts = (
            group.groupby("state_code")
            .size()
            .sort_values(ascending=False)
        )

        dominant_state = int(state_counts.index[0])

        region_rows.append({
            "region_id": int(region_id),
            "physical_sites": len(group),
            "number_of_states": len(states),
            "dominant_state": dominant_state,
            "dominant_state_sites": int(state_counts.iloc[0]),
            "geographic_diameter_km": region_diameter_km(
                region_xyz
            ),
            "minimum_latitude": group["latitude"].min(),
            "maximum_latitude": group["latitude"].max(),
            "minimum_longitude": group["longitude"].min(),
            "maximum_longitude": group["longitude"].max(),
            "states": ",".join(map(str, states)),
        })

    region_df = pd.DataFrame(region_rows)

    state_df = (
        result.groupby(["region_id", "state_code"])
        .size()
        .reset_index(name="physical_sites")
    )

    sizes = region_df["physical_sites"]

    summary = {
        "requested_regions": n_clusters,
        "actual_regions": len(region_df),
        "minimum_region_sites": int(sizes.min()),
        "median_region_sites": float(sizes.median()),
        "maximum_region_sites": int(sizes.max()),
        "largest_region_percentage": (
            float(sizes.max()) / len(result) * 100
        ),
        "multi_state_regions": int(
            (region_df["number_of_states"] > 1).sum()
        ),
        "maximum_region_diameter_km": float(
            region_df["geographic_diameter_km"].max()
        ),
    }

    return result, region_df, state_df, summary


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("A12.7 SPHERICAL SPATIAL REGION ASSESSMENT")
    print("=" * 72)

    sites = load_sites()

    print(f"\nValidated physical sites: {len(sites):,}")

    xyz = unit_sphere_coordinates(sites)

    summary_rows = []
    all_region_rows = []
    all_state_rows = []

    for n_clusters in CANDIDATE_REGIONS:

        print("\n" + "=" * 65)
        print(f"SPHERICAL K-MEANS: {n_clusters} REGIONS")
        print("=" * 65)

        labels, centers = spherical_kmeans(
            xyz,
            n_clusters,
        )

        result, region_df, state_df, summary = (
            assess_regions(
                sites,
                xyz,
                labels,
                n_clusters,
            )
        )

        summary_rows.append(summary)

        region_df["requested_regions"] = n_clusters
        state_df["requested_regions"] = n_clusters

        all_region_rows.append(region_df)
        all_state_rows.append(state_df)

        print("\nREGION SIZES AND GEOGRAPHIC DIAMETERS")

        print(
            region_df[[
                "region_id",
                "physical_sites",
                "number_of_states",
                "dominant_state",
                "geographic_diameter_km",
                "states",
            ]].to_string(index=False)
        )

        print("\nSUMMARY")

        for key, value in summary.items():
            print(f"{key}: {value}")

        # Alaska and Puerto Rico assignments
        for state_code, name in [
            (2, "Alaska"),
            (72, "Puerto Rico"),
        ]:

            subset = result[
                result["state_code"] == state_code
            ]

            if subset.empty:
                print(f"{name}: no sites")
            else:
                print(
                    f"{name}: regions "
                    f"{sorted(subset['region_id'].unique().tolist())}"
                )

        assignment_file = (
            OUTPUT_DIR
            / f"spherical_regions_{n_clusters}.csv"
        )

        result.to_csv(assignment_file, index=False)

        print("\nAssignment file:")
        print(assignment_file)

    # --------------------------------------------------------
    # SAVE COMBINED RESULTS
    # --------------------------------------------------------

    summary_df = pd.DataFrame(summary_rows)

    regions_df = pd.concat(
        all_region_rows,
        ignore_index=True,
    )

    states_df = pd.concat(
        all_state_rows,
        ignore_index=True,
    )

    summary_file = (
        OUTPUT_DIR / "spherical_region_candidate_summary.csv"
    )

    regions_file = (
        OUTPUT_DIR / "spherical_region_details.csv"
    )

    states_file = (
        OUTPUT_DIR / "spherical_region_state_composition.csv"
    )

    summary_df.to_csv(summary_file, index=False)
    regions_df.to_csv(regions_file, index=False)
    states_df.to_csv(states_file, index=False)

    print("\n" + "=" * 72)
    print("FINAL CANDIDATE COMPARISON")
    print("=" * 72)

    print(summary_df.to_string(index=False))

    print("\nOUTPUT FILES")
    print(summary_file)
    print(regions_file)
    print(states_file)

    print("\nA12.7 DIAGNOSTIC COMPLETE")
    print("No original datasets, splits or models were modified.")


if __name__ == "__main__":
    main()
