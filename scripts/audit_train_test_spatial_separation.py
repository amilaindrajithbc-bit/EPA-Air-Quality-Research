
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ============================================================
# A12: TRAIN-TEST GEOGRAPHICAL SEPARATION AUDIT
# Read-only diagnostic. Does not modify existing experiments.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    ROOT / "data/processed/spatial_dataset/spatial_train_2024.parquet"
)

TEST_FILE = (
    ROOT / "data/processed/spatial_dataset/spatial_test_2024.parquet"
)

OUTPUT_DIR = ROOT / "reports/spatial_modeling"

EARTH_RADIUS_KM = 6371.0088

PHYSICAL_KEY = ["state_key", "county_key", "site_key"]


def load_sites(con, path):
    if not path.exists():
        raise FileNotFoundError(path)

    query = """
        SELECT
            state_key,
            county_key,
            site_key,
            MIN(latitude) AS latitude,
            MIN(longitude) AS longitude,
            COUNT(DISTINCT (latitude, longitude)) AS coordinate_pairs
        FROM read_parquet(?)
        GROUP BY state_key, county_key, site_key
        ORDER BY state_key, county_key, site_key
    """

    sites = con.execute(query, [str(path)]).df()

    if sites[PHYSICAL_KEY].isna().any().any():
        raise ValueError(f"Missing physical-site identifiers: {path}")

    if sites[["latitude", "longitude"]].isna().any().any():
        raise ValueError(f"Missing site coordinates: {path}")

    if (sites["coordinate_pairs"] != 1).any():
        raise ValueError(f"Inconsistent site coordinates: {path}")

    if not sites["latitude"].between(-90, 90).all():
        raise ValueError(f"Invalid latitude: {path}")

    if not sites["longitude"].between(-180, 180).all():
        raise ValueError(f"Invalid longitude: {path}")

    return sites.drop(columns="coordinate_pairs")


def to_unit_sphere(sites):
    lat = np.radians(sites["latitude"].to_numpy())
    lon = np.radians(sites["longitude"].to_numpy())

    return np.column_stack((
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ))


def chord_to_km(chord):
    chord = np.clip(chord, 0.0, 2.0)
    arc_radians = 2 * np.arcsin(chord / 2)

    return arc_radians * EARTH_RADIUS_KM


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")

    try:
        print("=" * 72)
        print("A12 TRAIN-TEST GEOGRAPHICAL SEPARATION AUDIT")
        print("=" * 72)

        train = load_sites(con, TRAIN_FILE)
        test = load_sites(con, TEST_FILE)

        print(f"\nTraining physical sites: {len(train):,}")
        print(f"Test physical sites: {len(test):,}")

        # ----------------------------------------------------
        # 1. Verify physical-site separation
        # ----------------------------------------------------

        overlap = train.merge(
            test,
            on=PHYSICAL_KEY,
            how="inner",
            validate="one_to_one",
        )

        print(f"Physical sites in both partitions: {len(overlap):,}")

        if len(overlap) > 0:
            raise ValueError(
                "Physical-site overlap detected. "
                "Stopping distance audit."
            )

        # ----------------------------------------------------
        # 2. Calculate nearest training site for each test site
        # ----------------------------------------------------

        train_xyz = to_unit_sphere(train)
        test_xyz = to_unit_sphere(test)

        tree = cKDTree(train_xyz)

        chord_distances, indices = tree.query(
            test_xyz,
            k=1,
        )

        distances = chord_to_km(chord_distances)

        nearest_train = train.iloc[indices].reset_index(drop=True)

        results = test.reset_index(drop=True).copy()

        results["nearest_train_state_key"] = nearest_train["state_key"]
        results["nearest_train_county_key"] = nearest_train["county_key"]
        results["nearest_train_site_key"] = nearest_train["site_key"]

        results["nearest_training_site_km"] = distances

        # ----------------------------------------------------
        # 3. Distance summary
        # ----------------------------------------------------

        percentiles = [0, 10, 25, 50, 75, 90, 95, 99, 100]

        summary = {
            f"p{p}": float(np.percentile(distances, p))
            for p in percentiles
        }

        print("\nNEAREST TRAINING-SITE DISTANCE (KM)")

        for key, value in summary.items():
            print(f"{key}: {value:.6f}")

        # ----------------------------------------------------
        # 4. Distance thresholds
        # ----------------------------------------------------

        print("\nTEST SITES WITHIN DISTANCE THRESHOLDS")

        threshold_rows = []

        for threshold in [10, 25, 50, 100]:
            count = int(np.sum(distances <= threshold))
            percentage = count / len(distances) * 100

            threshold_rows.append({
                "threshold_km": threshold,
                "test_sites": count,
                "percentage": percentage,
            })

            print(
                f"Within {threshold:>3} km: "
                f"{count:>4} / {len(distances)} "
                f"({percentage:.2f}%)"
            )

        # ----------------------------------------------------
        # 5. State-level distance summary
        # ----------------------------------------------------

        results["distance_band"] = pd.cut(
            results["nearest_training_site_km"],
            bins=[-np.inf, 10, 25, 50, 100, np.inf],
            labels=[
                "<=10 km",
                "10-25 km",
                "25-50 km",
                "50-100 km",
                ">100 km",
            ],
        )

        state_summary = (
            results.groupby("state_key", observed=True)
            .agg(
                test_sites=("site_key", "size"),
                median_distance_km=(
                    "nearest_training_site_km", "median"
                ),
                minimum_distance_km=(
                    "nearest_training_site_km", "min"
                ),
                maximum_distance_km=(
                    "nearest_training_site_km", "max"
                ),
            )
            .reset_index()
            .sort_values("test_sites", ascending=False)
        )

        print("\nSTATE-LEVEL DISTANCE SUMMARY")
        print(state_summary.to_string(index=False))

        # ----------------------------------------------------
        # 6. Save diagnostic outputs
        # ----------------------------------------------------

        detail_file = (
            OUTPUT_DIR / "train_test_nearest_site_distances.csv"
        )

        state_file = (
            OUTPUT_DIR / "train_test_distance_by_state.csv"
        )

        threshold_file = (
            OUTPUT_DIR / "train_test_distance_thresholds.csv"
        )

        report_file = (
            OUTPUT_DIR / "train_test_spatial_separation_report.txt"
        )

        results.to_csv(detail_file, index=False)
        state_summary.to_csv(state_file, index=False)

        pd.DataFrame(threshold_rows).to_csv(
            threshold_file,
            index=False,
        )

        report_lines = [
            "A12 TRAIN-TEST GEOGRAPHICAL SEPARATION AUDIT",
            "=" * 60,
            f"Training physical sites: {len(train)}",
            f"Test physical sites: {len(test)}",
            f"Physical-site overlap: {len(overlap)}",
            "",
            "NEAREST TRAINING-SITE DISTANCE (KM)",
        ]

        report_lines.extend(
            f"{key}: {value:.9f}"
            for key, value in summary.items()
        )

        report_lines.extend([
            "",
            "DISTANCE THRESHOLDS",
        ])

        report_lines.extend(
            f"Within {row['threshold_km']} km: "
            f"{row['test_sites']} sites "
            f"({row['percentage']:.4f}%)"
            for row in threshold_rows
        )

        report_lines.extend([
            "",
            "Distance method: spherical great-circle",
            "Nearest-neighbour method: 3D unit-sphere KD-tree",
            f"Earth radius: {EARTH_RADIUS_KM} km",
            "Physical-site identity: state_key, county_key, site_key",
            "No model training or original split modification performed.",
        ])

        report_file.write_text(
            "\n".join(report_lines),
            encoding="utf-8",
        )

        print("\nOUTPUT FILES")
        print(detail_file)
        print(state_file)
        print(threshold_file)
        print(report_file)

        print("\nA12 GEOGRAPHICAL SEPARATION AUDIT COMPLETE")

    finally:
        con.close()


if __name__ == "__main__":
    main()
