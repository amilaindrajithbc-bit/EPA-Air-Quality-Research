
from pathlib import Path

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "spatial_region_folds"
    / "epa_region_observations_2024.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "a12_15_hgb_sample_audit"
)

SAMPLE_SIZE = 300_000
RANDOM_STATE = 42

THRESHOLDS = [35, 100, 500, 1000]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    con = duckdb.connect()

    results = []

    print("=" * 78)
    print("A12.15 - DETERMINISTIC REGIONAL HGB SAMPLE AUDIT")
    print("=" * 78)

    print("Sample size:", SAMPLE_SIZE)
    print("Random state:", RANDOM_STATE)
    print("Sampling method: pandas DataFrame.sample")
    print("Dataset:", DATA_PATH)

    for held_out_region in range(1, 11):

        print()
        print("-" * 78)
        print(f"HELD-OUT REGION {held_out_region}")
        print("-" * 78)

        query = """
            SELECT target_pm25
            FROM read_parquet(?)
            WHERE epa_region <> ?
        """

        training = con.execute(
            query,
            [str(DATA_PATH), held_out_region]
        ).fetchdf()

        training_count = len(training)

        if training_count <= SAMPLE_SIZE:
            sample = training
        else:
            sample = training.sample(
                n=SAMPLE_SIZE,
                random_state=RANDOM_STATE
            )

        row = {
            "held_out_region": held_out_region,
            "training_observations": training_count,
            "sample_observations": len(sample),
        }

        for threshold in THRESHOLDS:

            training_count_above = int(
                (training["target_pm25"] > threshold).sum()
            )

            sample_count_above = int(
                (sample["target_pm25"] > threshold).sum()
            )

            expected_count = (
                SAMPLE_SIZE * training_count_above / training_count
            )

            row[f"training_above_{threshold}"] = training_count_above

            row[f"sample_above_{threshold}"] = sample_count_above

            row[f"expected_above_{threshold}"] = round(
                expected_count, 3
            )

        results.append(row)

        print("Training observations:", training_count)
        print("Actual sample observations:", len(sample))

        for threshold in THRESHOLDS:

            print(
                f"Above {threshold}: "
                f"training={row[f'training_above_{threshold}']:,}, "
                f"sample={row[f'sample_above_{threshold}']:,}, "
                f"expected={row[f'expected_above_{threshold}']}"
            )

        del training
        del sample

    con.close()

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "regional_hgb_sample_audit.csv"
    )

    result_df.to_csv(output_file, index=False)

    print()
    print("=" * 78)
    print("FINAL DETERMINISTIC SAMPLE SUMMARY")
    print("=" * 78)

    display_columns = [
        "held_out_region",
        "sample_observations",
        "sample_above_100",
        "sample_above_500",
        "sample_above_1000",
    ]

    print(
        result_df[display_columns].to_string(index=False)
    )

    print()
    print("Output:", output_file)
    print()
    print("No models were trained.")
    print("No source or regional datasets were modified.")
    print("A12.15 Step 6 completed.")


if __name__ == "__main__":
    main()
