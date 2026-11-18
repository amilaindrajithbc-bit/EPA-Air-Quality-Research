
from pathlib import Path
import pandas as pd

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

DATASETS = [
    "hourly_88101_2024.csv",
    "hourly_88101_2025.csv",
]

CHUNK_SIZE = 250_000


# ==================================================
# 2. AUDIT ONE DATASET
# ==================================================

def audit_dataset(csv_path):

    print("\n" + "=" * 60)
    print(f"Starting audit: {csv_path.name}")
    print("=" * 60)

    if not csv_path.exists():
        print(f"ERROR: Dataset not found: {csv_path}")
        return

    print(
        f"File size: "
        f"{csv_path.stat().st_size / (1024 ** 3):.2f} GB"
    )

    # Initialise counters
    total_rows = 0
    missing_measurements = 0
    negative_count = 0
    measurement_count = 0
    measurement_sum = 0.0
    measurement_min = float("inf")
    measurement_max = float("-inf")

    print("\nReading dataset in chunks...\n")

    try:
        for chunk_number, chunk in enumerate(
            pd.read_csv(
                csv_path,
                chunksize=CHUNK_SIZE,
                dtype={"Qualifier": "string"},
                low_memory=False
            ),
            start=1
        ):

            # Count all rows
            total_rows += len(chunk)

            # Get measurement values
            values = chunk["Sample Measurement"]

            # Count missing measurements
            missing_measurements += int(values.isna().sum())

            # Count negative measurements
            negative_count += int((values < 0).sum())

            # Calculate statistics from non-missing values
            valid = values.dropna()

            if not valid.empty:
                measurement_min = min(
                    measurement_min,
                    float(valid.min())
                )

                measurement_max = max(
                    measurement_max,
                    float(valid.max())
                )

                measurement_sum += float(valid.sum())
                measurement_count += len(valid)

            # Display progress
            print(
                f"Chunk {chunk_number}: "
                f"{len(chunk):,} rows | "
                f"Total processed: {total_rows:,}"
            )

    except (OSError, ValueError, KeyError) as error:
        print(f"\nERROR while processing {csv_path.name}: {error}")
        print(
            "Check the CSV filename, column names, "
            "file integrity and available disk space."
        )
        return

    # ==================================================
    # 3. DISPLAY FINAL RESULTS
    # ==================================================

    print("\n" + "=" * 60)
    print(f"AUDIT RESULTS: {csv_path.name}")
    print("=" * 60)

    print(f"Total records: {total_rows:,}")
    print(f"Missing measurements: {missing_measurements:,}")
    print(f"Negative measurements: {negative_count:,}")
    print(f"Valid measurements: {measurement_count:,}")

    if measurement_count > 0:
        print(f"Minimum measurement: {measurement_min}")
        print(f"Maximum measurement: {measurement_max}")

        mean_value = measurement_sum / measurement_count
        print(f"Mean measurement: {mean_value:.6f}")
    else:
        print("No valid measurements available.")

    print("\nDataset audit completed.")


# ==================================================
# 4. MAIN PROGRAM
# ==================================================

def main():

    print("EPA PM2.5 DATA QUALITY AUDIT")
    print(f"Raw data directory: {RAW_DIR}")

    if not RAW_DIR.exists():
        print(f"ERROR: Raw data folder not found: {RAW_DIR}")
        return

    for filename in DATASETS:
        csv_path = RAW_DIR / filename
        audit_dataset(csv_path)

    print("\nAll requested dataset audits have finished.")


if __name__ == "__main__":
    main()
