
from pathlib import Path
import pandas as pd

# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

DATASETS = [
    ("hourly_88101_2024.csv", "2024"),
    ("hourly_88101_2025.csv", "2025"),
]

CHUNK_SIZE = 250_000


# ==========================================
# 2. CONVERT ONE CSV FILE
# ==========================================

def convert_dataset(filename, year):

    csv_path = RAW_DIR / filename
    output_folder = OUTPUT_DIR / f"parquet_{year}"

    print("\n" + "=" * 60)
    print(f"Converting dataset: {year}")
    print("=" * 60)

    if not csv_path.exists():
        print(f"ERROR: CSV file not found: {csv_path}")
        return False

    output_folder.mkdir(parents=True, exist_ok=True)

    # Avoid mixing new and previous conversion results.
    existing_parts = list(output_folder.glob("part-*.parquet"))

    if existing_parts:
        print(f"ERROR: Existing Parquet files found in {output_folder}")
        print("Do not delete them automatically.")
        print("Check the folder before running this conversion again.")
        return False

    total_rows = 0
    part_number = 0

    try:
        chunks = pd.read_csv(
            csv_path,
            chunksize=CHUNK_SIZE,
            dtype="string",
            low_memory=False
        )

        for chunk in chunks:

            output_file = (
                output_folder / f"part-{part_number:05d}.parquet"
            )

            chunk.to_parquet(
                output_file,
                engine="pyarrow",
                index=False,
                compression="zstd"
            )

            total_rows += len(chunk)
            part_number += 1

            print(
                f"Saved part {part_number:03d} | "
                f"Rows processed: {total_rows:,}"
            )

    except Exception as error:
        print(f"\nERROR during {year} conversion: {error}")
        print("Keep the original CSV unchanged.")
        print("Inspect the output folder before retrying.")
        return False

    print(f"\n{year} conversion completed.")
    print(f"Total rows converted: {total_rows:,}")
    print(f"Parquet parts created: {part_number}")
    print(f"Output folder: {output_folder}")

    return True


# ==========================================
# 3. MAIN PROGRAM
# ==========================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, year in DATASETS:
        success = convert_dataset(filename, year)

        if not success:
            print("\nConversion stopped. Resolve the issue first.")
            return

    print("\nBoth datasets have been converted successfully.")


if __name__ == "__main__":
    main()
