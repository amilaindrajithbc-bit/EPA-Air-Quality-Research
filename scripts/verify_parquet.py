
from pathlib import Path
import duckdb

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

EXPECTED_ROWS = {
    "2024": 8_139_551,
    "2025": 8_367_660,
}


# ==========================================
# 2. VERIFY ONE YEAR
# ==========================================

def verify_year(year, expected_rows):

    folder = PROCESSED_DIR / f"parquet_{year}"

    if not folder.exists():
        print(f"ERROR: Folder not found: {folder}")
        return False

    parquet_files = sorted(folder.glob("part-*.parquet"))

    if not parquet_files:
        print(f"ERROR: No Parquet files found for {year}")
        return False

    # DuckDB works with forward slashes on Windows.
    pattern = (folder / "part-*.parquet").as_posix()
    pattern = pattern.replace("'", "''")

    con = duckdb.connect()

    try:
        query_path = f"read_parquet('{pattern}')"

        # Count every row across all Parquet parts.
        actual_rows = con.execute(
            f"SELECT COUNT(*) FROM {query_path}"
        ).fetchone()[0]

        print("\n" + "=" * 55)
        print(f"PARQUET VERIFICATION: {year}")
        print("=" * 55)

        print(f"Parquet files: {len(parquet_files)}")
        print(f"Expected rows: {expected_rows:,}")
        print(f"Actual rows:   {actual_rows:,}")

        if actual_rows == expected_rows:
            print("Row count: PASS")
        else:
            print("Row count: FAIL")
            return False

        # Check the columns and their stored data types.
        print("\nColumn names and stored data types:")

        schema = con.execute(
            f"DESCRIBE SELECT * FROM {query_path}"
        ).fetchdf()

        print(schema.to_string(index=False))

        # Check whether measurements can be read as numbers.
        numeric_check = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(TRY_CAST("Sample Measurement" AS DOUBLE))
                    AS numeric_measurements,
                MIN(TRY_CAST("Sample Measurement" AS DOUBLE))
                    AS minimum_measurement,
                MAX(TRY_CAST("Sample Measurement" AS DOUBLE))
                    AS maximum_measurement
            FROM {query_path}
            """
        ).fetchone()

        print("\nMeasurement verification:")
        print(f"Rows checked: {numeric_check[0]:,}")
        print(f"Numeric measurements: {numeric_check[1]:,}")
        print(f"Minimum: {numeric_check[2]}")
        print(f"Maximum: {numeric_check[3]}")

        if numeric_check[0] != numeric_check[1]:
            print("WARNING: Some measurements are not numeric.")
            return False

        # Display a small sample.
        print("\nFirst five records:")
        sample = con.execute(
            f"SELECT * FROM {query_path} LIMIT 5"
        ).fetchdf()

        print(sample.to_string(index=False))

        print(f"\n{year} verification passed.")
        return True

    except Exception as error:
        print(f"ERROR verifying {year}: {error}")
        return False

    finally:
        con.close()


# ==========================================
# 3. MAIN PROGRAM
# ==========================================

def main():

    results = []

    for year, expected_rows in EXPECTED_ROWS.items():
        success = verify_year(year, expected_rows)
        results.append(success)

    print("\n" + "=" * 55)
    print("FINAL VERIFICATION SUMMARY")
    print("=" * 55)

    if all(results):
        print("SUCCESS: Both years passed verification.")
        print("Combined records: 16,507,211")
    else:
        print("WARNING: One or more checks failed.")
        print("Review the messages above before proceeding.")


if __name__ == "__main__":
    main()
