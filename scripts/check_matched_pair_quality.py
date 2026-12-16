from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILES = [
    ROOT / "data/processed/matched_temporal_dataset/matched_train_2024.parquet",
    ROOT / "data/processed/matched_temporal_dataset/matched_test_2025_shared.parquet",
    ROOT / "data/processed/matched_temporal_dataset/matched_test_2025_new.parquet",
]

con = duckdb.connect()

for file in FILES:
    print("\n" + "=" * 75)
    print(file.name)
    print("=" * 75)

    path = str(file).replace("\\", "/")

    summary = con.execute("""
        SELECT
            COUNT(*) AS total_pairs,

            COUNT(*) FILTER (
                WHERE target_method_code IS DISTINCT FROM lag_method_code
            ) AS method_mismatch_pairs,

            COUNT(*) FILTER (
                WHERE target_qualifier IS NOT NULL
                   OR lag_qualifier IS NOT NULL
            ) AS pairs_with_qualifiers,

            COUNT(*) FILTER (
                WHERE latitude IS NULL OR longitude IS NULL
            ) AS missing_coordinates,

            COUNT(*) FILTER (
                WHERE target_pm25 IS NULL OR lag_pm25 IS NULL
            ) AS missing_measurements,

            COUNT(*) FILTER (
                WHERE target_timestamp_gmt - lag_timestamp_gmt
                      != INTERVAL '1 hour'
            ) AS incorrect_time_intervals

        FROM read_parquet(?)
    """, [path]).fetchdf()

    print(summary.to_string(index=False))

    print("\nMethod mismatch examples:")

    examples = con.execute("""
        SELECT
            target_method_code,
            lag_method_code,
            COUNT(*) AS pair_count
        FROM read_parquet(?)
        WHERE target_method_code IS DISTINCT FROM lag_method_code
        GROUP BY target_method_code, lag_method_code
        ORDER BY pair_count DESC
        LIMIT 10
    """, [path]).fetchdf()

    print(examples.to_string(index=False))

con.close()