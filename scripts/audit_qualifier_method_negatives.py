
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")
DATA_DIR = ROOT / "data" / "processed" / "method_filtered"
OUTPUT_DIR = (
    ROOT / "reports" / "data_quality_audit"
    / "qualifier_method_negative_audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    2024: DATA_DIR / "pm25_2024_method_filtered.parquet",
    2025: DATA_DIR / "pm25_2025_method_filtered.parquet",
}

con = duckdb.connect()

for year, file_path in FILES.items():
    if not file_path.exists():
        raise FileNotFoundError(f"Missing input file: {file_path}")

    print(f"\nAuditing {year}: {file_path.name}")

    source = str(file_path).replace("\\", "/").replace("'", "''")

    query = f"""
        SELECT
            {year} AS year,
            TRIM(CAST("Method Code" AS VARCHAR)) AS method_code,
            CASE
                WHEN "Qualifier" IS NULL
                  OR TRIM(CAST("Qualifier" AS VARCHAR)) = ''
                THEN '(blank)'
                ELSE TRIM(CAST("Qualifier" AS VARCHAR))
            END AS qualifier_code,
            COUNT(*) AS record_count,
            SUM(
                CASE WHEN TRY_CAST("Sample Measurement" AS DOUBLE) < 0
                     THEN 1 ELSE 0 END
            ) AS negative_count,
            SUM(
                CASE WHEN TRY_CAST("Sample Measurement" AS DOUBLE) = 0
                     THEN 1 ELSE 0 END
            ) AS zero_count,
            SUM(
                CASE WHEN TRY_CAST("Sample Measurement" AS DOUBLE) > 0
                     THEN 1 ELSE 0 END
            ) AS positive_count,
            MIN(TRY_CAST("Sample Measurement" AS DOUBLE)) AS minimum_value,
            MAX(TRY_CAST("Sample Measurement" AS DOUBLE)) AS maximum_value
        FROM read_parquet('{source}')
        WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
          AND TRY_CAST("Date GMT" AS DATE) >= DATE '{year}-01-01'
          AND TRY_CAST("Date GMT" AS DATE) < DATE '{year + 1}-01-01'
        GROUP BY 1, 2, 3
        ORDER BY negative_count DESC, record_count DESC
    """

    result = con.execute(query).df()

    output_file = OUTPUT_DIR / f"qualifier_method_negatives_{year}.csv"
    result.to_csv(output_file, index=False)

    print(f"Saved: {output_file}")
    print(f"Qualifier-method combinations: {len(result):,}")
    print("\nTop 15 combinations by negative count:")
    print(
        result.sort_values(
            ["negative_count", "record_count"],
            ascending=False
        ).head(15).to_string(index=False)
    )

con.close()

print("\nAudit completed. No source Parquet files were modified.")
