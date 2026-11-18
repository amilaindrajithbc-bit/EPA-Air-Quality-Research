
from pathlib import Path
import duckdb

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "data_quality_audit"
    / "qualifier_analysis"
)

YEARS = [2024, 2025]


# --------------------------------------------------
# 2. ANALYSE ONE YEAR
# --------------------------------------------------

def analyse_year(connection, year):

    print("\n" + "=" * 65)
    print(f"QUALIFIER AND MEASUREMENT ANALYSIS: {year}")
    print("=" * 65)

    folder = DATA_DIR / f"parquet_{year}"

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )

    if not list(folder.glob("part-*.parquet")):
        raise FileNotFoundError(
            f"No Parquet files found in {folder}"
        )

    parquet_path = str(
        folder / "part-*.parquet"
    ).replace("\\", "/").replace("'", "''")

    view = f"qualifier_data_{year}"

    connection.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW {view} AS
        SELECT *
        FROM read_parquet(
            '{parquet_path}',
            union_by_name = true
        )
        """
    )

    measurement = (
        'TRY_CAST("Sample Measurement" AS DOUBLE)'
    )

    # --------------------------------------------------
    # A. GROUP MEASUREMENTS BY QUALIFIER
    # --------------------------------------------------

    results = connection.execute(
        f"""
        WITH cleaned AS (
            SELECT
                CASE
                    WHEN "Qualifier" IS NULL
                      OR TRIM("Qualifier") = ''
                      OR LOWER(TRIM("Qualifier")) = 'none'
                    THEN '(blank / none)'
                    ELSE TRIM("Qualifier")
                END AS qualifier,

                {measurement} AS value

            FROM {view}
        )

        SELECT
            qualifier,

            COUNT(*) AS total_records,

            COUNT(value) AS numeric_records,

            COUNT(*) FILTER (
                WHERE value < 0
            ) AS negative_records,

            COUNT(*) FILTER (
                WHERE value >= 100
            ) AS records_ge_100,

            COUNT(*) FILTER (
                WHERE value >= 500
            ) AS records_ge_500,

            COUNT(*) FILTER (
                WHERE value >= 1000
            ) AS records_ge_1000,

            MIN(value) AS minimum_value,

            MAX(value) AS maximum_value,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE value < 0
                ) / NULLIF(COUNT(value), 0),
                4
            ) AS negative_percentage,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE value >= 100
                ) / NULLIF(COUNT(value), 0),
                4
            ) AS percentage_ge_100

        FROM cleaned

        GROUP BY qualifier

        ORDER BY total_records DESC
        """
    ).df()

    output_file = (
        OUTPUT_DIR
        / f"qualifier_measurement_summary_{year}.csv"
    )

    results.to_csv(output_file, index=False)

    print("\nMost frequent qualifiers:")
    print(results.head(30).to_string(index=False))

    # --------------------------------------------------
    # B. NEGATIVE MEASUREMENTS BY QUALIFIER
    # --------------------------------------------------

    negatives = results[
        results["negative_records"] > 0
    ].sort_values(
        "negative_records",
        ascending=False
    )

    negatives.to_csv(
        OUTPUT_DIR / f"negative_by_qualifier_{year}.csv",
        index=False
    )

    print("\nQualifiers associated with negative values:")
    print(
        negatives[
            [
                "qualifier",
                "total_records",
                "negative_records",
                "negative_percentage",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------
    # C. EXTREME MEASUREMENTS BY QUALIFIER
    # --------------------------------------------------

    extreme = results[
        results["records_ge_100"] > 0
    ].sort_values(
        "records_ge_100",
        ascending=False
    )

    extreme.to_csv(
        OUTPUT_DIR / f"extremes_by_qualifier_{year}.csv",
        index=False
    )

    print("\nQualifiers associated with values >= 100:")
    print(
        extreme[
            [
                "qualifier",
                "total_records",
                "records_ge_100",
                "records_ge_500",
                "records_ge_1000",
                "percentage_ge_100",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved results for {year}.")


# --------------------------------------------------
# 3. MAIN FUNCTION
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("EPA PM2.5 QUALIFIER ANALYSIS")
    print(f"Output folder: {OUTPUT_DIR}")

    connection = duckdb.connect(
        database=":memory:"
    )

    try:
        for year in YEARS:
            analyse_year(connection, year)

    except Exception as error:
        print("\nANALYSIS FAILED")
        print(f"Error: {error}")
        return 1

    finally:
        connection.close()

    print("\n" + "=" * 65)
    print("QUALIFIER ANALYSIS COMPLETED")
    print(f"Reports saved in: {OUTPUT_DIR}")
    print("=" * 65)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
