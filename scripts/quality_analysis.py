
from pathlib import Path
import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FILTERED_DIR = PROCESSED_DIR / "method_filtered"


def get_parquet_file(year):
    """Return the verified method-filtered Parquet file for a year."""
    file_path = (
        FILTERED_DIR / f"pm25_{year}_method_filtered.parquet"
    )

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Filtered Parquet file not found:\n{file_path}"
        )

    return file_path.resolve()


def main():
    print("=" * 75, flush=True)
    print("EPA PM2.5 DATA QUALITY ANALYSIS", flush=True)
    print("=" * 75, flush=True)
    print(f"Project directory: {PROJECT_DIR}", flush=True)
    print(f"Input directory:   {FILTERED_DIR}", flush=True)

    con = duckdb.connect()

    try:
        for year in ("2024", "2025"):
            file_path = get_parquet_file(year)

            print(
                f"\nLoading {year}: {file_path.name}",
                flush=True,
            )

            # Read the filtered dataset, not the original Parquet parts.
            con.execute(
                f"""
                CREATE OR REPLACE VIEW data_{year} AS
                SELECT *
                FROM read_parquet('{file_path.as_posix()}')
                """
            )

            total = con.execute(
                f"SELECT COUNT(*) FROM data_{year}"
            ).fetchone()[0]

            print(
                f"Records loaded: {total:,}",
                flush=True,
            )

        # ---------------------------------------------------------
        # 1. Verify the expected annual row counts
        # ---------------------------------------------------------
        expected_counts = {
            "2024": 8_025_705,
            "2025": 8_288_413,
        }

        print("\n" + "=" * 75)
        print("ANNUAL RECORD COUNT VERIFICATION")
        print("=" * 75)

        for year, expected in expected_counts.items():
            actual = con.execute(
                f"SELECT COUNT(*) FROM data_{year}"
            ).fetchone()[0]

            status = "PASS" if actual == expected else "CHECK"

            print(
                f"{year}: actual={actual:,}, "
                f"expected={expected:,} [{status}]"
            )

        # ---------------------------------------------------------
        # 2. Overall data quality
        # ---------------------------------------------------------
        for year in ("2024", "2025"):
            print("\n" + "=" * 75)
            print(f"DATA QUALITY ANALYSIS: {year}")
            print("=" * 75)

            summary = con.execute(
                f"""
                SELECT
                    COUNT(*) AS total_records,

                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) < 0
                    ) AS negative_measurements,

                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) = 0
                    ) AS zero_measurements,

                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) >= 100
                    ) AS values_at_least_100,

                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) >= 500
                    ) AS values_at_least_500,

                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) >= 1000
                    ) AS values_at_least_1000,

                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) IS NULL
                    ) AS unparseable_measurements,

                    COUNT(*) FILTER (
                        WHERE NULLIF(
                            TRIM(CAST("Qualifier" AS VARCHAR)), ''
                        ) IS NOT NULL
                    ) AS qualified_records,

                    COUNT(*) FILTER (
                        WHERE NULLIF(
                            TRIM(CAST("Method Code" AS VARCHAR)), ''
                        ) IS NULL
                    ) AS missing_method_codes,

                    MIN(TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    )) AS minimum_measurement,

                    MAX(TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    )) AS maximum_measurement,

                    ROUND(AVG(TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    )), 4) AS mean_measurement,

                    MEDIAN(TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    )) AS median_measurement

                FROM data_{year}
                """
            ).fetchone()

            labels = [
                "Total records",
                "Negative measurements",
                "Zero measurements",
                "Measurements >= 100",
                "Measurements >= 500",
                "Measurements >= 1000",
                "Unparseable measurements",
                "Records with qualifiers",
                "Missing method codes",
            ]

            print("\nOVERALL SUMMARY")

            for label, value in zip(labels, summary[:9]):
                print(f"{label}: {value:,}")

            print(
                f"Minimum measurement: {summary[9]}"
            )
            print(
                f"Maximum measurement: {summary[10]}"
            )
            print(
                f"Mean measurement: {summary[11]}"
            )
            print(
                f"Median measurement: {summary[12]}"
            )

            # -----------------------------------------------------
            # 3. Qualifier distribution
            # -----------------------------------------------------
            qualifier_rows = con.execute(
                f"""
                SELECT
                    COALESCE(
                        NULLIF(
                            TRIM(CAST("Qualifier" AS VARCHAR)), ''
                        ),
                        '(blank)'
                    ) AS qualifier,

                    COUNT(*) AS records,

                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) < 0
                    ) AS negative_records,

                    ROUND(AVG(TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    )), 4) AS mean_measurement,

                    MIN(TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    )) AS minimum_measurement,

                    MAX(TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    )) AS maximum_measurement

                FROM data_{year}
                GROUP BY 1
                ORDER BY records DESC
                LIMIT 25
                """
            ).fetchall()

            print("\nTOP 25 QUALIFIER GROUPS")
            print(
                f"{'Qualifier':<15}"
                f"{'Records':>14}"
                f"{'Negative':>14}"
                f"{'Mean':>12}"
                f"{'Minimum':>12}"
                f"{'Maximum':>12}"
            )

            for row in qualifier_rows:
                print(
                    f"{row[0]:<15}"
                    f"{row[1]:>14,}"
                    f"{row[2]:>14,}"
                    f"{row[3]:>12}"
                    f"{row[4]:>12}"
                    f"{row[5]:>12}"
                )

            # -----------------------------------------------------
            # 4. Measurement-method distribution
            # -----------------------------------------------------
            method_rows = con.execute(
                f"""
                SELECT
                    COALESCE(
                        NULLIF(
                            TRIM(CAST("Method Code" AS VARCHAR)), ''
                        ),
                        '(blank)'
                    ) AS method_code,

                    COALESCE(
                        NULLIF(
                            TRIM(CAST("Method Type" AS VARCHAR)), ''
                        ),
                        '(blank)'
                    ) AS method_type,

                    COUNT(*) AS records,

                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) < 0
                    ) AS negative_records

                FROM data_{year}
                GROUP BY 1, 2
                ORDER BY records DESC
                LIMIT 25
                """
            ).fetchall()

            print("\nTOP 25 MEASUREMENT METHOD GROUPS")
            print(
                f"{'Method Code':<15}"
                f"{'Method Type':<20}"
                f"{'Records':>14}"
                f"{'Negative':>14}"
            )

            for row in method_rows:
                print(
                    f"{row[0]:<15}"
                    f"{row[1]:<20}"
                    f"{row[2]:>14,}"
                    f"{row[3]:>14,}"
                )

            # -----------------------------------------------------
            # 5. Explicit check of excluded method codes
            # -----------------------------------------------------
            excluded_method_rows = con.execute(
                f"""
                SELECT
                    TRIM(CAST("Method Code" AS VARCHAR)) AS method_code,
                    COUNT(*) AS records
                FROM data_{year}
                WHERE TRIM(
                    CAST("Method Code" AS VARCHAR)
                ) IN ('236', '238')
                GROUP BY 1
                ORDER BY 1
                """
            ).fetchall()

            print("\nEXCLUDED METHOD CODE CHECK (236 AND 238)")

            if excluded_method_rows:
                for method_code, records in excluded_method_rows:
                    print(
                        f"WARNING: method {method_code} "
                        f"still has {records:,} records"
                    )
            else:
                print(
                    "PASS: no records with method codes 236 or 238"
                )

    except Exception as error:
        print(
            f"\nERROR: {type(error).__name__}: {error}",
            flush=True,
        )
        raise

    finally:
        con.close()

    print("\n" + "=" * 75)
    print("DATA QUALITY ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()


