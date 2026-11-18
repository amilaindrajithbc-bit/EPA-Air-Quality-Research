
from pathlib import Path
import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FILTERED_DIR = PROCESSED_DIR / "method_filtered"

EXPECTED_COUNTS = {
    "2024": 8_025_705,
    "2025": 8_288_413,
}


def get_parquet_file(year):
    """Get the method-filtered Parquet file for the given year."""
    file_path = (
        FILTERED_DIR / f"pm25_{year}_method_filtered.parquet"
    )

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Filtered Parquet file not found: {file_path}"
        )

    return file_path.resolve()


def main():
    print("=" * 70, flush=True)
    print("EPA PM2.5 COVERAGE ANALYSIS", flush=True)
    print("=" * 70, flush=True)
    print(f"Input directory: {FILTERED_DIR}", flush=True)

    con = duckdb.connect()

    try:
        # Load filtered annual datasets as views.
        for year in ("2024", "2025"):
            file_path = get_parquet_file(year)

            print(
                f"\nLoading {year}: {file_path.name}",
                flush=True,
            )

            con.execute(
                f"""
                CREATE OR REPLACE VIEW data_{year} AS
                SELECT *
                FROM read_parquet('{file_path.as_posix()}')
                """
            )

            actual_count = con.execute(
                f"SELECT COUNT(*) FROM data_{year}"
            ).fetchone()[0]

            expected_count = EXPECTED_COUNTS[year]
            status = (
                "PASS"
                if actual_count == expected_count
                else "CHECK"
            )

            print(
                f"Records: {actual_count:,}; "
                f"expected: {expected_count:,} [{status}]",
                flush=True,
            )

            if actual_count != expected_count:
                raise ValueError(
                    f"{year} row-count mismatch: "
                    f"expected {expected_count:,}, "
                    f"found {actual_count:,}"
                )

        # A monitoring series is identified by physical site plus POC.
        # Parameter code is omitted because these files are already
        # filtered to PM2.5 parameter 88101.
        series_key = """
            concat_ws(
                '-',
                CAST("State Code" AS VARCHAR),
                CAST("County Code" AS VARCHAR),
                CAST("Site Num" AS VARCHAR),
                CAST("POC" AS VARCHAR)
            )
        """

        # Monthly coverage for each year.
        for year in ("2024", "2025"):
            print("\n" + "=" * 70)
            print(f"MONTHLY COVERAGE: {year}")
            print("=" * 70)

            monthly = con.execute(
                f"""
                SELECT
                    substr(
                        CAST("Date Local" AS VARCHAR), 1, 7
                    ) AS month,
                    COUNT(*) AS records,
                    COUNT(DISTINCT {series_key}) AS series_count,
                    COUNT(DISTINCT "State Name") AS states
                FROM data_{year}
                GROUP BY month
                ORDER BY month
                """
            ).fetchall()

            print(
                f"{'Month':<12}"
                f"{'Records':>15}"
                f"{'Series':>12}"
                f"{'States':>10}"
            )

            for month, records, series_count, states in monthly:
                print(
                    f"{month or '(missing)':<12}"
                    f"{records:>15,}"
                    f"{series_count:>12,}"
                    f"{states:>10,}"
                )

        # Compare monitoring series present in both years.
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW series_2024 AS
            SELECT DISTINCT {series_key} AS series_id
            FROM data_2024
            """
        )

        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW series_2025 AS
            SELECT DISTINCT {series_key} AS series_id
            FROM data_2025
            """
        )

        comparison = con.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM series_2024),
                (SELECT COUNT(*) FROM series_2025),
                (
                    SELECT COUNT(*)
                    FROM series_2024 a
                    INNER JOIN series_2025 b
                    USING (series_id)
                ),
                (
                    SELECT COUNT(*)
                    FROM series_2024 a
                    LEFT JOIN series_2025 b
                    USING (series_id)
                    WHERE b.series_id IS NULL
                ),
                (
                    SELECT COUNT(*)
                    FROM series_2025 b
                    LEFT JOIN series_2024 a
                    USING (series_id)
                    WHERE a.series_id IS NULL
                )
            """
        ).fetchone()

        print("\n" + "=" * 70)
        print("CROSS-YEAR MONITORING SERIES COMPARISON")
        print("=" * 70)
        print(f"2024 series: {comparison[0]:,}")
        print(f"2025 series: {comparison[1]:,}")
        print(f"Series present in both years: {comparison[2]:,}")
        print(f"Only present in 2024: {comparison[3]:,}")
        print(f"Only present in 2025: {comparison[4]:,}")

        print("\nCoverage analysis completed.", flush=True)

    except Exception as error:
        print(
            f"\nERROR: {type(error).__name__}: {error}",
            flush=True,
        )
        raise

    finally:
        con.close()


if __name__ == "__main__":
    main()
