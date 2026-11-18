
from pathlib import Path
import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
FILTERED_DIR = PROJECT_DIR / "data" / "processed" / "method_filtered"

con = duckdb.connect()

try:
    for year in ("2024", "2025"):

        path = (
            FILTERED_DIR /
            f"pm25_{year}_method_filtered.parquet"
        )

        print("\n" + "=" * 70)
        print(f"TEMPORAL COVERAGE AUDIT: {year}")
        print("=" * 70)

        if not path.exists():
            raise FileNotFoundError(path)

        con.execute(f"""
            CREATE OR REPLACE VIEW current_data AS
            SELECT *
            FROM read_parquet('{path.as_posix()}')
        """)

        result = con.execute("""
            SELECT
                COUNT(*) AS total_records,

                MIN(TRY_CAST("Date Local" AS DATE))
                    AS first_local_date,

                MAX(TRY_CAST("Date Local" AS DATE))
                    AS last_local_date,

                COUNT(DISTINCT TRY_CAST("Date Local" AS DATE))
                    AS distinct_dates,

                COUNT(*) FILTER (
                    WHERE TRY_CAST("Date Local" AS DATE) IS NULL
                ) AS invalid_dates,

                COUNT(DISTINCT
                    CONCAT_WS(
                        '-',
                        CAST("State Code" AS VARCHAR),
                        CAST("County Code" AS VARCHAR),
                        CAST("Site Num" AS VARCHAR)
                    )
                ) AS physical_sites,

                COUNT(DISTINCT
                    CONCAT_WS(
                        '-',
                        CAST("State Code" AS VARCHAR),
                        CAST("County Code" AS VARCHAR),
                        CAST("Site Num" AS VARCHAR),
                        CAST("POC" AS VARCHAR)
                    )
                ) AS monitoring_series

            FROM current_data
        """).fetchone()

        labels = [
            "Total records",
            "First local date",
            "Last local date",
            "Distinct local dates",
            "Invalid local dates",
            "Physical monitoring sites",
            "Monitoring series"
        ]

        for label, value in zip(labels, result):
            print(f"{label:<35}: {value}")

finally:
    con.close()
