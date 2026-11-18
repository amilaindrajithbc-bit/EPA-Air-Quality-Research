
from pathlib import Path
import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
FILTERED_DIR = (
    PROJECT_DIR / "data" / "processed" / "method_filtered"
)

EXPECTED_COUNTS = {
    "2024": 8_025_705,
    "2025": 8_288_413,
}


def main():
    con = duckdb.connect()

    try:
        for year in ("2024", "2025"):
            file_path = (
                FILTERED_DIR
                / f"pm25_{year}_method_filtered.parquet"
            )

            if not file_path.is_file():
                raise FileNotFoundError(file_path)

            print("\n" + "=" * 70)
            print(f"TEMPORAL PAIR AUDIT: {year}")
            print("=" * 70)
            print(f"Input: {file_path.name}")

            con.execute(
                f"""
                CREATE OR REPLACE VIEW raw_data AS
                SELECT *
                FROM read_parquet('{file_path.as_posix()}')
                """
            )

            total = con.execute(
                "SELECT COUNT(*) FROM raw_data"
            ).fetchone()[0]

            expected = EXPECTED_COUNTS[year]
            print(f"Total records: {total:,}")
            print(
                f"Expected records: {expected:,} "
                f"[{'PASS' if total == expected else 'CHECK'}]"
            )

            if total != expected:
                raise ValueError(
                    f"Unexpected row count for {year}"
                )

            # Parse the timestamp consistently using GMT fields.
            con.execute(
                """
                CREATE OR REPLACE TEMP VIEW parsed_data AS
                SELECT
                    *,
                    TRY_CAST(
                        CONCAT(
                            TRIM(CAST("Date GMT" AS VARCHAR)),
                            ' ',
                            TRIM(CAST("Time GMT" AS VARCHAR))
                        ) AS TIMESTAMP
                    ) AS timestamp_gmt
                FROM raw_data
                """
            )

            timestamp_summary = con.execute(
                """
                SELECT
                    COUNT(*) FILTER (
                        WHERE timestamp_gmt IS NULL
                    ) AS invalid_timestamps,

                    COUNT(*) FILTER (
                        WHERE NULLIF(
                            TRIM(CAST("State Code" AS VARCHAR)), ''
                        ) IS NULL
                        OR NULLIF(
                            TRIM(CAST("County Code" AS VARCHAR)), ''
                        ) IS NULL
                        OR NULLIF(
                            TRIM(CAST("Site Num" AS VARCHAR)), ''
                        ) IS NULL
                        OR NULLIF(
                            TRIM(CAST("POC" AS VARCHAR)), ''
                        ) IS NULL
                    ) AS missing_series_keys
                FROM parsed_data
                """
            ).fetchone()

            print(
                f"Invalid GMT timestamps: "
                f"{timestamp_summary[0]:,}"
            )
            print(
                f"Records with missing series-key fields: "
                f"{timestamp_summary[1]:,}"
            )

            # Check duplicate records for the same series and time.
            duplicates = con.execute(
                """
                SELECT
                    COUNT(*) AS duplicate_key_groups,
                    COALESCE(SUM(n - 1), 0) AS excess_duplicate_rows
                FROM (
                    SELECT COUNT(*) AS n
                    FROM parsed_data
                    WHERE timestamp_gmt IS NOT NULL
                    GROUP BY
                        "State Code",
                        "County Code",
                        "Site Num",
                        "POC",
                        timestamp_gmt
                    HAVING COUNT(*) > 1
                ) duplicates
                """
            ).fetchone()

            print(
                f"Duplicate series-timestamp groups: "
                f"{duplicates[0]:,}"
            )
            print(
                f"Excess duplicate rows: {duplicates[1]:,}"
            )

            # Each target observation at time t must have an
            # observation in the same series at exactly t - 1 hour.
            pair_summary = con.execute(
                """
                WITH valid AS (
                    SELECT *
                    FROM parsed_data
                    WHERE timestamp_gmt IS NOT NULL
                      AND NULLIF(
                          TRIM(CAST("State Code" AS VARCHAR)), ''
                      ) IS NOT NULL
                      AND NULLIF(
                          TRIM(CAST("County Code" AS VARCHAR)), ''
                      ) IS NOT NULL
                      AND NULLIF(
                          TRIM(CAST("Site Num" AS VARCHAR)), ''
                      ) IS NOT NULL
                      AND NULLIF(
                          TRIM(CAST("POC" AS VARCHAR)), ''
                      ) IS NOT NULL
                )
                SELECT COUNT(*)
                FROM valid target
                INNER JOIN valid previous
                    ON target."State Code" = previous."State Code"
                   AND target."County Code" = previous."County Code"
                   AND target."Site Num" = previous."Site Num"
                   AND target."POC" = previous."POC"
                   AND target.timestamp_gmt =
                       previous.timestamp_gmt + INTERVAL '1 hour'
                """
            ).fetchone()[0]

            print(f"Exact one-hour pairs: {pair_summary:,}")
            print(
                f"Eligible target records: "
                f"{pair_summary:,} / {total:,} "
                f"({pair_summary / total * 100:.2f}%)"
            )

    except Exception as error:
        print(f"\nERROR: {type(error).__name__}: {error}")
        raise

    finally:
        con.close()


if __name__ == "__main__":
    main()
