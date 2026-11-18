
from pathlib import Path
import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


def main():
    con = duckdb.connect()

    try:
        for year in ("2024", "2025"):
            folder = PROCESSED_DIR / f"parquet_{year}"
            pattern = (folder / "part-*.parquet").as_posix()
            pattern = pattern.replace("'", "''")

            con.execute(
                f"""
                CREATE OR REPLACE VIEW data_{year} AS
                SELECT *
                FROM read_parquet('{pattern}')
                """
            )

            print("\n" + "=" * 75)
            print(f"EXTREME VALUE ANALYSIS: {year}")
            print("=" * 75)

            # Overall distribution and threshold counts
            summary = con.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) < 0
                    ) AS negative,
                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) >= 100
                    ) AS at_least_100,
                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) >= 500
                    ) AS at_least_500,
                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) >= 1000
                    ) AS at_least_1000
                FROM data_{year}
                """
            ).fetchone()

            print("\nTHRESHOLD COUNTS")
            print(f"Total records:       {summary[0]:,}")
            print(f"Negative values:     {summary[1]:,}")
            print(f"Values >= 100:       {summary[2]:,}")
            print(f"Values >= 500:       {summary[3]:,}")
            print(f"Values >= 1000:      {summary[4]:,}")

            # High values by qualifier and method
            rows = con.execute(
                f"""
                SELECT
                    COALESCE(
                        NULLIF(TRIM("Qualifier"), ''),
                        '(blank)'
                    ) AS qualifier,
                    "Method Code",
                    COUNT(*) AS records,
                    ROUND(
                        MIN(TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        )),
                        2
                    ) AS minimum,
                    ROUND(
                        MAX(TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        )),
                        2
                    ) AS maximum
                FROM data_{year}
                WHERE TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) >= 100
                GROUP BY 1, 2
                ORDER BY records DESC
                LIMIT 20
                """
            ).fetchall()

            print("\nTOP QUALIFIER/METHOD GROUPS FOR VALUES >= 100")
            for row in rows:
                print(
                    f"Qualifier={row[0]:<10} "
                    f"Method={row[1]:<8} "
                    f"Count={row[2]:>7,} "
                    f"Min={row[3]:>8} "
                    f"Max={row[4]:>8}"
                )

            # Count extreme values by local date and location
            rows = con.execute(
                f"""
                SELECT
                    "Date Local",
                    "State Name",
                    "County Name",
                    COUNT(*) AS records,
                    ROUND(
                        MAX(TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        )),
                        2
                    ) AS maximum
                FROM data_{year}
                WHERE TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) >= 500
                GROUP BY 1, 2, 3
                ORDER BY records DESC, maximum DESC
                LIMIT 20
                """
            ).fetchall()

            print("\nDATES AND LOCATIONS WITH VALUES >= 500")
            for row in rows:
                print(
                    f"Date={row[0]} | State={row[1]} | "
                    f"County={row[2]} | Records={row[3]:,} | "
                    f"Maximum={row[4]}"
                )

    except Exception as error:
        print(f"\nERROR: {error}")

    finally:
        con.close()


if __name__ == "__main__":
    main()
