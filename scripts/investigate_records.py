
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

            print("\n" + "=" * 90)
            print(f"METHOD INVESTIGATION: {year}")
            print("=" * 90)

            # Method-level negative rates and recorded method names
            methods = con.execute(
                f"""
                SELECT
                    "Method Code",
                    "Method Name",
                    COUNT(*) AS total,
                    COUNT(*) FILTER (
                        WHERE TRY_CAST(
                            "Sample Measurement" AS DOUBLE
                        ) < 0
                    ) AS negative,
                    ROUND(
                        100.0 * COUNT(*) FILTER (
                            WHERE TRY_CAST(
                                "Sample Measurement" AS DOUBLE
                            ) < 0
                        ) / COUNT(*),
                        3
                    ) AS negative_pct
                FROM data_{year}
                GROUP BY "Method Code", "Method Name"
                HAVING COUNT(*) >= 1000
                ORDER BY negative DESC
                LIMIT 15
                """
            ).fetchall()

            print("\nMETHODS WITH THE MOST NEGATIVE RECORDS")
            for row in methods:
                print(
                    f"\nCode: {row[0]} | Total: {row[2]:,} "
                    f"| Negative: {row[3]:,} "
                    f"| Negative rate: {row[4]}%"
                )
                print(f"Method name: {row[1]}")

            # Inspect the highest recorded measurements
            extremes = con.execute(
                f"""
                SELECT
                    "Date Local",
                    "Time Local",
                    "State Name",
                    "County Name",
                    "Site Num",
                    "POC",
                    "Sample Measurement",
                    "Qualifier",
                    "Method Code",
                    "Method Name"
                FROM data_{year}
                WHERE TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) >= 500
                ORDER BY TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) DESC
                LIMIT 15
                """
            ).fetchall()

            print("\nHIGHEST MEASUREMENTS (500 OR ABOVE)")
            for row in extremes:
                print(
                    f"Date={row[0]} {row[1]} | "
                    f"State={row[2]} | County={row[3]} | "
                    f"Site={row[4]} | POC={row[5]} | "
                    f"Value={row[6]} | Qualifier={row[7]} | "
                    f"Method={row[8]} | Name={row[9]}"
                )

            # Inspect the most negative observations
            negatives = con.execute(
                f"""
                SELECT
                    "Date Local",
                    "State Name",
                    "County Name",
                    "Site Num",
                    "Sample Measurement",
                    "Qualifier",
                    "Method Code",
                    "Method Name"
                FROM data_{year}
                WHERE TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) < -5
                ORDER BY TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) ASC
                LIMIT 10
                """
            ).fetchall()

            print("\nMOST NEGATIVE MEASUREMENTS (BELOW -5)")
            for row in negatives:
                print(
                    f"Date={row[0]} | State={row[1]} | "
                    f"County={row[2]} | Site={row[3]} | "
                    f"Value={row[4]} | Qualifier={row[5]} | "
                    f"Method={row[6]} | Name={row[7]}"
                )

    except Exception as error:
        print(f"\nERROR: {error}")

    finally:
        con.close()


if __name__ == "__main__":
    main()
