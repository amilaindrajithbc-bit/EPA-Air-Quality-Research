
from pathlib import Path
import duckdb

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


# ==========================================
# 2. EXPLORE ONE YEAR
# ==========================================

def explore_year(year):

    folder = PROCESSED_DIR / f"parquet_{year}"
    pattern = (folder / "part-*.parquet").as_posix()

    if not folder.exists() or not list(folder.glob("part-*.parquet")):
        print(f"ERROR: No Parquet files found for {year}")
        return

    print("\n" + "=" * 65)
    print(f"DATA EXPLORATION: {year}")
    print("=" * 65)

    con = duckdb.connect()

    try:
        # Overall statistics
        summary = con.execute(
            """
            SELECT
                COUNT(*) AS total_records,

                COUNT(DISTINCT concat_ws(
                    '-',
                    "State Code",
                    "County Code",
                    "Site Num"
                )) AS monitoring_sites,

                COUNT(DISTINCT concat_ws(
                    '-',
                    "State Code",
                    "County Code",
                    "Site Num",
                    "POC"
                )) AS monitoring_series,

                MIN("Date Local") AS first_local_date,
                MAX("Date Local") AS last_local_date,

                COUNT(*) FILTER (
                    WHERE TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    ) < 0
                ) AS negative_measurements,

                COUNT(*) FILTER (
                    WHERE "Qualifier" IS NOT NULL
                      AND TRIM("Qualifier") <> ''
                ) AS qualified_records,

                COUNT(DISTINCT "Units of Measure")
                    AS distinct_units

            FROM read_parquet(?)
            """,
            [pattern]
        ).fetchone()

        labels = [
            "Total records",
            "Distinct site identifiers",
            "Distinct site/POC series",
            "First local date",
            "Last local date",
            "Negative measurements",
            "Records with qualifiers",
            "Distinct measurement units",
        ]

        for label, value in zip(labels, summary):
            if isinstance(value, int):
                value = f"{value:,}"
            print(f"{label}: {value}")

        # Check measurement units
        print("\nMeasurement units:")
        units = con.execute(
            """
            SELECT
                "Units of Measure",
                COUNT(*) AS records
            FROM read_parquet(?)
            GROUP BY "Units of Measure"
            ORDER BY records DESC
            """,
            [pattern]
        ).fetchall()

        for unit, count in units:
            print(f"  {unit}: {count:,}")

        # Inspect the most common qualifier values
        print("\nMost frequent qualifier values:")
        qualifiers = con.execute(
            """
            SELECT
                CASE
                    WHEN "Qualifier" IS NULL
                         OR TRIM("Qualifier") = ''
                    THEN '(blank)'
                    ELSE "Qualifier"
                END AS qualifier_value,
                COUNT(*) AS records
            FROM read_parquet(?)
            GROUP BY qualifier_value
            ORDER BY records DESC
            LIMIT 20
            """,
            [pattern]
        ).fetchall()

        for qualifier, count in qualifiers:
            print(f"  {qualifier}: {count:,}")

        print(f"\nExploration of {year} completed.")

    except Exception as error:
        print(f"ERROR exploring {year}: {error}")

    finally:
        con.close()


# ==========================================
# 3. MAIN PROGRAM
# ==========================================

def main():

    for year in ("2024", "2025"):
        explore_year(year)

    print("\nExploration finished.")


if __name__ == "__main__":
    main()
