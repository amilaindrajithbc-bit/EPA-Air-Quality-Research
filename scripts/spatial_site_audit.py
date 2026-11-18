
from pathlib import Path

import duckdb


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILES = {
    2024: (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "method_filtered"
        / "pm25_2024_method_filtered.parquet"
    ),
    2025: (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "method_filtered"
        / "pm25_2025_method_filtered.parquet"
    ),
}

EXPECTED_ROWS = {
    2024: 8_025_705,
    2025: 8_288_413,
}


def quote_path(path: Path) -> str:
    """Safely quote a path for DuckDB."""
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"


def audit_year(year: int, path: Path, con) -> None:
    print("\n" + "=" * 72)
    print(f"SPATIAL SITE AUDIT: {year}")
    print("=" * 72)

    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")

    file_sql = quote_path(path)
    print(f"Input: {path.name}")

    # --------------------------------------------------------
    # 1. Load required fields and convert VARCHAR values
    # --------------------------------------------------------

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE site_data AS
        SELECT
            TRY_CAST(TRIM("State Code") AS INTEGER) AS state_code,
            TRY_CAST(TRIM("County Code") AS INTEGER) AS county_code,
            TRY_CAST(TRIM("Site Num") AS INTEGER) AS site_num,
            TRY_CAST(TRIM("POC") AS INTEGER) AS poc,

            TRY_CAST(TRIM("Latitude") AS DOUBLE) AS latitude,
            TRY_CAST(TRIM("Longitude") AS DOUBLE) AS longitude,

            TRY_CAST(
                TRIM("Sample Measurement") AS DOUBLE
            ) AS measurement,

            TRIM("State Code") AS state_raw,
            TRIM("County Code") AS county_raw,
            TRIM("Site Num") AS site_raw

        FROM read_parquet({file_sql})
        """
    )

    total_rows = con.execute(
        "SELECT COUNT(*) FROM site_data"
    ).fetchone()[0]

    print(f"Total records: {total_rows:,}")
    print(f"Expected records: {EXPECTED_ROWS[year]:,}")

    if total_rows == EXPECTED_ROWS[year]:
        print("Row-count check: PASS")
    else:
        print("Row-count check: CHECK")

    # --------------------------------------------------------
    # 2. Count monitoring series and physical sites
    # --------------------------------------------------------

    series_count = con.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT
                state_code, county_code, site_num, poc
            FROM site_data
            WHERE state_code IS NOT NULL
              AND county_code IS NOT NULL
              AND site_num IS NOT NULL
              AND poc IS NOT NULL
        ) s
        """
    ).fetchone()[0]

    site_count = con.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT
                state_code, county_code, site_num
            FROM site_data
            WHERE state_code IS NOT NULL
              AND county_code IS NOT NULL
              AND site_num IS NOT NULL
        ) s
        """
    ).fetchone()[0]

    missing_site_key = con.execute(
        """
        SELECT COUNT(*)
        FROM site_data
        WHERE state_code IS NULL
           OR county_code IS NULL
           OR site_num IS NULL
        """
    ).fetchone()[0]

    missing_poc = con.execute(
        """
        SELECT COUNT(*)
        FROM site_data
        WHERE poc IS NULL
        """
    ).fetchone()[0]

    print("\nSITE IDENTITY")
    print(f"Distinct physical sites: {site_count:,}")
    print(f"Distinct monitoring series (site + POC): {series_count:,}")
    print(f"Records with missing/invalid site key: {missing_site_key:,}")
    print(f"Records with missing/invalid POC: {missing_poc:,}")

    # --------------------------------------------------------
    # 3. Check coordinate completeness and validity
    # --------------------------------------------------------

    coordinate_summary = con.execute(
        """
        SELECT
            COUNT(*) FILTER (
                WHERE latitude IS NULL
            ) AS missing_latitude,

            COUNT(*) FILTER (
                WHERE longitude IS NULL
            ) AS missing_longitude,

            COUNT(*) FILTER (
                WHERE latitude IS NULL
                   OR longitude IS NULL
            ) AS missing_either,

            COUNT(*) FILTER (
                WHERE latitude IS NOT NULL
                  AND (latitude < -90 OR latitude > 90)
            ) AS invalid_latitude,

            COUNT(*) FILTER (
                WHERE longitude IS NOT NULL
                  AND (longitude < -180 OR longitude > 180)
            ) AS invalid_longitude

        FROM site_data
        """
    ).fetchone()

    print("\nCOORDINATE QUALITY (RECORD LEVEL)")
    print(f"Missing latitude: {coordinate_summary[0]:,}")
    print(f"Missing longitude: {coordinate_summary[1]:,}")
    print(f"Missing either coordinate: {coordinate_summary[2]:,}")
    print(f"Latitude outside [-90, 90]: {coordinate_summary[3]:,}")
    print(f"Longitude outside [-180, 180]: {coordinate_summary[4]:,}")

    # --------------------------------------------------------
    # 4. Check coordinates by physical site
    # --------------------------------------------------------
    # Repeated records for one site should not be counted as
    # different sites just because they have different POCs.
    #
    # We report the number of distinct coordinate pairs for
    # each site, ignoring records with incomplete coordinates.

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE site_coordinates AS
        SELECT
            state_code,
            county_code,
            site_num,
            COUNT(*) AS site_records,

            COUNT(*) FILTER (
                WHERE latitude IS NOT NULL
                  AND longitude IS NOT NULL
                  AND latitude BETWEEN -90 AND 90
                  AND longitude BETWEEN -180 AND 180
            ) AS records_with_valid_coordinates,

            COUNT(DISTINCT (latitude, longitude)) FILTER (
                WHERE latitude IS NOT NULL
                  AND longitude IS NOT NULL
                  AND latitude BETWEEN -90 AND 90
                  AND longitude BETWEEN -180 AND 180
            ) AS distinct_valid_coordinate_pairs

        FROM site_data
        WHERE state_code IS NOT NULL
          AND county_code IS NOT NULL
          AND site_num IS NOT NULL

        GROUP BY state_code, county_code, site_num
        """
    )

    site_coordinate_summary = con.execute(
        """
        SELECT
            COUNT(*) AS physical_sites,

            COUNT(*) FILTER (
                WHERE records_with_valid_coordinates = 0
            ) AS sites_without_valid_coordinates,

            COUNT(*) FILTER (
                WHERE distinct_valid_coordinate_pairs > 1
            ) AS sites_with_inconsistent_coordinates

        FROM site_coordinates
        """
    ).fetchone()

    print("\nCOORDINATE QUALITY (PHYSICAL-SITE LEVEL)")
    print(f"Physical sites checked: {site_coordinate_summary[0]:,}")
    print(
        "Sites without valid coordinates: "
        f"{site_coordinate_summary[1]:,}"
    )
    print(
        "Sites with multiple valid coordinate pairs: "
        f"{site_coordinate_summary[2]:,}"
    )

    # --------------------------------------------------------
    # 5. Show a few examples of coordinate inconsistencies
    # --------------------------------------------------------

    inconsistent_sites = con.execute(
        """
        SELECT
            state_code,
            county_code,
            site_num,
            site_records,
            records_with_valid_coordinates,
            distinct_valid_coordinate_pairs
        FROM site_coordinates
        WHERE distinct_valid_coordinate_pairs > 1
        ORDER BY distinct_valid_coordinate_pairs DESC,
                 site_records DESC
        LIMIT 10
        """
    ).fetchall()

    print("\nEXAMPLE SITES WITH MULTIPLE COORDINATE PAIRS")
    if inconsistent_sites:
        for row in inconsistent_sites:
            print(
                f"State={row[0]}, County={row[1]}, Site={row[2]}, "
                f"Records={row[3]:,}, Valid-coordinate records={row[4]:,}, "
                f"Distinct coordinate pairs={row[5]:,}"
            )
    else:
        print("None found.")

    # --------------------------------------------------------
    # 6. Create a site-level summary for cross-year comparison
    # --------------------------------------------------------

    con.execute(
        f"""
        CREATE OR REPLACE TABLE sites_{year} AS
        SELECT
            state_code,
            county_code,
            site_num,

            COUNT(*) AS record_count,

            COUNT(DISTINCT poc) AS poc_count,

            COUNT(DISTINCT (latitude, longitude)) FILTER (
                WHERE latitude IS NOT NULL
                  AND longitude IS NOT NULL
                  AND latitude BETWEEN -90 AND 90
                  AND longitude BETWEEN -180 AND 180
            ) AS valid_coordinate_pair_count,

            MIN(latitude) FILTER (
                WHERE latitude BETWEEN -90 AND 90
            ) AS minimum_latitude,

            MAX(latitude) FILTER (
                WHERE latitude BETWEEN -90 AND 90
            ) AS maximum_latitude,

            MIN(longitude) FILTER (
                WHERE longitude BETWEEN -180 AND 180
            ) AS minimum_longitude,

            MAX(longitude) FILTER (
                WHERE longitude BETWEEN -180 AND 180
            ) AS maximum_longitude

        FROM site_data
        WHERE state_code IS NOT NULL
          AND county_code IS NOT NULL
          AND site_num IS NOT NULL

        GROUP BY state_code, county_code, site_num
        """
    )

    print(f"\nSite-level table created for {year}.")


def compare_years(con) -> None:
    print("\n" + "=" * 72)
    print("CROSS-YEAR PHYSICAL-SITE COMPARISON")
    print("=" * 72)

    result = con.execute(
        """
        WITH comparison AS (
            SELECT
                COALESCE(a.state_code, b.state_code) AS state_code,
                COALESCE(a.county_code, b.county_code) AS county_code,
                COALESCE(a.site_num, b.site_num) AS site_num,
                a.state_code IS NOT NULL AS in_2024,
                b.state_code IS NOT NULL AS in_2025
            FROM sites_2024 a
            FULL OUTER JOIN sites_2025 b
              ON a.state_code = b.state_code
             AND a.county_code = b.county_code
             AND a.site_num = b.site_num
        )
        SELECT
            COUNT(*) AS sites_either_year,
            COUNT(*) FILTER (
                WHERE in_2024 AND in_2025
            ) AS sites_in_both_years,
            COUNT(*) FILTER (
                WHERE in_2024 AND NOT in_2025
            ) AS sites_only_2024,
            COUNT(*) FILTER (
                WHERE in_2025 AND NOT in_2024
            ) AS sites_only_2025
        FROM comparison
        """
    ).fetchone()

    print(f"Physical sites in either year: {result[0]:,}")
    print(f"Physical sites in both years: {result[1]:,}")
    print(f"Physical sites only in 2024: {result[2]:,}")
    print(f"Physical sites only in 2025: {result[3]:,}")

    print("\nNote: presence in only one annual dataset does not, by itself,")
    print("prove that a site opened or closed. It may reflect data coverage.")


def main() -> None:
    print("=" * 72)
    print("EPA PM2.5 SPATIAL SITE AUDIT")
    print("=" * 72)

    con = duckdb.connect(database=":memory:")

    try:
        for year, path in INPUT_FILES.items():
            audit_year(year, path, con)

        compare_years(con)

        print("\n" + "=" * 72)
        print("SPATIAL SITE AUDIT COMPLETE")
        print("=" * 72)

    finally:
        con.close()


if __name__ == "__main__":
    main()
