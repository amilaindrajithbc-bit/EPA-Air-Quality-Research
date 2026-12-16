
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILES = {
    "2024": ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    "2025": ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
}

OUT = ROOT / "reports/environmental_data_audit"
OUT.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute("SET threads=4")

for year, file in FILES.items():

    print("\n" + "=" * 75)
    print(f"NUMERIC COORDINATE VALIDATION: {year}")
    print("=" * 75)

    path = str(file).replace("\\", "/").replace("'", "''")
    source = f"read_parquet('{path}')"

    # Convert coordinate strings into numeric values.
    result = con.execute(f"""
        SELECT
            COUNT(*) AS total_rows,

            COUNT(*) FILTER (
                WHERE TRY_CAST("Latitude" AS DOUBLE) IS NULL
            ) AS invalid_latitude,

            COUNT(*) FILTER (
                WHERE TRY_CAST("Longitude" AS DOUBLE) IS NULL
            ) AS invalid_longitude,

            MIN(TRY_CAST("Latitude" AS DOUBLE)) AS min_latitude,
            MAX(TRY_CAST("Latitude" AS DOUBLE)) AS max_latitude,

            MIN(TRY_CAST("Longitude" AS DOUBLE)) AS min_longitude,
            MAX(TRY_CAST("Longitude" AS DOUBLE)) AS max_longitude,

            COUNT(DISTINCT "State Code") AS states,

            COUNT(DISTINCT (
                "State Code",
                "County Code",
                "Site Num"
            )) AS physical_sites

        FROM {source}
    """).fetchdf()

    print("\nNUMERIC SUMMARY:")
    print(result.to_string(index=False))

    # Create a unique physical-site coordinate table.
    sites = con.execute(f"""
        SELECT
            "State Code" AS state_code,
            "County Code" AS county_code,
            "Site Num" AS site_num,

            TRY_CAST("Latitude" AS DOUBLE) AS latitude,
            TRY_CAST("Longitude" AS DOUBLE) AS longitude,

            COUNT(*) AS observations

        FROM {source}

        GROUP BY 1, 2, 3, 4, 5
        ORDER BY 1, 2, 3
    """).fetchdf()

    # Check whether a physical site has multiple coordinates.
    conflicts = (
        sites.groupby(
            ["state_code", "county_code", "site_num"],
            dropna=False
        )
        .size()
    )

    conflicting_sites = conflicts[conflicts > 1]

    print("\nUNIQUE SITE COORDINATE RECORDS:", len(sites))
    print("SITES WITH MULTIPLE COORDINATE PAIRS:", len(conflicting_sites))

    output = OUT / f"numeric_site_coordinates_{year}.csv"
    sites.to_csv(output, index=False)

    print("SAVED:", output)

    print("\nSAMPLE COORDINATES:")
    print(sites.head(10).to_string(index=False))

    # Check valid geographic coordinate limits.
    invalid = sites[
        sites["latitude"].isna()
        | sites["longitude"].isna()
        | ~sites["latitude"].between(-90, 90)
        | ~sites["longitude"].between(-180, 180)
    ]

    print("\nINVALID SITE COORDINATE RECORDS:", len(invalid))

    if len(invalid):
        print(invalid.head(20).to_string(index=False))

con.close()

print("\nCOORDINATE VALIDATION COMPLETED.")
