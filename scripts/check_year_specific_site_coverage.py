
import os
import duckdb

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

parquet_2024 = "data/processed/parquet_2024/*.parquet"
parquet_2025 = "data/processed/parquet_2025/*.parquet"

output_dir = "reports/data_quality_audit"
output_file = os.path.join(
    output_dir,
    "year_specific_site_coverage.csv",
)

os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------------
# 2. Connect to DuckDB
# --------------------------------------------------

connection = duckdb.connect()

# --------------------------------------------------
# 3. Summarise site coverage using LOCAL dates
# --------------------------------------------------

query = """
WITH site_records AS (

    SELECT
        2024 AS data_year,

        TRIM(CAST("State Code" AS VARCHAR))
            AS state_code,

        TRIM(CAST("County Code" AS VARCHAR))
            AS county_code,

        TRIM(CAST("Site Num" AS VARCHAR))
            AS site_num,

        TRY_CAST("Date Local" AS DATE)
            AS observation_date,

        COUNT(*) AS records

    FROM read_parquet(?)

    GROUP BY 1, 2, 3, 4, 5

    UNION ALL

    SELECT
        2025 AS data_year,

        TRIM(CAST("State Code" AS VARCHAR))
            AS state_code,

        TRIM(CAST("County Code" AS VARCHAR))
            AS county_code,

        TRIM(CAST("Site Num" AS VARCHAR))
            AS site_num,

        TRY_CAST("Date Local" AS DATE)
            AS observation_date,

        COUNT(*) AS records

    FROM read_parquet(?)

    GROUP BY 1, 2, 3, 4, 5
),

site_summary AS (

    SELECT
        data_year,
        state_code,
        county_code,
        site_num,

        MIN(observation_date) AS first_date,

        MAX(observation_date) AS last_date,

        COUNT(DISTINCT observation_date)
            AS days_with_records,

        COUNT(
            DISTINCT EXTRACT(
                MONTH FROM observation_date
            )
        ) AS months_with_records,

        SUM(records) AS total_records,

        COUNT(*) FILTER (
            WHERE observation_date IS NULL
        ) AS records_with_invalid_local_date

    FROM site_records

    GROUP BY 1, 2, 3, 4
)

SELECT *
FROM site_summary
ORDER BY
    data_year,
    state_code,
    county_code,
    site_num
"""

results = connection.execute(
    query,
    [parquet_2024, parquet_2025],
).df()

# --------------------------------------------------
# 4. Identify sites present in only one year
# --------------------------------------------------

site_keys = [
    "state_code",
    "county_code",
    "site_num",
]

sites_2024 = set(
    map(
        tuple,
        results.loc[
            results["data_year"] == 2024,
            site_keys,
        ].drop_duplicates().to_numpy(),
    )
)

sites_2025 = set(
    map(
        tuple,
        results.loc[
            results["data_year"] == 2025,
            site_keys,
        ].drop_duplicates().to_numpy(),
    )
)

year_specific = results[
    results.apply(
        lambda row: (
            (
                row["data_year"] == 2024
                and (
                    row["state_code"],
                    row["county_code"],
                    row["site_num"],
                ) not in sites_2025
            )
            or
            (
                row["data_year"] == 2025
                and (
                    row["state_code"],
                    row["county_code"],
                    row["site_num"],
                ) not in sites_2024
            )
        ),
        axis=1,
    )
].copy()

# --------------------------------------------------
# 5. Validate local-date year boundaries
# --------------------------------------------------

print("\n========== LOCAL DATE VALIDATION ==========")

print(
    "Records with invalid local dates:",
    int(results["records_with_invalid_local_date"].sum()),
)

for year in (2024, 2025):
    year_data = results[
        results["data_year"] == year
    ]

    invalid_year_sites = year_data[
        (
            year_data["first_date"].notna()
            & (
                year_data["first_date"].dt.year != year
            )
        )
        |
        (
            year_data["last_date"].notna()
            & (
                year_data["last_date"].dt.year != year
            )
        )
    ]

    print(
        f"Sites with local dates outside {year}: "
        f"{len(invalid_year_sites)}"
    )

# --------------------------------------------------
# 6. Display year-specific site coverage
# --------------------------------------------------

print("\n========== YEAR-SPECIFIC SITE COVERAGE ==========")

print(f"Sites listed: {len(year_specific)}")

display_columns = [
    "data_year",
    "state_code",
    "county_code",
    "site_num",
    "first_date",
    "last_date",
    "days_with_records",
    "months_with_records",
    "total_records",
    "records_with_invalid_local_date",
]

print(
    year_specific[display_columns].to_string(
        index=False
    )
)

# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

year_specific.to_csv(
    output_file,
    index=False,
)

print(f"\nSaved detailed results to: {output_file}")

# --------------------------------------------------
# 8. Close connection
# --------------------------------------------------

connection.close()

