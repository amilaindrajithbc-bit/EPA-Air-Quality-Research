
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

TRAIN_FILE = (
    ROOT / "data/processed/matched_temporal_dataset/"
    "matched_train_2024.parquet"
)

con = duckdb.connect()
con.execute("SET memory_limit = '8GB'")
con.execute("SET threads = 4")

path = TRAIN_FILE.as_posix().replace("'", "''")

try:

    # --------------------------------------------------------
    # 1. Qualifier distribution for extreme observations
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("EXTREME OBSERVATIONS: QUALIFIER DISTRIBUTION")
    print("=" * 75)

    result = con.execute(f"""
        SELECT
            target_qualifier,
            lag_qualifier,
            COUNT(*) AS observations,
            MIN(target_pm25) AS minimum_pm25,
            MAX(target_pm25) AS maximum_pm25,
            AVG(target_pm25) AS mean_pm25

        FROM read_parquet('{path}')

        WHERE target_pm25 >= 100

        GROUP BY
            target_qualifier,
            lag_qualifier

        ORDER BY observations DESC
    """).fetchdf()

    print(result.to_string(index=False))

    # --------------------------------------------------------
    # 2. Method distribution
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("EXTREME OBSERVATIONS: METHOD DISTRIBUTION")
    print("=" * 75)

    result = con.execute(f"""
        SELECT
            target_method_code,
            lag_method_code,
            COUNT(*) AS observations,
            COUNT(DISTINCT
                state_code || '-' ||
                county_code || '-' ||
                site_num
            ) AS physical_sites,
            MIN(target_pm25) AS minimum_pm25,
            MAX(target_pm25) AS maximum_pm25,
            AVG(target_pm25) AS mean_pm25

        FROM read_parquet('{path}')

        WHERE target_pm25 >= 100

        GROUP BY
            target_method_code,
            lag_method_code

        ORDER BY observations DESC
    """).fetchdf()

    print(result.to_string(index=False))

    # --------------------------------------------------------
    # 3. Extreme observations by date
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("EXTREME OBSERVATIONS BY GMT DATE")
    print("=" * 75)

    result = con.execute(f"""
        SELECT
            CAST(target_timestamp_gmt AS DATE) AS gmt_date,

            COUNT(*) AS observations,

            COUNT(DISTINCT
                state_code || '-' ||
                county_code || '-' ||
                site_num
            ) AS physical_sites,

            MAX(target_pm25) AS maximum_pm25

        FROM read_parquet('{path}')

        WHERE target_pm25 >= 500

        GROUP BY 1

        ORDER BY observations DESC, maximum_pm25 DESC
    """).fetchdf()

    print(result.to_string(index=False))

    # --------------------------------------------------------
    # 4. Detailed records above 500
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("DETAILED OBSERVATIONS ABOVE 500")
    print("=" * 75)

    result = con.execute(f"""
        SELECT
            state_code,
            county_code,
            site_num,
            poc,
            target_timestamp_gmt,
            target_pm25,
            lag_pm25,
            target_qualifier,
            lag_qualifier,
            target_method_code,
            lag_method_code

        FROM read_parquet('{path}')

        WHERE target_pm25 >= 500

        ORDER BY target_pm25 DESC
    """).fetchdf()

    print(result.to_string(index=False))

finally:
    con.close()
