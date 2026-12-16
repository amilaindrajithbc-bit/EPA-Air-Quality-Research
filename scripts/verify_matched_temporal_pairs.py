
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILES = {
    "2024": ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    "2025": ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
}

con = duckdb.connect()

for year, file in FILES.items():

    print("\n" + "=" * 65)
    print(f"TEMPORAL PAIR VERIFICATION: {year}")
    print("=" * 65)

    if not file.exists():
        raise FileNotFoundError(file)

    source = file.as_posix()

    query = f"""
    WITH parsed AS (
        SELECT
            "State Code" AS state_code,
            "County Code" AS county_code,
            "Site Num" AS site_num,
            "POC" AS poc,

            TRY_CAST("Date GMT" AS DATE) AS obs_date,
            TRY_CAST("Time GMT" AS TIME) AS obs_time,
            TRY_CAST("Sample Measurement" AS DOUBLE) AS measurement

        FROM read_parquet('{source}')
        WHERE "Parameter Code" = '88101'
    ),

    observations AS (
        SELECT *,
            CAST(obs_date AS TIMESTAMP)
            + EPOCH(obs_time) * INTERVAL '1 second' AS ts
        FROM parsed
        WHERE obs_date IS NOT NULL
          AND obs_time IS NOT NULL
          AND measurement IS NOT NULL
    ),

    duplicates AS (
        SELECT
            state_code,
            county_code,
            site_num,
            poc,
            ts,
            COUNT(*) AS n
        FROM observations
        GROUP BY ALL
        HAVING COUNT(*) > 1
    ),

    pairs AS (
        SELECT
            current.state_code,
            current.county_code,
            current.site_num,
            current.poc,
            current.ts,
            current.measurement AS target_value,
            previous.measurement AS lag_value

        FROM observations current

        INNER JOIN observations previous
            ON current.state_code = previous.state_code
            AND current.county_code = previous.county_code
            AND current.site_num = previous.site_num
            AND current.poc = previous.poc
            AND current.ts - previous.ts = INTERVAL '1 hour'
    )

    SELECT
        (SELECT COUNT(*) FROM observations) AS valid_observations,

        (SELECT COUNT(*) FROM duplicates) AS duplicate_groups,

        (SELECT COALESCE(SUM(n - 1), 0)
         FROM duplicates) AS excess_duplicate_rows,

        (SELECT COUNT(*) FROM pairs) AS exact_hour_pairs,

        (SELECT COUNT(*) FROM pairs
         WHERE target_value < 0 OR lag_value < 0)
         AS negative_pairs,

        (SELECT COUNT(*) FROM pairs
         WHERE target_value >= 0 AND lag_value >= 0)
         AS primary_eligible_pairs

    """

    result = con.execute(query).fetchone()

    labels = [
        "Valid observations",
        "Duplicate timestamp groups",
        "Excess duplicate rows",
        "Exact one-hour pairs",
        "Pairs containing negative values",
        "Primary eligible pairs",
    ]

    for label, value in zip(labels, result):
        print(f"{label}: {value:,}")

con.close()
