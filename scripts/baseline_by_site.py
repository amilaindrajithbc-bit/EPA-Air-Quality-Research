
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")
DATA = ROOT / "data" / "processed" / "parquet_2025" / "*.parquet"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
source = str(DATA).replace("\\", "/")

con.execute(f"""
    CREATE OR REPLACE TEMP VIEW valid_pairs AS
    WITH parsed AS (
        SELECT
            "State Code" AS state_code,
            "County Code" AS county_code,
            "Site Num" AS site_num,
            "Parameter Code" AS parameter_code,
            "POC" AS poc,
            TRY_CAST("Date GMT" AS DATE) AS obs_date,
            TRY_CAST("Time GMT" AS TIME) AS obs_time,
            TRY_CAST("Sample Measurement" AS DOUBLE) AS y
        FROM read_parquet('{source}')
        WHERE "Parameter Code" = '88101'
    ),
    ordered AS (
        SELECT *,
            CAST(obs_date AS TIMESTAMP)
                + EPOCH(obs_time) * INTERVAL '1 second' AS ts,
            LAG(
                CAST(obs_date AS TIMESTAMP)
                    + EPOCH(obs_time) * INTERVAL '1 second'
            ) OVER (
                PARTITION BY
                    state_code, county_code, site_num,
                    parameter_code, poc
                ORDER BY obs_date, obs_time
            ) AS previous_ts,
            LAG(y) OVER (
                PARTITION BY
                    state_code, county_code, site_num,
                    parameter_code, poc
                ORDER BY obs_date, obs_time
            ) AS previous_y
        FROM parsed
        WHERE obs_date IS NOT NULL
          AND obs_time IS NOT NULL
          AND y IS NOT NULL
    )
    SELECT
        state_code, county_code, site_num, poc,
        y AS actual,
        previous_y AS predicted
    FROM ordered
    WHERE previous_ts IS NOT NULL
      AND EPOCH(ts - previous_ts) = 3600
      AND previous_y IS NOT NULL
""")

# Calculate errors per physical site, pooling its POCs.
con.execute("""
    CREATE OR REPLACE TEMP VIEW site_metrics AS
    SELECT
        state_code,
        county_code,
        site_num,
        COUNT(*) AS evaluated_pairs,
        AVG(ABS(actual - predicted)) AS mae,
        SQRT(AVG(POWER(actual - predicted, 2))) AS rmse
    FROM valid_pairs
    GROUP BY state_code, county_code, site_num
    HAVING COUNT(*) >= 100
""")

summary = con.execute("""
    SELECT
        COUNT(*) AS sites_evaluated,
        SUM(evaluated_pairs) AS pairs_in_sites,
        MEDIAN(mae) AS median_site_mae,
        QUANTILE_CONT(mae, 0.25) AS q1_site_mae,
        QUANTILE_CONT(mae, 0.75) AS q3_site_mae,
        MEDIAN(rmse) AS median_site_rmse,
        MIN(mae) AS minimum_site_mae,
        MAX(mae) AS maximum_site_mae
    FROM site_metrics
""").fetchdf()

print("\nSITE-LEVEL BASELINE SUMMARY")
print(summary.to_string(index=False))

site_path = REPORTS / "baseline_site_metrics_2025.csv"
con.execute(f"""
    COPY (
        SELECT *
        FROM site_metrics
        ORDER BY mae DESC
    ) TO '{str(site_path).replace(chr(92), '/')}' (HEADER, DELIMITER ',')
""")

summary_path = REPORTS / "baseline_site_summary_2025.txt"
summary_path.write_text(
    summary.to_string(index=False),
    encoding="utf-8"
)

print(f"\nSite metrics saved to: {site_path}")
print(f"Summary saved to: {summary_path}")
