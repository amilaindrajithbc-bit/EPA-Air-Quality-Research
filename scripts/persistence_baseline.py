
from pathlib import Path
import duckdb
import math

ROOT = Path(r"D:\EPA_Air_Quality_Research")
DATA = ROOT / "data" / "processed" / "parquet_2025" / "*.parquet"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
source = str(DATA).replace("\\", "/")

print("Building 2025 persistence baseline...")
print("Only exact one-hour pairs will be evaluated.")

# A previous row is accepted only when it is exactly one hour earlier.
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
        y AS actual,
        previous_y AS predicted
    FROM ordered
    WHERE previous_ts IS NOT NULL
      AND EPOCH(ts - previous_ts) = 3600
      AND previous_y IS NOT NULL
""")

result = con.execute("""
    SELECT
        COUNT(*) AS evaluated_pairs,
        AVG(ABS(actual - predicted)) AS mae,
        SQRT(AVG(POWER(actual - predicted, 2))) AS rmse,
        AVG(actual) AS mean_actual,
        SUM(POWER(actual - predicted, 2)) AS sse,
        SUM(POWER(actual - mean_actual, 2)) AS sst
    FROM (
        SELECT *,
            AVG(actual) OVER () AS mean_actual
        FROM valid_pairs
    ) p
""").fetchone()

count, mae, rmse, mean_actual, sse, sst = result

if count == 0:
    raise RuntimeError("No valid one-hour pairs were found.")

r2 = 1 - sse / sst if sst else float("nan")

report = (
    "2025 PERSISTENCE BASELINE\n"
    "Prediction: previous observation exactly one hour earlier\n"
    "Series: State + County + Site + Parameter + POC\n"
    "Negative measurements: retained for this initial diagnostic\n\n"
    f"Evaluated pairs: {count:,}\n"
    f"MAE: {mae:.6f}\n"
    f"RMSE: {rmse:.6f}\n"
    f"R2: {r2:.6f}\n"
)

print("\n" + report)

path = REPORTS / "persistence_baseline_2025.txt"
path.write_text(report, encoding="utf-8")
print(f"Saved: {path}")
