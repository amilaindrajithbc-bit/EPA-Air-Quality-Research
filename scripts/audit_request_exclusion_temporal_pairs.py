
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

DATA_DIR = ROOT / "data" / "processed" / "method_filtered"

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "data_quality_audit"
    / "request_exclusion_temporal_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. INPUT FILES
# ============================================================

FILES = {
    2024: DATA_DIR / "pm25_2024_method_filtered.parquet",
    2025: DATA_DIR / "pm25_2025_method_filtered.parquet",
}


# ============================================================
# 3. REQUEST EXCLUSION QUALIFIER CODES
# ============================================================

REQUEST_EXCLUSION_CODES = [
    "RA", "RB", "RC", "RD", "RE",
    "RF", "RG", "RH", "RI", "RJ",
    "RK", "RL", "RM", "RN", "RO",
    "RP", "RQ", "RR", "RS", "RT",
]


# ============================================================
# 4. AUDIT ONE YEAR
# ============================================================

def audit_year(con, year, file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    print(f"\nAuditing temporal pairs for {year}...")
    print(f"Input: {file_path.name}")

    source = (
        str(file_path)
        .replace("\\", "/")
        .replace("'", "''")
    )

    codes_sql = ", ".join(
        f"'{code}'" for code in REQUEST_EXCLUSION_CODES
    )

    query = f"""
        WITH observations AS (
            SELECT
                TRIM(CAST("State Code" AS VARCHAR))
                    AS state_code,

                TRIM(CAST("County Code" AS VARCHAR))
                    AS county_code,

                TRIM(CAST("Site Num" AS VARCHAR))
                    AS site_num,

                TRIM(CAST("Parameter Code" AS VARCHAR))
                    AS parameter_code,

                TRIM(CAST("POC" AS VARCHAR))
                    AS poc,

                TRY_CAST(
                    CONCAT(
                        TRIM(CAST("Date GMT" AS VARCHAR)),
                        ' ',
                        TRIM(CAST("Time GMT" AS VARCHAR))
                    ) AS TIMESTAMP
                ) AS observation_time,

                TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) AS measurement,

                CASE
                    WHEN UPPER(
                        TRIM(CAST("Qualifier" AS VARCHAR))
                    ) IN ({codes_sql})
                    THEN 1
                    ELSE 0
                END AS has_request_exclusion

            FROM read_parquet('{source}')

            WHERE TRY_CAST(
                "Parameter Code" AS INTEGER
            ) = 88101
        ),

        temporal_pairs AS (
            SELECT
                current.state_code,
                current.county_code,
                current.site_num,
                current.parameter_code,
                current.poc,

                current.observation_time AS target_time,

                current.measurement AS target_measurement,
                previous.measurement AS lag_measurement,

                current.has_request_exclusion
                    AS target_request_exclusion,

                previous.has_request_exclusion
                    AS lag_request_exclusion

            FROM observations AS current

            INNER JOIN observations AS previous

                ON current.state_code = previous.state_code
                AND current.county_code = previous.county_code
                AND current.site_num = previous.site_num
                AND current.parameter_code = previous.parameter_code
                AND current.poc = previous.poc

                AND previous.observation_time =
                    current.observation_time
                    - INTERVAL '1 hour'

            WHERE current.observation_time IS NOT NULL
              AND previous.observation_time IS NOT NULL

              AND current.observation_time >=
                    TIMESTAMP '{year}-01-01 00:00:00'

              AND current.observation_time <
                    TIMESTAMP '{year + 1}-01-01 00:00:00'
        )

        SELECT
            COUNT(*) AS exact_one_hour_pairs,

            SUM(target_request_exclusion)
                AS target_flagged_pairs,

            SUM(lag_request_exclusion)
                AS lag_flagged_pairs,

            SUM(
                CASE
                    WHEN target_request_exclusion = 1
                      OR lag_request_exclusion = 1
                    THEN 1 ELSE 0
                END
            ) AS either_observation_flagged_pairs,

            SUM(
                CASE
                    WHEN target_request_exclusion = 1
                     AND lag_request_exclusion = 1
                    THEN 1 ELSE 0
                END
            ) AS both_observations_flagged_pairs,

            SUM(
                CASE
                    WHEN target_request_exclusion = 1
                     AND target_measurement < 0
                    THEN 1 ELSE 0
                END
            ) AS flagged_negative_targets,

            SUM(
                CASE
                    WHEN lag_request_exclusion = 1
                     AND lag_measurement < 0
                    THEN 1 ELSE 0
                END
            ) AS flagged_negative_lags,

            SUM(
                CASE
                    WHEN target_request_exclusion = 1
                     AND target_measurement IS NOT NULL
                    THEN 1 ELSE 0
                END
            ) AS flagged_targets_with_measurements,

            SUM(
                CASE
                    WHEN lag_request_exclusion = 1
                     AND lag_measurement IS NOT NULL
                    THEN 1 ELSE 0
                END
            ) AS flagged_lags_with_measurements

        FROM temporal_pairs
    """

    annual = con.execute(query).df()
    annual.insert(0, "year", year)

    # Build a second report showing the four possible
    # combinations of flagged and unflagged target/lag rows.
    combination_query = f"""
        WITH observations AS (
            SELECT
                TRIM(CAST("State Code" AS VARCHAR))
                    AS state_code,

                TRIM(CAST("County Code" AS VARCHAR))
                    AS county_code,

                TRIM(CAST("Site Num" AS VARCHAR))
                    AS site_num,

                TRIM(CAST("Parameter Code" AS VARCHAR))
                    AS parameter_code,

                TRIM(CAST("POC" AS VARCHAR))
                    AS poc,

                TRY_CAST(
                    CONCAT(
                        TRIM(CAST("Date GMT" AS VARCHAR)),
                        ' ',
                        TRIM(CAST("Time GMT" AS VARCHAR))
                    ) AS TIMESTAMP
                ) AS observation_time,

                TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) AS measurement,

                CASE
                    WHEN UPPER(
                        TRIM(CAST("Qualifier" AS VARCHAR))
                    ) IN ({codes_sql})
                    THEN 1
                    ELSE 0
                END AS has_request_exclusion

            FROM read_parquet('{source}')

            WHERE TRY_CAST(
                "Parameter Code" AS INTEGER
            ) = 88101
        ),

        pairs AS (
            SELECT
                current.has_request_exclusion
                    AS target_flagged,

                previous.has_request_exclusion
                    AS lag_flagged,

                current.measurement AS target_measurement,
                previous.measurement AS lag_measurement

            FROM observations AS current

            INNER JOIN observations AS previous

                ON current.state_code = previous.state_code
                AND current.county_code = previous.county_code
                AND current.site_num = previous.site_num
                AND current.parameter_code = previous.parameter_code
                AND current.poc = previous.poc

                AND previous.observation_time =
                    current.observation_time
                    - INTERVAL '1 hour'

            WHERE current.observation_time IS NOT NULL
              AND previous.observation_time IS NOT NULL

              AND current.observation_time >=
                    TIMESTAMP '{year}-01-01 00:00:00'

              AND current.observation_time <
                    TIMESTAMP '{year + 1}-01-01 00:00:00'
        )

        SELECT
            {year} AS year,

            target_flagged,
            lag_flagged,

            COUNT(*) AS pair_count,

            SUM(
                CASE
                    WHEN target_measurement < 0
                    THEN 1 ELSE 0
                END
            ) AS negative_target_count,

            SUM(
                CASE
                    WHEN lag_measurement < 0
                    THEN 1 ELSE 0
                END
            ) AS negative_lag_count

        FROM pairs

        GROUP BY target_flagged, lag_flagged

        ORDER BY target_flagged, lag_flagged
    """

    combinations = con.execute(combination_query).df()

    # Save annual results.
    annual_file = (
        OUTPUT_DIR / f"request_exclusion_temporal_{year}.csv"
    )

    annual.to_csv(annual_file, index=False)

    combinations_file = (
        OUTPUT_DIR
        / f"request_exclusion_pair_combinations_{year}.csv"
    )

    combinations.to_csv(
        combinations_file,
        index=False,
    )

    print(f"\nAnnual report saved: {annual_file}")
    print(f"Combination report saved: {combinations_file}")

    print("\nAnnual summary:")
    print(annual.to_string(index=False))

    print("\nTarget/lag flag combinations:")
    print(combinations.to_string(index=False))

    return annual, combinations


# ============================================================
# 5. MAIN
# ============================================================

def main():

    annual_results = []
    combination_results = []

    con = duckdb.connect()

    try:
        for year, file_path in FILES.items():

            annual, combinations = audit_year(
                con,
                year,
                file_path,
            )

            annual_results.append(annual)
            combination_results.append(combinations)

    finally:
        con.close()

    # Save combined reports.
    annual_all = pd.concat(
        annual_results,
        ignore_index=True,
    )

    combinations_all = pd.concat(
        combination_results,
        ignore_index=True,
    )

    annual_all.to_csv(
        OUTPUT_DIR / "request_exclusion_temporal_all_years.csv",
        index=False,
    )

    combinations_all.to_csv(
        OUTPUT_DIR / "request_exclusion_pair_combinations_all_years.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("TEMPORAL REQUEST EXCLUSION AUDIT COMPLETED")
    print("=" * 70)

    print(
        "\nAll reports saved under:\n"
        f"{OUTPUT_DIR}"
    )

    print(
        "\nNo source Parquet files were modified."
    )


if __name__ == "__main__":
    main()
