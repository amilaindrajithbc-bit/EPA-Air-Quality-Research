from pathlib import Path
import sys

import duckdb


# ---------------------------------------------------------
# 1. PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data" / "processed" / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

MANIFEST = (
    ROOT / "data" / "processed" / "spatial_split"
    / "site_split_2024.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "spatial_sensitivity"
)

REPORT_DIR = ROOT / "reports" / "data_quality_audit"


# Include active request-exclusion codes and legacy codes
# that may still appear in older data.
REQUEST_EXCLUSION_CODES = [
    "E", "RU",
    "RA", "RB", "RC", "RD", "RE",
    "RF", "RG", "RH", "RI", "RJ",
    "RK", "RL", "RM", "RN", "RO",
    "RP", "RQ", "RR", "RS", "RT",
]


def main():

    print("=" * 70)
    print("BUILD SPATIAL SENSITIVITY DATASET")
    print("=" * 70)

    if not SOURCE.exists():
        raise FileNotFoundError(f"Source not found: {SOURCE}")

    if not MANIFEST.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    source_path = str(SOURCE).replace("\\", "/").replace("'", "''")
    manifest_path = str(MANIFEST).replace("\\", "/").replace("'", "''")

    con = duckdb.connect()
    con.execute("SET threads = 4")

    print("\nReading source schema...", flush=True)

    con.execute(f"""
        CREATE VIEW source_data AS
        SELECT *
        FROM read_parquet('{source_path}')
    """)

    con.execute(f"""
        CREATE VIEW manifest AS
        SELECT *
        FROM read_csv_auto(
            '{manifest_path}',
            header = true,
            all_varchar = true
        )
    """)

    source_cols = [
        row[0] for row in con.execute(
            "DESCRIBE source_data"
        ).fetchall()
    ]

    manifest_cols = [
        row[0] for row in con.execute(
            "DESCRIBE manifest"
        ).fetchall()
    ]

    def find_col(columns, candidates, label):
        lookup = {
            "".join(ch.lower() for ch in c if ch.isalnum()): c
            for c in columns
        }

        for candidate in candidates:
            key = "".join(
                ch.lower() for ch in candidate if ch.isalnum()
            )
            if key in lookup:
                return lookup[key]

        raise ValueError(
            f"Cannot identify {label}.\n"
            f"Available columns: {columns}"
        )

    def q(name):
        return '"' + name.replace('"', '""') + '"'

    def num_key(name):
        return (
            "TRY_CAST(TRIM(CAST("
            + q(name)
            + " AS VARCHAR)) AS BIGINT)"
        )

    # Source columns
    state = find_col(
        source_cols, ["State Code", "State_Code"], "state code"
    )
    county = find_col(
        source_cols, ["County Code", "County_Code"], "county code"
    )
    site = find_col(
        source_cols, ["Site Num", "Site Number", "Site_Num"], "site number"
    )
    measurement = find_col(
        source_cols,
        ["Sample Measurement", "Arithmetic Mean"],
        "PM2.5 measurement"
    )
    qualifier = find_col(
        source_cols, ["Qualifier"], "qualifier"
    )
    latitude = find_col(
        source_cols, ["Latitude", "Latitude Measure"], "latitude"
    )
    longitude = find_col(
        source_cols, ["Longitude", "Longitude Measure"], "longitude"
    )
    date_col = find_col(
        source_cols, ["Date Local", "Date_Local"], "local date"
    )
    time_col = find_col(
        source_cols, ["Time Local", "Time_Local"], "local time"
    )

    # Manifest columns
    m_state = find_col(
        manifest_cols,
        ["State Code", "State_Code", "state_code"],
        "manifest state code"
    )
    m_county = find_col(
        manifest_cols,
        ["County Code", "County_Code", "county_code"],
        "manifest county code"
    )
    m_site = find_col(
        manifest_cols,
        ["Site Num", "Site Number", "Site_Num", "site_num"],
        "manifest site number"
    )
    m_split = find_col(
        manifest_cols,
        ["spatial_split", "split", "partition"],
        "manifest split"
    )

    # Normalize site keys to avoid zero-padding mismatches.
    con.execute(f"""
        CREATE TEMP VIEW manifest_normalized AS
        SELECT
            {num_key(m_state)} AS state_key,
            {num_key(m_county)} AS county_key,
            {num_key(m_site)} AS site_key,
            LOWER(TRIM(CAST({q(m_split)} AS VARCHAR))) AS split_raw
        FROM manifest
    """)

    con.execute(f"""
        CREATE TEMP VIEW source_normalized AS
        SELECT
            *,
            {num_key(state)} AS state_key,
            {num_key(county)} AS county_key,
            {num_key(site)} AS site_key,
            TRY_CAST({q(measurement)} AS DOUBLE) AS target_pm25,
            TRY_CAST({q(latitude)} AS DOUBLE) AS latitude_numeric,
            TRY_CAST({q(longitude)} AS DOUBLE) AS longitude_numeric,
            TRY_CAST(TRIM(CAST({q(date_col)} AS VARCHAR)) AS DATE)
                AS date_value,
            TRY_CAST(TRIM(CAST({q(time_col)} AS VARCHAR)) AS TIME)
                AS time_value,
            UPPER(TRIM(COALESCE(
                CAST({q(qualifier)} AS VARCHAR), ''
            ))) AS qualifier_text
        FROM source_data
    """)

    con.execute("""
        CREATE TEMP VIEW joined AS
        SELECT
            s.*,
            CASE
                WHEN m.split_raw IN ('train', 'training') THEN 'train'
                WHEN m.split_raw IN (
                    'test', 'testing', 'holdout', 'heldout'
                ) THEN 'test'
                ELSE NULL
            END AS spatial_split
        FROM source_normalized s
        LEFT JOIN manifest_normalized m
          ON s.state_key = m.state_key
         AND s.county_key = m.county_key
         AND s.site_key = m.site_key
    """)

    # Exact token matching prevents accidental partial matches.
    con.execute(r"""
        CREATE TEMP VIEW classified AS
        SELECT
            *,
            regexp_split_to_array(
                regexp_replace(qualifier_text, '[,;|]+', ' ', 'g'),
                '\s+'
            ) AS qualifier_tokens
        FROM joined
    """)

    code_sql = "[" + ", ".join(
        f"'{code}'" for code in REQUEST_EXCLUSION_CODES
    ) + "]"

    con.execute(f"""
        CREATE TEMP VIEW eligible AS
        SELECT
            *,
            list_has_any(
                qualifier_tokens,
                {code_sql}
            ) AS has_request_exclusion
        FROM classified
        WHERE
            target_pm25 IS NOT NULL
            AND target_pm25 >= 0
            AND date_value IS NOT NULL
            AND time_value IS NOT NULL
            AND latitude_numeric BETWEEN -90 AND 90
            AND longitude_numeric BETWEEN -180 AND 180
            AND spatial_split IS NOT NULL
    """)

    # Audit before creating output files.
    total = con.execute(
        "SELECT COUNT(*) FROM eligible"
    ).fetchone()[0]

    flagged = con.execute("""
        SELECT COUNT(*)
        FROM eligible
        WHERE has_request_exclusion
    """).fetchone()[0]

    print(f"\nEligible rows before exclusion: {total:,}")
    print(f"Rows flagged for exclusion: {flagged:,}")
    print(
        "Flagged percentage: "
        f"{100 * flagged / total:.4f}%"
        if total else "Flagged percentage: N/A"
    )

    # Keep all non-qualifier predictors consistent with the
    # spatial methodology: time-derived features and coordinates.
    # Site identifiers are retained for audit/grouped evaluation,
    # not as model predictors.
    con.execute("""
        CREATE TEMP VIEW sensitivity AS
        SELECT
            target_pm25,
            EXTRACT(HOUR FROM time_value)::INTEGER AS hour,
            (EXTRACT(DOW FROM date_value)::INTEGER + 6) % 7
                AS day_of_week,
            EXTRACT(MONTH FROM date_value)::INTEGER AS month,
            latitude_numeric AS latitude,
            longitude_numeric AS longitude,
            state_key,
            county_key,
            site_key,
            spatial_split
        FROM eligible
        WHERE NOT has_request_exclusion
    """)

    # Save train and test as separate new Parquet files.
    train_path = str(
        OUTPUT_DIR / "spatial_train_2024_sensitivity.parquet"
    ).replace("\\", "/").replace("'", "''")

    test_path = str(
        OUTPUT_DIR / "spatial_test_2024_sensitivity.parquet"
    ).replace("\\", "/").replace("'", "''")

    print("\nWriting sensitivity training dataset...", flush=True)

    con.execute(f"""
        COPY (
            SELECT *
            FROM sensitivity
            WHERE spatial_split = 'train'
        )
        TO '{train_path}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    print("Writing sensitivity testing dataset...", flush=True)

    con.execute(f"""
        COPY (
            SELECT *
            FROM sensitivity
            WHERE spatial_split = 'test'
        )
        TO '{test_path}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # Save a reproducible population summary.
    summary = con.execute("""
        SELECT
            spatial_split,
            COUNT(*) AS rows_before_exclusion,
            COUNT(*) FILTER (
                WHERE has_request_exclusion
            ) AS excluded_rows,
            COUNT(*) FILTER (
                WHERE NOT has_request_exclusion
            ) AS rows_after_exclusion
        FROM eligible
        GROUP BY spatial_split

        UNION ALL

        SELECT
            'overall' AS spatial_split,
            COUNT(*) AS rows_before_exclusion,
            COUNT(*) FILTER (
                WHERE has_request_exclusion
            ) AS excluded_rows,
            COUNT(*) FILTER (
                WHERE NOT has_request_exclusion
            ) AS rows_after_exclusion
        FROM eligible
    """).df()

    summary_path = (
        REPORT_DIR / "spatial_sensitivity_population_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    print("\nPopulation summary:")
    print(summary.to_string(index=False))

    print("\nCreated files:")
    print(OUTPUT_DIR / "spatial_train_2024_sensitivity.parquet")
    print(OUTPUT_DIR / "spatial_test_2024_sensitivity.parquet")
    print(summary_path)

    print(
        "\nIMPORTANT: These are new sensitivity datasets. "
        "Your original spatial train/test files were not changed."
    )

    con.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)