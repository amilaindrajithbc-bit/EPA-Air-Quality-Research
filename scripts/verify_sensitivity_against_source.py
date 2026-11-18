
"""
Independent verification of the EPA PM2.5 spatial sensitivity datasets.

Run from the project root:
    python -u scripts\verify_sensitivity_against_source.py

The script:
1. Reconstructs the eligible 2024 source population.
2. Applies the configured qualifier exclusion list.
3. Reconstructs the expected sensitivity population.
4. Compares source-derived feature/site group counts with saved files.
5. Checks row counts, targets, schemas, and site separation.
6. Saves a verification report.

It does not modify the source or Parquet datasets.

IMPORTANT:
The qualifier list reproduces the current project configuration.
It does not independently establish that every code is officially
classified by EPA as a request-exclusion code.
"""

from pathlib import Path
import sys
import duckdb


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data" / "processed" / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

MANIFEST = (
    ROOT / "data" / "processed" / "spatial_split"
    / "site_split_2024.csv"
)

PRIMARY_TRAIN = (
    ROOT / "data" / "processed" / "spatial_dataset"
    / "spatial_train_2024.parquet"
)

PRIMARY_TEST = (
    ROOT / "data" / "processed" / "spatial_dataset"
    / "spatial_test_2024.parquet"
)

SENSITIVITY_TRAIN = (
    ROOT / "data" / "processed" / "spatial_sensitivity"
    / "spatial_train_2024_sensitivity.parquet"
)

SENSITIVITY_TEST = (
    ROOT / "data" / "processed" / "spatial_sensitivity"
    / "spatial_test_2024_sensitivity.parquet"
)

REPORT = (
    ROOT / "reports" / "data_quality_audit"
    / "sensitivity_source_verification.txt"
)


# ============================================================
# 2. CURRENT PROJECT QUALIFIER CONFIGURATION
# ============================================================

REQUEST_EXCLUSION_CODES = [
    "RA", "RB", "RC", "RD", "RE",
    "RF", "RG", "RH", "RI", "RJ",
    "RK", "RL", "RM", "RN", "RO",
    "RP", "RQ", "RR", "RS", "RT",
    "E", "RU",
]


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def sql_path(path):
    """Format a Windows path safely for DuckDB."""
    return str(path).replace("\\", "/").replace("'", "''")


def quote_identifier(name):
    """Quote a SQL column identifier."""
    return '"' + str(name).replace('"', '""') + '"'


def normalize_name(name):
    """Normalize column names for matching."""
    return "".join(
        char.lower()
        for char in str(name)
        if char.isalnum()
    )


def find_column(columns, candidates, description):
    """Find a column using accepted alternative names."""
    lookup = {
        normalize_name(column): column
        for column in columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in lookup:
            return lookup[key]

    raise ValueError(
        f"Cannot find {description}.\n"
        f"Available columns: {columns}\n"
        f"Accepted alternatives: {candidates}"
    )


def numeric_key(column_name):
    """Normalize identifiers such as '001' and '1'."""
    column = quote_identifier(column_name)

    return (
        "TRY_CAST("
        f"TRIM(CAST({column} AS VARCHAR)) "
        "AS BIGINT)"
    )


def get_columns(con, view_name):
    """Get a view's column names."""
    return [
        row[0]
        for row in con.execute(
            f"DESCRIBE {view_name}"
        ).fetchall()
    ]


def scalar(con, query):
    """Return the first value from a query."""
    return con.execute(query).fetchone()[0]


def check_files():
    """Ensure all required files exist."""
    paths = [
        SOURCE,
        MANIFEST,
        PRIMARY_TRAIN,
        PRIMARY_TEST,
        SENSITIVITY_TRAIN,
        SENSITIVITY_TEST,
    ]

    missing = [path for path in paths if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Required files are missing:\n"
            + "\n".join(str(path) for path in missing)
        )


def print_check(name, passed):
    """Print a consistent check result."""
    print(
        f"{name:57s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )


# ============================================================
# 4. MAIN
# ============================================================

def main():

    print("=" * 76)
    print("INDEPENDENT SPATIAL SENSITIVITY VERIFICATION")
    print("=" * 76)

    check_files()

    con = duckdb.connect()
    con.execute("SET threads = 4")

    # --------------------------------------------------------
    # 4.1 Register source, manifest, and saved datasets
    # --------------------------------------------------------

    con.execute(f"""
        CREATE VIEW src AS
        SELECT *
        FROM read_parquet('{sql_path(SOURCE)}')
    """)

    con.execute(f"""
        CREATE VIEW manifest AS
        SELECT *
        FROM read_csv_auto(
            '{sql_path(MANIFEST)}',
            header = true,
            all_varchar = true
        )
    """)

    for view_name, path in [
        ("primary_train", PRIMARY_TRAIN),
        ("primary_test", PRIMARY_TEST),
        ("sensitivity_train", SENSITIVITY_TRAIN),
        ("sensitivity_test", SENSITIVITY_TEST),
    ]:
        con.execute(f"""
            CREATE VIEW {view_name} AS
            SELECT *
            FROM read_parquet('{sql_path(path)}')
        """)

    source_columns = get_columns(con, "src")
    manifest_columns = get_columns(con, "manifest")

    print("\nManifest columns:")
    print(manifest_columns)

    # --------------------------------------------------------
    # 4.2 Discover source columns
    # --------------------------------------------------------

    state_col = find_column(
        source_columns,
        ["State Code", "state_code"],
        "source state code",
    )

    county_col = find_column(
        source_columns,
        ["County Code", "county_code"],
        "source county code",
    )

    site_col = find_column(
        source_columns,
        ["Site Num", "Site Number", "site_num"],
        "source site number",
    )

    measurement_col = find_column(
        source_columns,
        ["Sample Measurement"],
        "sample measurement",
    )

    qualifier_col = find_column(
        source_columns,
        ["Qualifier"],
        "qualifier",
    )

    latitude_col = find_column(
        source_columns,
        ["Latitude", "Latitude Measure"],
        "latitude",
    )

    longitude_col = find_column(
        source_columns,
        ["Longitude", "Longitude Measure"],
        "longitude",
    )

    date_col = find_column(
        source_columns,
        ["Date Local", "Date_Local"],
        "local date",
    )

    time_col = find_column(
        source_columns,
        ["Time Local", "Time_Local"],
        "local time",
    )

    # --------------------------------------------------------
    # 4.3 Discover manifest columns
    # --------------------------------------------------------

    manifest_state = find_column(
        manifest_columns,
        ["state_code", "State Code"],
        "manifest state code",
    )

    manifest_county = find_column(
        manifest_columns,
        ["county_code", "County Code"],
        "manifest county code",
    )

    manifest_site = find_column(
        manifest_columns,
        ["site_num", "Site Num", "Site Number"],
        "manifest site number",
    )

    # The actual manifest uses 'split'.
    manifest_split = find_column(
        manifest_columns,
        ["split", "spatial_split", "partition"],
        "manifest split",
    )

    print("\nSource columns identified:")
    print(f"Measurement: {measurement_col}")
    print(f"Qualifier:   {qualifier_col}")
    print(f"Date:        {date_col}")
    print(f"Time:        {time_col}")
    print(f"Split:       {manifest_split}")

    # --------------------------------------------------------
    # 4.4 Normalize manifest site identifiers
    # --------------------------------------------------------

    con.execute(f"""
        CREATE TEMP VIEW manifest_normalized AS
        SELECT
            {numeric_key(manifest_state)} AS state_key,
            {numeric_key(manifest_county)} AS county_key,
            {numeric_key(manifest_site)} AS site_key,

            LOWER(
                TRIM(
                    CAST(
                        {quote_identifier(manifest_split)}
                        AS VARCHAR
                    )
                )
            ) AS split_raw

        FROM manifest
    """)

    manifest_duplicate_keys = scalar(con, """
        SELECT COUNT(*)
        FROM (
            SELECT state_key, county_key, site_key
            FROM manifest_normalized
            GROUP BY state_key, county_key, site_key
            HAVING COUNT(*) > 1
        ) x
    """)

    manifest_conflicts = scalar(con, """
        SELECT COUNT(*)
        FROM (
            SELECT state_key, county_key, site_key
            FROM manifest_normalized
            GROUP BY state_key, county_key, site_key
            HAVING COUNT(DISTINCT split_raw) > 1
        ) x
    """)

    # --------------------------------------------------------
    # 4.5 Normalize source fields
    # --------------------------------------------------------

    con.execute(f"""
        CREATE TEMP VIEW source_normalized AS
        SELECT
            {numeric_key(state_col)} AS state_key,
            {numeric_key(county_col)} AS county_key,
            {numeric_key(site_col)} AS site_key,

            TRY_CAST(
                {quote_identifier(measurement_col)}
                AS DOUBLE
            ) AS target_pm25,

            TRY_CAST(
                {quote_identifier(latitude_col)}
                AS DOUBLE
            ) AS latitude,

            TRY_CAST(
                {quote_identifier(longitude_col)}
                AS DOUBLE
            ) AS longitude,

            TRY_CAST(
                TRIM(CAST(
                    {quote_identifier(date_col)} AS VARCHAR
                ))
                AS DATE
            ) AS local_date,

            TRY_CAST(
                TRIM(CAST(
                    {quote_identifier(time_col)} AS VARCHAR
                ))
                AS TIME
            ) AS local_time,

            UPPER(
                TRIM(
                    COALESCE(
                        CAST(
                            {quote_identifier(qualifier_col)}
                            AS VARCHAR
                        ),
                        ''
                    )
                )
            ) AS qualifier_text

        FROM src
    """)

    # --------------------------------------------------------
    # 4.6 Assign the spatial split to source rows
    # --------------------------------------------------------

    con.execute("""
        CREATE TEMP VIEW joined_source AS
        SELECT
            s.*,

            CASE
                WHEN m.split_raw IN ('train', 'training')
                    THEN 'train'

                WHEN m.split_raw IN (
                    'test', 'testing', 'holdout', 'heldout'
                )
                    THEN 'test'

                ELSE NULL
            END AS spatial_split

        FROM source_normalized s

        LEFT JOIN manifest_normalized m
          ON s.state_key = m.state_key
         AND s.county_key = m.county_key
         AND s.site_key = m.site_key
    """)

    unassigned_rows = scalar(con, """
        SELECT COUNT(*)
        FROM joined_source
        WHERE spatial_split IS NULL
    """)

    # --------------------------------------------------------
    # 4.7 Tokenize qualifier values
    # --------------------------------------------------------

    # Compare complete qualifier tokens, not substrings.
    con.execute(r"""
        CREATE TEMP VIEW tokenized_source AS
        SELECT
            *,

            regexp_split_to_array(
                regexp_replace(
                    qualifier_text,
                    '[,;|]+',
                    ' ',
                    'g'
                ),
                '\s+'
            ) AS qualifier_tokens

        FROM joined_source
    """)

    codes_sql = (
        "["
        + ", ".join(
            f"'{code}'"
            for code in REQUEST_EXCLUSION_CODES
        )
        + "]"
    )

    # --------------------------------------------------------
    # 4.8 Reconstruct eligible source records
    # --------------------------------------------------------

    con.execute(f"""
        CREATE TEMP VIEW eligible_source AS
        SELECT
            *,

            list_has_any(
                qualifier_tokens,
                {codes_sql}
            ) AS has_request_exclusion,

            EXTRACT(
                HOUR FROM local_time
            )::INTEGER AS hour,

            (
                EXTRACT(DOW FROM local_date)::INTEGER + 6
            ) % 7 AS day_of_week,

            EXTRACT(
                MONTH FROM local_date
            )::INTEGER AS month

        FROM tokenized_source

        WHERE
            target_pm25 IS NOT NULL
            AND target_pm25 >= 0

            AND local_date IS NOT NULL
            AND local_time IS NOT NULL

            AND latitude BETWEEN -90 AND 90
            AND longitude BETWEEN -180 AND 180

            AND spatial_split IN ('train', 'test')
    """)

    # --------------------------------------------------------
    # 4.9 Reconstruct expected retained sensitivity records
    # --------------------------------------------------------

    # Do not discard the qualifier flag in this internal view.
    # It is useful for auditing. The comparison below explicitly
    # selects only the actual model/data columns.

    con.execute("""
        CREATE TEMP VIEW expected_sensitivity AS
        SELECT
            target_pm25,
            hour,
            day_of_week,
            month,
            latitude,
            longitude,
            state_key,
            county_key,
            site_key,
            spatial_split,
            has_request_exclusion

        FROM eligible_source

        WHERE NOT has_request_exclusion
    """)

    # --------------------------------------------------------
    # 4.10 Combine the actual sensitivity datasets
    # --------------------------------------------------------

    con.execute("""
        CREATE TEMP VIEW actual_sensitivity AS

        SELECT
            target_pm25,
            hour,
            day_of_week,
            month,
            latitude,
            longitude,
            state_key,
            county_key,
            site_key,
            spatial_split

        FROM sensitivity_train

        UNION ALL

        SELECT
            target_pm25,
            hour,
            day_of_week,
            month,
            latitude,
            longitude,
            state_key,
            county_key,
            site_key,
            spatial_split

        FROM sensitivity_test
    """)

    # ========================================================
    # 5. ROW COUNTS AND QUALIFIER AUDIT
    # ========================================================

    print("\n" + "=" * 76)
    print("1. ROW COUNTS AND QUALIFIER AUDIT")
    print("=" * 76)

    primary_train_rows = scalar(
        con, "SELECT COUNT(*) FROM primary_train"
    )

    primary_test_rows = scalar(
        con, "SELECT COUNT(*) FROM primary_test"
    )

    sensitivity_train_rows = scalar(
        con, "SELECT COUNT(*) FROM sensitivity_train"
    )

    sensitivity_test_rows = scalar(
        con, "SELECT COUNT(*) FROM sensitivity_test"
    )

    eligible_rows = scalar(
        con, "SELECT COUNT(*) FROM eligible_source"
    )

    expected_rows = scalar(
        con, "SELECT COUNT(*) FROM expected_sensitivity"
    )

    actual_rows = scalar(
        con, "SELECT COUNT(*) FROM actual_sensitivity"
    )

    flagged_source_rows = scalar(con, """
        SELECT COUNT(*)
        FROM eligible_source
        WHERE has_request_exclusion
    """)

    # This count is from the expected retained population.
    # It should be zero because that population was filtered.
    flagged_expected_rows = scalar(con, """
        SELECT COUNT(*)
        FROM expected_sensitivity
        WHERE has_request_exclusion
    """)

    flagged_train_rows = scalar(con, """
        SELECT COUNT(*)
        FROM eligible_source
        WHERE spatial_split = 'train'
          AND has_request_exclusion
    """)

    flagged_test_rows = scalar(con, """
        SELECT COUNT(*)
        FROM eligible_source
        WHERE spatial_split = 'test'
          AND has_request_exclusion
    """)

    print(f"Primary training rows:        {primary_train_rows:,}")
    print(f"Primary testing rows:         {primary_test_rows:,}")
    print(f"Sensitivity training rows:    {sensitivity_train_rows:,}")
    print(f"Sensitivity testing rows:     {sensitivity_test_rows:,}")
    print(f"Eligible source rows:         {eligible_rows:,}")
    print(f"Expected retained rows:       {expected_rows:,}")
    print(f"Actual retained rows:         {actual_rows:,}")
    print(f"Flagged eligible source rows: {flagged_source_rows:,}")
    print(f"Flagged training rows:        {flagged_train_rows:,}")
    print(f"Flagged testing rows:         {flagged_test_rows:,}")
    print(f"Flagged expected rows:        {flagged_expected_rows:,}")

    # ========================================================
    # 6. SOURCE-TO-FILE CONTENT COMPARISON
    # ========================================================

    print("\n" + "=" * 76)
    print("2. SOURCE-TO-FILE CONTENT COMPARISON")
    print("=" * 76)

    comparison_columns = [
        "target_pm25",
        "hour",
        "day_of_week",
        "month",
        "latitude",
        "longitude",
        "state_key",
        "county_key",
        "site_key",
        "spatial_split",
    ]

    columns_sql = ", ".join(comparison_columns)

    con.execute(f"""
        CREATE TEMP VIEW expected_counts AS
        SELECT
            {columns_sql},
            COUNT(*) AS group_count

        FROM expected_sensitivity

        GROUP BY {columns_sql}
    """)

    con.execute(f"""
        CREATE TEMP VIEW actual_counts AS
        SELECT
            {columns_sql},
            COUNT(*) AS group_count

        FROM actual_sensitivity

        GROUP BY {columns_sql}
    """)

    join_condition = " AND ".join(
        f"e.{column} IS NOT DISTINCT FROM a.{column}"
        for column in comparison_columns
    )

    mismatched_groups = scalar(con, f"""
        SELECT COUNT(*)

        FROM expected_counts e

        FULL OUTER JOIN actual_counts a
          ON {join_condition}

        WHERE e.group_count IS DISTINCT FROM a.group_count
    """)

    expected_groups = scalar(
        con, "SELECT COUNT(*) FROM expected_counts"
    )

    actual_groups = scalar(
        con, "SELECT COUNT(*) FROM actual_counts"
    )

    print(f"Expected feature/site groups: {expected_groups:,}")
    print(f"Actual feature/site groups:   {actual_groups:,}")
    print(f"Mismatched groups:            {mismatched_groups:,}")

    # ========================================================
    # 7. TARGET QUALITY
    # ========================================================

    print("\n" + "=" * 76)
    print("3. TARGET QUALITY")
    print("=" * 76)

    target_quality = {}

    for view in [
        "primary_train",
        "primary_test",
        "sensitivity_train",
        "sensitivity_test",
    ]:

        stats = con.execute(f"""
            SELECT
                COUNT(*) AS rows,

                COUNT(*) FILTER (
                    WHERE target_pm25 IS NULL
                ) AS missing_targets,

                COUNT(*) FILTER (
                    WHERE target_pm25 < 0
                ) AS negative_targets,

                MIN(target_pm25) AS minimum,
                MAX(target_pm25) AS maximum

            FROM {view}
        """).fetchone()

        target_quality[view] = stats

        print(f"\n{view}")
        print(f"  Rows:             {stats[0]:,}")
        print(f"  Missing targets:  {stats[1]:,}")
        print(f"  Negative targets: {stats[2]:,}")
        print(f"  Minimum:          {stats[3]}")
        print(f"  Maximum:          {stats[4]}")

    target_quality_pass = all(
        stats[1] == 0 and stats[2] == 0
        for stats in target_quality.values()
    )

    # ========================================================
    # 8. FEATURE SCHEMA
    # ========================================================

    print("\n" + "=" * 76)
    print("4. REQUIRED FEATURE COLUMNS")
    print("=" * 76)

    train_columns = get_columns(con, "sensitivity_train")
    test_columns = get_columns(con, "sensitivity_test")

    required_columns = {
        "target_pm25",
        "hour",
        "day_of_week",
        "month",
        "latitude",
        "longitude",
        "state_key",
        "county_key",
        "site_key",
        "spatial_split",
    }

    columns_pass = (
        required_columns.issubset(set(train_columns))
        and required_columns.issubset(set(test_columns))
        and set(train_columns) == set(test_columns)
    )

    print("Sensitivity training columns:")
    print(train_columns)

    print("\nSensitivity testing columns:")
    print(test_columns)

    print(
        "\nRequired columns and matching schemas:",
        "PASS" if columns_pass else "FAIL"
    )

    # ========================================================
    # 9. SITE SEPARATION AND SPLIT LABELS
    # ========================================================

    print("\n" + "=" * 76)
    print("5. TRAIN/TEST SITE SEPARATION")
    print("=" * 76)

    train_wrong_split = scalar(con, """
        SELECT COUNT(*)
        FROM sensitivity_train
        WHERE spatial_split IS NULL
           OR LOWER(spatial_split) <> 'train'
    """)

    test_wrong_split = scalar(con, """
        SELECT COUNT(*)
        FROM sensitivity_test
        WHERE spatial_split IS NULL
           OR LOWER(spatial_split) <> 'test'
    """)

    train_sites = scalar(con, """
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT state_key, county_key, site_key
            FROM sensitivity_train
        ) x
    """)

    test_sites = scalar(con, """
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT state_key, county_key, site_key
            FROM sensitivity_test
        ) x
    """)

    site_overlap = scalar(con, """
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT state_key, county_key, site_key
            FROM sensitivity_train
        ) tr

        INNER JOIN (
            SELECT DISTINCT state_key, county_key, site_key
            FROM sensitivity_test
        ) te

        USING (state_key, county_key, site_key)
    """)

    print(f"Training sites:             {train_sites:,}")
    print(f"Testing sites:              {test_sites:,}")
    print(f"Shared physical sites:      {site_overlap:,}")
    print(f"Incorrect training labels:  {train_wrong_split:,}")
    print(f"Incorrect testing labels:   {test_wrong_split:,}")

    # ========================================================
    # 10. ROW REDUCTION CHECK
    # ========================================================

    print("\n" + "=" * 76)
    print("6. PRIMARY-TO-SENSITIVITY ROW REDUCTION")
    print("=" * 76)

    train_removed = primary_train_rows - sensitivity_train_rows
    test_removed = primary_test_rows - sensitivity_test_rows
    total_removed = train_removed + test_removed

    print(f"Training rows removed: {train_removed:,}")
    print(f"Testing rows removed:  {test_removed:,}")
    print(f"Total rows removed:    {total_removed:,}")

    train_reduction_matches = (
        train_removed == flagged_train_rows
    )

    test_reduction_matches = (
        test_removed == flagged_test_rows
    )

    print(
        "Training reduction matches source audit:",
        train_reduction_matches
    )

    print(
        "Testing reduction matches source audit:",
        test_reduction_matches
    )

    # ========================================================
    # 11. FINAL CHECKS
    # ========================================================

    row_counts_pass = (
        expected_rows == actual_rows
        and sensitivity_train_rows + sensitivity_test_rows
            == actual_rows
        and eligible_rows == expected_rows + flagged_source_rows
    )

    exclusion_accounting_pass = (
        flagged_expected_rows == 0
        and eligible_rows == expected_rows + flagged_source_rows
    )

    source_comparison_pass = mismatched_groups == 0

    manifest_pass = (
        manifest_duplicate_keys == 0
        and manifest_conflicts == 0
        and unassigned_rows == 0
    )

    site_split_pass = (
        site_overlap == 0
        and train_wrong_split == 0
        and test_wrong_split == 0
    )

    reduction_pass = (
        train_reduction_matches
        and test_reduction_matches
    )

    checks = {
        "Expected and actual row counts match":
            row_counts_pass,

        "Source exclusion accounting is consistent":
            exclusion_accounting_pass,

        "Source and saved feature/site groups match":
            source_comparison_pass,

        "Manifest site assignments are unique and complete":
            manifest_pass,

        "Target quality":
            target_quality_pass,

        "Required feature schemas":
            columns_pass,

        "Train/test site separation and labels":
            site_split_pass,

        "Primary-to-sensitivity row reductions":
            reduction_pass,
    }

    print("\n" + "=" * 76)
    print("FINAL VERIFICATION SUMMARY")
    print("=" * 76)

    for name, passed in checks.items():
        print_check(name, passed)

    overall_pass = all(checks.values())

    print(
        "\nFINAL RESULT:",
        "PASS" if overall_pass else "CHECK REQUIRED"
    )

    # ========================================================
    # 12. SAVE REPORT
    # ========================================================

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_lines = [
        "INDEPENDENT SPATIAL SENSITIVITY VERIFICATION",
        "=" * 60,
        f"Source: {SOURCE}",
        f"Manifest: {MANIFEST}",
        "",
        f"Primary training rows: {primary_train_rows:,}",
        f"Primary testing rows: {primary_test_rows:,}",
        f"Sensitivity training rows: {sensitivity_train_rows:,}",
        f"Sensitivity testing rows: {sensitivity_test_rows:,}",
        f"Eligible source rows: {eligible_rows:,}",
        f"Expected retained rows: {expected_rows:,}",
        f"Actual retained rows: {actual_rows:,}",
        f"Flagged eligible source rows: {flagged_source_rows:,}",
        f"Flagged training rows: {flagged_train_rows:,}",
        f"Flagged testing rows: {flagged_test_rows:,}",
        f"Flagged expected rows: {flagged_expected_rows:,}",
        f"Unassigned source rows: {unassigned_rows:,}",
        f"Manifest duplicate keys: {manifest_duplicate_keys:,}",
        f"Manifest conflicts: {manifest_conflicts:,}",
        f"Expected feature/site groups: {expected_groups:,}",
        f"Actual feature/site groups: {actual_groups:,}",
        f"Mismatched groups: {mismatched_groups:,}",
        f"Training sites: {train_sites:,}",
        f"Testing sites: {test_sites:,}",
        f"Shared sites: {site_overlap:,}",
        f"Training rows removed: {train_removed:,}",
        f"Testing rows removed: {test_removed:,}",
        "",
        "CHECK RESULTS",
        "-" * 60,
    ]

    for name, passed in checks.items():
        report_lines.append(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    report_lines.append(
        f"\nFINAL RESULT: {'PASS' if overall_pass else 'CHECK REQUIRED'}"
    )

    report_lines.append(
        "\nMethodology note: qualifier-list classification requires "
        "separate confirmation against the official EPA documentation."
    )

    REPORT.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print(f"\nReport saved to:\n{REPORT}")

    con.close()

    if not overall_pass:
        sys.exit(2)


# ============================================================
# 13. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print(
            f"\nVERIFICATION ERROR: {exc}",
            file=sys.stderr
        )
        sys.exit(1)

