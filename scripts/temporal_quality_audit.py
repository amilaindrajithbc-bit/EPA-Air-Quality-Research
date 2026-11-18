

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

EXPECTED_PAIRS = {
    2024: 7_990_489,
    2025: 8_254_309,
}

# Candidate Request Exclusion qualifier codes.
# Verify these against the official EPA qualifier table
# before treating the sensitivity analysis as final.
REQUEST_EXCLUSION_CODES = [
    "RF",
    "RG",
    "RT",
    "RM",
    "RJ",
    "RA",
    "RH",
    "RL",
    "RP",
    "RI",
    "RR",
]


# ============================================================
# HELPERS
# ============================================================

def quote_path(path: Path) -> str:
    """Return a safely quoted path for a DuckDB SQL query."""
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"


def sql_string_list(values: list[str]) -> str:
    """Convert strings to a SQL string list safely."""
    return ", ".join(
        "'" + value.replace("'", "''") + "'"
        for value in values
    )


def find_column(columns: list[str], candidates: list[str]) -> str:
    """Find a column using case-insensitive candidate names."""
    lookup = {column.lower(): column for column in columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not find any of these columns: {candidates}\n"
        f"Available columns: {columns}"
    )


def qcol(column_name: str) -> str:
    """Quote a DuckDB column identifier."""
    return '"' + column_name.replace('"', '""') + '"'


# ============================================================
# AUDIT
# ============================================================

def audit_year(year: int, input_path: Path) -> None:
    print("\n" + "=" * 70)
    print(f"TEMPORAL QUALITY AUDIT: {year}")
    print("=" * 70)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{input_path}"
        )

    print(f"Input: {input_path.name}")

    con = duckdb.connect(database=":memory:")

    try:
        # ----------------------------------------------------
        # 1. Inspect columns
        # ----------------------------------------------------

        file_sql = quote_path(input_path)

        schema = con.execute(
            f"""
            DESCRIBE
            SELECT *
            FROM read_parquet({file_sql})
            """
        ).fetchall()

        columns = [row[0] for row in schema]

        # Locate the required fields without assuming their
        # exact capitalization.
        date_col = find_column(
            columns,
            ["Date GMT"],
        )

        time_col = find_column(
            columns,
            ["Time GMT"],
        )

        state_col = find_column(
            columns,
            ["State Code"],
        )

        county_col = find_column(
            columns,
            ["County Code"],
        )

        site_col = find_column(
            columns,
            ["Site Num"],
        )

        poc_col = find_column(
            columns,
            ["POC"],
        )

        value_col = find_column(
            columns,
            ["Sample Measurement"],
        )

        qualifier_col = find_column(
            columns,
            ["Qualifier", "Qualifiers"],
        )

        # ----------------------------------------------------
        # 2. Create a normalised working table
        # ----------------------------------------------------

        con.execute(
            f"""
            CREATE TEMP TABLE audit_data AS
            SELECT
                TRY_CAST(
                    TRIM(CAST({qcol(date_col)} AS VARCHAR))
                    || ' '
                    || TRIM(CAST({qcol(time_col)} AS VARCHAR))
                    AS TIMESTAMP
                ) AS timestamp_gmt,

                TRY_CAST(
                    {qcol(state_col)} AS INTEGER
                ) AS state_code,

                TRY_CAST(
                    {qcol(county_col)} AS INTEGER
                ) AS county_code,

                TRY_CAST(
                    {qcol(site_col)} AS INTEGER
                ) AS site_num,

                TRY_CAST(
                    {qcol(poc_col)} AS INTEGER
                ) AS poc,

                TRY_CAST(
                    {qcol(value_col)} AS DOUBLE
                ) AS measurement,

                UPPER(
                    TRIM(
                        COALESCE(
                            CAST({qcol(qualifier_col)} AS VARCHAR),
                            ''
                        )
                    )
                ) AS qualifier_text

            FROM read_parquet({file_sql})
            """
        )

        # ----------------------------------------------------
        # 3. Split qualifiers into individual codes
        # ----------------------------------------------------
        # EPA files may contain multiple qualifier codes in a
        # single field. Splitting on common separators allows
        # individual code matching.

        con.execute(
            """
            CREATE TEMP TABLE normalised_data AS
            SELECT
                timestamp_gmt,
                state_code,
                county_code,
                site_num,
                poc,
                measurement,

                list_distinct(
                    list_filter(
                        list_transform(
                            regexp_split_to_array(
                                regexp_replace(
                                    qualifier_text,
                                    '[,;|]+',
                                    ' ',
                                    'g'
                                ),
                                '\\s+'
                            ),
                            x -> UPPER(TRIM(x))
                        ),
                        x -> x <> ''
                    )
                ) AS qualifier_codes

            FROM audit_data
            """
        )

        # ----------------------------------------------------
        # 4. Count source rows
        # ----------------------------------------------------

        total_rows = con.execute(
            """
            SELECT COUNT(*)
            FROM normalised_data
            """
        ).fetchone()[0]

        print(f"Total records: {total_rows:,}")
        print(
            "Expected records: "
            f"{EXPECTED_ROWS[year]:,} "
            f"[{'PASS' if total_rows == EXPECTED_ROWS[year] else 'FAIL'}]"
        )

        # ----------------------------------------------------
        # 5. Build exact one-hour pairs
        # ----------------------------------------------------
        # Target at time t; lag at exactly t - 1 hour.
        # Pair within the same state/county/site/POC series.

        con.execute(
            """
            CREATE TEMP TABLE matched_pairs AS
            SELECT
                target.timestamp_gmt AS target_timestamp,
                target.state_code,
                target.county_code,
                target.site_num,
                target.poc,

                target.measurement AS target_value,
                lag.measurement AS lag_value,

                target.qualifier_codes AS target_codes,
                lag.qualifier_codes AS lag_codes

            FROM normalised_data AS target

            INNER JOIN normalised_data AS lag
                ON target.state_code = lag.state_code
                AND target.county_code = lag.county_code
                AND target.site_num = lag.site_num
                AND target.poc = lag.poc
                AND lag.timestamp_gmt =
                    target.timestamp_gmt - INTERVAL '1 hour'

            WHERE target.timestamp_gmt IS NOT NULL
              AND lag.timestamp_gmt IS NOT NULL
              AND target.state_code IS NOT NULL
              AND target.county_code IS NOT NULL
              AND target.site_num IS NOT NULL
              AND target.poc IS NOT NULL
            """
        )

        # ----------------------------------------------------
        # 6. Count quality conditions
        # ----------------------------------------------------

        request_codes_sql = sql_string_list(
            REQUEST_EXCLUSION_CODES
        )

        result = con.execute(
            f"""
            SELECT
                COUNT(*) AS pair_count,

                COUNT(*) FILTER (
                    WHERE target_value < 0
                       OR lag_value < 0
                ) AS pairs_with_any_negative,

                COUNT(*) FILTER (
                    WHERE target_value < 0
                      AND lag_value < 0
                ) AS pairs_with_both_negative,

                COUNT(*) FILTER (
                    WHERE list_has_any(
                        target_codes,
                        [{request_codes_sql}]
                    )
                    OR list_has_any(
                        lag_codes,
                        [{request_codes_sql}]
                    )
                ) AS request_exclusion_either,

                COUNT(*) FILTER (
                    WHERE target_value >= 0
                      AND lag_value >= 0
                      AND (
                          list_has_any(
                              target_codes,
                              [{request_codes_sql}]
                          )
                          OR list_has_any(
                              lag_codes,
                              [{request_codes_sql}]
                          )
                      )
                ) AS sensitivity_exclusions,

                COUNT(*) FILTER (
                    WHERE target_value >= 0
                      AND lag_value >= 0
                      AND NOT list_has_any(
                          target_codes,
                          [{request_codes_sql}]
                      )
                      AND NOT list_has_any(
                          lag_codes,
                          [{request_codes_sql}]
                      )
                ) AS sensitivity_eligible

            FROM matched_pairs
            """
        ).fetchone()

        pair_count = result[0]
        any_negative = result[1]
        both_negative = result[2]
        flagged_either = result[3]
        sensitivity_exclusions = result[4]
        sensitivity_eligible = result[5]

        # ----------------------------------------------------
        # 7. Display results
        # ----------------------------------------------------

        print(f"\nMatched pairs: {pair_count:,}")

        expected_pairs = EXPECTED_PAIRS[year]

        print(
            f"Expected pairs: {expected_pairs:,}"
        )

        print(
            "Pair-count check: "
            f"{'PASS' if pair_count == expected_pairs else 'CHECK'}"
        )

        print("\nQUALITY FLAG SUMMARY")
        print(
            f"Pairs with a negative target or lag: "
            f"{any_negative:,}"
        )
        print(
            f"Pairs with both values negative: "
            f"{both_negative:,}"
        )
        print(
            f"Pairs flagged by Request Exclusion qualifiers: "
            f"{flagged_either:,}"
        )

        primary_eligible = pair_count - any_negative

        print(
            "\nPRIMARY ELIGIBLE SAMPLE "
            "(nonnegative target and lag)"
        )
        print(f"Primary eligible pairs: {primary_eligible:,}")
        print(
            f"Excluded due to negative target or lag: "
            f"{any_negative:,}"
        )

        print(
            "\nSENSITIVITY SAMPLE "
            "(nonnegative values and no candidate Request Exclusion code)"
        )
        print(
            "Additional qualifier exclusions among "
            f"nonnegative pairs: {sensitivity_exclusions:,}"
        )
        print(
            f"Sensitivity eligible pairs: {sensitivity_eligible:,}"
        )

        # ----------------------------------------------------
        # 8. Check that the sample arithmetic is consistent
        # ----------------------------------------------------

        if primary_eligible + any_negative != pair_count:
            print("WARNING: Primary sample arithmetic check failed.")

        if sensitivity_eligible + sensitivity_exclusions != primary_eligible:
            print(
                "WARNING: Sensitivity sample arithmetic check failed. "
                "Inspect qualifier handling."
            )

        # ----------------------------------------------------
        # 9. Show candidate qualifier counts by pair position
        # ----------------------------------------------------

        print("\nREQUEST EXCLUSION QUALIFIERS IN PAIRS")

        qualifier_counts = con.execute(
            f"""
            SELECT
                position,
                code,
                COUNT(*) AS code_count
            FROM (
                SELECT
                    'target' AS position,
                    UNNEST(target_codes) AS code
                FROM matched_pairs

                UNION ALL

                SELECT
                    'lag' AS position,
                    UNNEST(lag_codes) AS code
                FROM matched_pairs
            )
            WHERE code IN ({request_codes_sql})
            GROUP BY position, code
            ORDER BY position, code
            """
        ).fetchall()

        if qualifier_counts:
            for position, code, count in qualifier_counts:
                print(f"{position:<8} {code:<5} {count:>12,}")
        else:
            print("No candidate Request Exclusion qualifiers found.")

        if pair_count != expected_pairs:
            print(
                "\nWARNING: Pair count differs from the verified audit. "
                "Check timestamp parsing and series-key construction."
            )

    finally:
        con.close()


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("=" * 70)
    print("EPA PM2.5 TEMPORAL QUALITY AUDIT")
    print("=" * 70)

    for year, input_path in INPUT_FILES.items():
        audit_year(year, input_path)

    print("\n" + "=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
