
from pathlib import Path
import duckdb

# ============================================================
# EPA PM2.5 TEMPORAL METHOD TRANSITION AUDIT
#
# Purpose:
# 1. Audit Method Code consistency in existing temporal pairs.
# 2. Identify pairs where target and lag Method Codes differ.
# 3. Quantify the effect on eligible observations.
# 4. Identify affected physical sites and POCs.
# 5. Export sample records for investigation.
#
# IMPORTANT:
# This is a READ-ONLY audit.
# Existing Parquet datasets will NOT be modified.
# ============================================================


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "matched_temporal_dataset"
)

REPORT_DIR = (
    ROOT
    / "reports"
    / "method_transition_pair_audit"
)

INPUTS = {
    "2024_training": (
        INPUT_DIR / "matched_train_2024.parquet"
    ),

    "2025_shared": (
        INPUT_DIR / "matched_test_2025_shared.parquet"
    ),

    "2025_new": (
        INPUT_DIR / "matched_test_2025_new.parquet"
    ),
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def sql_path(path):
    """
    Convert Windows paths into SQL-safe paths.
    """

    return (
        str(path.resolve())
        .replace("\\", "/")
        .replace("'", "''")
    )


def export_csv(con, query, output_path):
    """
    Export a DuckDB query to CSV.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    con.execute(
        f"""
        COPY (
            {query}
        )
        TO '{sql_path(output_path)}'
        (HEADER, DELIMITER ',')
        """
    )


def method_present(column):
    """
    SQL expression to identify a non-null,
    non-empty Method Code.
    """

    return (
        f"""
        {column} IS NOT NULL
        AND TRIM(CAST({column} AS VARCHAR)) <> ''
        """
    )


def methods_equal():
    """
    SQL condition for two valid and equal Method Codes.
    """

    return f"""
        {method_present("target_method_code")}
        AND {method_present("lag_method_code")}
        AND TRIM(CAST(target_method_code AS VARCHAR))
            = TRIM(CAST(lag_method_code AS VARCHAR))
    """


def methods_different():
    """
    SQL condition for two valid but different Method Codes.
    """

    return f"""
        {method_present("target_method_code")}
        AND {method_present("lag_method_code")}
        AND TRIM(CAST(target_method_code AS VARCHAR))
            <> TRIM(CAST(lag_method_code AS VARCHAR))
    """


def method_missing():
    """
    SQL condition where either Method Code is missing.
    """

    return f"""
        NOT ({method_present("target_method_code")})
        OR NOT ({method_present("lag_method_code")})
    """


# ============================================================
# 3. AUDIT ONE DATASET
# ============================================================

def audit_dataset(con, dataset_name, parquet_path):

    print("\n" + "=" * 75)
    print(f"AUDITING DATASET: {dataset_name}")
    print("=" * 75)

    if not parquet_path.is_file():

        raise FileNotFoundError(
            f"Parquet file not found: {parquet_path}"
        )

    source = sql_path(parquet_path)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW audit_pairs AS

        SELECT *
        FROM read_parquet('{source}')
        """
    )

    # --------------------------------------------------------
    # 3.1 Overall pair counts
    # --------------------------------------------------------

    summary_query = f"""
        SELECT

            COUNT(*) AS total_pairs,

            COUNT(*) FILTER (
                WHERE {methods_equal()}
            ) AS same_method_pairs,

            COUNT(*) FILTER (
                WHERE {methods_different()}
            ) AS different_method_pairs,

            COUNT(*) FILTER (
                WHERE {method_missing()}
            ) AS missing_method_pairs,

            COUNT(*) FILTER (
                WHERE target_pm25 < 0
                   OR lag_pm25 < 0
            ) AS negative_measurement_pairs

        FROM audit_pairs
    """

    summary = con.execute(
        summary_query
    ).fetchone()

    (
        total_pairs,
        same_method_pairs,
        different_method_pairs,
        missing_method_pairs,
        negative_pairs
    ) = summary

    comparable_pairs = (
        same_method_pairs + different_method_pairs
    )

    different_percentage = (
        different_method_pairs / comparable_pairs * 100
        if comparable_pairs > 0
        else 0
    )

    print("\nOVERALL PAIR COUNTS")
    print("-" * 55)

    print(f"Total pairs:                 {total_pairs:,}")
    print(f"Same Method Code:            {same_method_pairs:,}")
    print(f"Different Method Code:       {different_method_pairs:,}")
    print(f"Missing Method Code:         {missing_method_pairs:,}")

    print(
        f"Different method percentage: "
        f"{different_percentage:.4f}%"
    )

    print(f"Negative measurement pairs:  {negative_pairs:,}")

    # --------------------------------------------------------
    # 3.2 Primary eligible-pair impact
    # --------------------------------------------------------

    eligible_query = f"""
        SELECT

            COUNT(*) AS current_eligible_pairs,

            COUNT(*) FILTER (
                WHERE {methods_equal()}
            ) AS equal_method_eligible_pairs,

            COUNT(*) FILTER (
                WHERE {methods_different()}
            ) AS different_method_eligible_pairs,

            COUNT(*) FILTER (
                WHERE {method_missing()}
            ) AS missing_method_eligible_pairs

        FROM audit_pairs

        WHERE target_pm25 >= 0
          AND lag_pm25 >= 0
    """

    eligible = con.execute(
        eligible_query
    ).fetchone()

    (
        current_eligible,
        equal_method_eligible,
        different_method_eligible,
        missing_method_eligible
    ) = eligible

    print("\nPRIMARY ELIGIBLE-PAIR IMPACT")
    print("-" * 55)

    print(
        f"Current eligible pairs:          "
        f"{current_eligible:,}"
    )

    print(
        f"Equal-method eligible pairs:     "
        f"{equal_method_eligible:,}"
    )

    print(
        f"Different-method eligible pairs: "
        f"{different_method_eligible:,}"
    )

    print(
        f"Missing-method eligible pairs:   "
        f"{missing_method_eligible:,}"
    )

    print(
        f"Potentially retained if requiring "
        f"equal methods: {equal_method_eligible:,}"
    )

    # --------------------------------------------------------
    # 3.3 Method transition counts
    # --------------------------------------------------------

    transition_query = f"""
        SELECT

            CAST(poc AS VARCHAR) AS poc,

            CAST(
                lag_method_code AS VARCHAR
            ) AS lag_method_code,

            CAST(
                target_method_code AS VARCHAR
            ) AS target_method_code,

            COUNT(*) AS pair_count,

            COUNT(*) FILTER (
                WHERE target_pm25 >= 0
                  AND lag_pm25 >= 0
            ) AS eligible_pair_count,

            MIN(target_timestamp_gmt)
                AS first_target_timestamp,

            MAX(target_timestamp_gmt)
                AS last_target_timestamp

        FROM audit_pairs

        WHERE {methods_different()}

        GROUP BY
            poc,
            lag_method_code,
            target_method_code

        ORDER BY pair_count DESC
    """

    transition_file = (
        REPORT_DIR
        / f"{dataset_name}_method_transitions.csv"
    )

    export_csv(
        con,
        transition_query,
        transition_file
    )

    transitions = con.execute(
        transition_query
    ).fetchall()

    print("\nMETHOD CODE TRANSITIONS")
    print("-" * 55)

    if not transitions:

        print("No different-method transitions found.")

    else:

        for row in transitions[:20]:

            print(
                f"POC={row[0]}, "
                f"{row[1]} -> {row[2]}, "
                f"Pairs={row[3]:,}, "
                f"Eligible={row[4]:,}"
            )

        if len(transitions) > 20:

            print(
                f"... and {len(transitions) - 20} "
                f"additional transition combinations."
            )

    # --------------------------------------------------------
    # 3.4 Affected physical sites and POCs
    # --------------------------------------------------------

    affected_site_query = f"""
        SELECT

            state_code,
            county_code,
            site_num,
            poc,

            COUNT(*) AS different_method_pairs,

            COUNT(*) FILTER (
                WHERE target_pm25 >= 0
                  AND lag_pm25 >= 0
            ) AS eligible_different_method_pairs,

            MIN(target_timestamp_gmt)
                AS first_transition,

            MAX(target_timestamp_gmt)
                AS last_transition

        FROM audit_pairs

        WHERE {methods_different()}

        GROUP BY
            state_code,
            county_code,
            site_num,
            poc

        ORDER BY different_method_pairs DESC
    """

    affected_site_file = (
        REPORT_DIR
        / f"{dataset_name}_affected_sites_poc.csv"
    )

    export_csv(
        con,
        affected_site_query,
        affected_site_file
    )

    affected_sites = con.execute(
        f"""
        SELECT
            COUNT(*)
        FROM (
            SELECT DISTINCT
                state_code,
                county_code,
                site_num
            FROM audit_pairs
            WHERE {methods_different()}
        )
        """
    ).fetchone()[0]

    affected_site_pocs = con.execute(
        f"""
        SELECT
            COUNT(*)
        FROM (
            SELECT DISTINCT
                state_code,
                county_code,
                site_num,
                poc
            FROM audit_pairs
            WHERE {methods_different()}
        )
        """
    ).fetchone()[0]

    print("\nAFFECTED MONITORING SERIES")
    print("-" * 55)

    print(f"Affected physical sites: {affected_sites:,}")
    print(f"Affected site/POC series: {affected_site_pocs:,}")

    # --------------------------------------------------------
    # 3.5 Export sample transition records
    # --------------------------------------------------------

    sample_query = f"""
        SELECT

            state_code,
            county_code,
            site_num,
            poc,

            lag_timestamp_gmt,
            target_timestamp_gmt,

            lag_pm25,
            target_pm25,

            lag_method_code,
            target_method_code,

            lag_method_name,
            target_method_name

        FROM audit_pairs

        WHERE {methods_different()}

        ORDER BY target_timestamp_gmt

        LIMIT 200
    """

    sample_file = (
        REPORT_DIR
        / f"{dataset_name}_transition_samples.csv"
    )

    export_csv(
        con,
        sample_query,
        sample_file
    )

    # --------------------------------------------------------
    # 3.6 Export missing Method Code records
    # --------------------------------------------------------

    missing_query = f"""
        SELECT

            state_code,
            county_code,
            site_num,
            poc,

            lag_timestamp_gmt,
            target_timestamp_gmt,

            lag_pm25,
            target_pm25,

            lag_method_code,
            target_method_code

        FROM audit_pairs

        WHERE {method_missing()}

        ORDER BY target_timestamp_gmt

        LIMIT 200
    """

    missing_file = (
        REPORT_DIR
        / f"{dataset_name}_missing_method_samples.csv"
    )

    export_csv(
        con,
        missing_query,
        missing_file
    )

    # --------------------------------------------------------
    # 3.7 Save text summary
    # --------------------------------------------------------

    summary_file = (
        REPORT_DIR
        / f"{dataset_name}_summary.txt"
    )

    report_lines = [

        f"DATASET: {dataset_name}",

        "=" * 70,

        "",

        "OVERALL PAIR COUNTS",

        f"Total pairs: {total_pairs:,}",

        f"Same Method Code pairs: {same_method_pairs:,}",

        f"Different Method Code pairs: "
        f"{different_method_pairs:,}",

        f"Missing Method Code pairs: {missing_method_pairs:,}",

        f"Different method percentage: "
        f"{different_percentage:.4f}%",

        f"Negative measurement pairs: {negative_pairs:,}",

        "",

        "PRIMARY ELIGIBLE-PAIR IMPACT",

        f"Current eligible pairs: {current_eligible:,}",

        f"Equal-method eligible pairs: "
        f"{equal_method_eligible:,}",

        f"Different-method eligible pairs: "
        f"{different_method_eligible:,}",

        f"Missing-method eligible pairs: "
        f"{missing_method_eligible:,}",

        "",

        "AFFECTED MONITORING SERIES",

        f"Affected physical sites: {affected_sites:,}",

        f"Affected site/POC series: {affected_site_pocs:,}",

        "",

        "INTERPRETATION NOTE",

        "Different Method Codes are flagged for investigation.",

        "This audit does not establish that every transition is invalid.",

        "Do not modify the modelling datasets based only on these counts.",

    ]

    summary_file.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\nREPORT FILES")
    print("-" * 55)

    print(f"Summary: {summary_file}")
    print(f"Transitions: {transition_file}")
    print(f"Affected sites: {affected_site_file}")
    print(f"Transition samples: {sample_file}")
    print(f"Missing method samples: {missing_file}")


# ============================================================
# 4. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("EPA PM2.5 TEMPORAL METHOD TRANSITION AUDIT")
    print("=" * 75)

    print("\nREAD-ONLY MODE")
    print("Existing Parquet datasets will not be modified.")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Check all input files before starting.
    for dataset_name, parquet_path in INPUTS.items():

        if not parquet_path.is_file():

            raise FileNotFoundError(
                f"\nMissing input dataset: {parquet_path}\n"
                f"Expected dataset: {dataset_name}"
            )

    con = duckdb.connect(
        database=":memory:"
    )

    try:

        # Controlled resource usage for 16 GB RAM.
        con.execute(
            "SET memory_limit = '8GB'"
        )

        con.execute(
            "SET threads = 4"
        )

        con.execute(
            "SET preserve_insertion_order = false"
        )

        # Audit each existing matched dataset.
        for dataset_name, parquet_path in INPUTS.items():

            audit_dataset(
                con,
                dataset_name,
                parquet_path
            )

        print("\n" + "=" * 75)
        print("ALL DATASET AUDITS COMPLETED")
        print("=" * 75)

        print(
            f"\nReports saved to:\n{REPORT_DIR}"
        )

        print(
            "\nNo existing Parquet dataset was modified."
        )

    finally:

        con.close()


# ============================================================
# 5. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
