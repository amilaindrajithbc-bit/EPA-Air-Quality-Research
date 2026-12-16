
from pathlib import Path
import duckdb


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

# Use the newly generated Method Code-consistent datasets.
INPUT_DIR = (
    ROOT / "data" / "processed"
    / "matched_temporal_dataset_method_consistent"
)

INPUTS = {
    "2024": INPUT_DIR / "matched_train_2024.parquet",
    "shared": INPUT_DIR / "matched_test_2025_shared.parquet",
    "new": INPUT_DIR / "matched_test_2025_new.parquet",
}

# Separate output directory: preserve original sensitivity data.
OUTPUT_DIR = (
    ROOT / "data" / "processed"
    / "request_exclusion_sensitivity_method_consistent"
)

REPORT_DIR = (
    ROOT / "reports"
    / "matched_temporal_analysis_method_consistent"
)

REPORT_FILE = (
    REPORT_DIR
    / "request_exclusion_sensitivity_summary.txt"
)

# Preserve the Request Exclusion codes from the original script.
REQUEST_EXCLUSION_CODES = [
    "RA", "RB", "RC", "RD", "RE",
    "RF", "RG", "RH", "RI", "RJ",
    "RK", "RL", "RM", "RN", "RO",
    "RP", "RQ", "RR", "RS", "RT",
]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def sql_path(path):
    return (
        str(path.resolve())
        .replace("\\", "/")
        .replace("'", "''")
    )


def count_rows(con, path):

    return con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(path)]
    ).fetchone()[0]


def check_method_consistency(con, path):

    """
    Verify that every pair has two non-null,
    identical Method Codes.
    """

    result = con.execute(
        """
        SELECT COUNT(*)
        FROM read_parquet(?)
        WHERE target_method_code IS NULL
           OR lag_method_code IS NULL
           OR TRIM(CAST(target_method_code AS VARCHAR)) = ''
           OR TRIM(CAST(lag_method_code AS VARCHAR)) = ''
           OR TRIM(CAST(target_method_code AS VARCHAR))
              <> TRIM(CAST(lag_method_code AS VARCHAR))
        """,
        [str(path)]
    ).fetchone()[0]

    return result


# ============================================================
# 3. MAIN PROCESS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("METHOD-CONSISTENT REQUEST EXCLUSION SENSITIVITY BUILDER")
    print("=" * 75)

    # Check source files.
    for name, path in INPUTS.items():

        if not path.is_file():
            raise FileNotFoundError(
                f"Input dataset not found: {path}"
            )

        print(f"FOUND [{name}]: {path}")

    # SQL list of qualifier codes.
    codes_sql = ", ".join(
        f"'{code}'"
        for code in REQUEST_EXCLUSION_CODES
    )

    con = duckdb.connect()

    try:

        con.execute("SET memory_limit = '8GB'")
        con.execute("SET threads = 4")
        con.execute("SET preserve_insertion_order = false")

        report = [

            "METHOD-CONSISTENT REQUEST EXCLUSION SENSITIVITY REPORT",

            "=" * 75,

            "",

            "Source datasets: Method Code-consistent matched datasets.",

            "Exclusion rule:",

            "Exclude a matched pair if either target_qualifier",

            "or lag_qualifier matches a listed Request Exclusion code.",

            "",

            "Method Code requirement:",

            "Both Method Codes must be non-null and identical.",

            "",

            "The original primary datasets are not modified.",

            "",
        ]

        total_primary = 0
        total_sensitivity = 0
        total_excluded = 0

        # ----------------------------------------------------
        # Process each dataset independently.
        # ----------------------------------------------------

        for name, input_file in INPUTS.items():

            print("\n" + "=" * 75)
            print(f"PROCESSING: {name}")
            print("=" * 75)

            output_file = (
                OUTPUT_DIR
                / f"{name}_request_exclusion_filtered.parquet"
            )

            input_path = sql_path(input_file)
            output_path = sql_path(output_file)

            # ------------------------------------------------
            # A. Verify input Method Code consistency.
            # ------------------------------------------------

            input_method_errors = check_method_consistency(
                con,
                input_file
            )

            if input_method_errors != 0:

                raise RuntimeError(
                    f"{name}: source contains "
                    f"{input_method_errors:,} "
                    "Method Code-inconsistent pairs."
                )

            # ------------------------------------------------
            # B. Count primary observations.
            # ------------------------------------------------

            primary_count = count_rows(
                con,
                input_file
            )

            # ------------------------------------------------
            # C. Count pairs to be excluded.
            # ------------------------------------------------

            excluded_count = con.execute(
                f"""
                SELECT COUNT(*)

                FROM read_parquet('{input_path}')

                WHERE
                    UPPER(TRIM(COALESCE(
                        target_qualifier, ''
                    ))) IN ({codes_sql})

                    OR

                    UPPER(TRIM(COALESCE(
                        lag_qualifier, ''
                    ))) IN ({codes_sql})
                """
            ).fetchone()[0]

            # ------------------------------------------------
            # D. Create sensitivity dataset.
            # ------------------------------------------------

            print("\nCreating sensitivity dataset...")

            con.execute(
                f"""
                COPY (

                    SELECT *

                    FROM read_parquet('{input_path}')

                    WHERE

                        UPPER(TRIM(COALESCE(
                            target_qualifier, ''
                        ))) NOT IN ({codes_sql})

                        AND

                        UPPER(TRIM(COALESCE(
                            lag_qualifier, ''
                        ))) NOT IN ({codes_sql})

                )

                TO '{output_path}'

                (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )

            # ------------------------------------------------
            # E. Verify saved output.
            # ------------------------------------------------

            sensitivity_count = count_rows(
                con,
                output_file
            )

            remaining_exclusions = con.execute(
                f"""
                SELECT COUNT(*)

                FROM read_parquet('{output_path}')

                WHERE

                    UPPER(TRIM(COALESCE(
                        target_qualifier, ''
                    ))) IN ({codes_sql})

                    OR

                    UPPER(TRIM(COALESCE(
                        lag_qualifier, ''
                    ))) IN ({codes_sql})
                """
            ).fetchone()[0]

            output_method_errors = check_method_consistency(
                con,
                output_file
            )

            # ------------------------------------------------
            # F. Reconciliation checks.
            # ------------------------------------------------

            reconciliation = (
                primary_count - excluded_count
                == sensitivity_count
            )

            no_remaining_exclusions = (
                remaining_exclusions == 0
            )

            method_consistency = (
                output_method_errors == 0
            )

            nonempty = sensitivity_count > 0

            verification = all([
                reconciliation,
                no_remaining_exclusions,
                method_consistency,
                nonempty,
            ])

            # ------------------------------------------------
            # G. Display results.
            # ------------------------------------------------

            print(
                f"Primary observations: "
                f"{primary_count:,}"
            )

            print(
                f"Excluded matched pairs: "
                f"{excluded_count:,}"
            )

            print(
                f"Sensitivity observations: "
                f"{sensitivity_count:,}"
            )

            print(
                f"Remaining exclusion pairs: "
                f"{remaining_exclusions:,}"
            )

            print(
                f"Method Code errors: "
                f"{output_method_errors:,}"
            )

            print(
                f"Reconciliation: "
                f"{'PASS' if reconciliation else 'FAIL'}"
            )

            print(
                f"Qualifier verification: "
                f"{'PASS' if no_remaining_exclusions else 'FAIL'}"
            )

            print(
                f"Method Code verification: "
                f"{'PASS' if method_consistency else 'FAIL'}"
            )

            print(
                f"Overall verification: "
                f"{'PASS' if verification else 'FAIL'}"
            )

            # ------------------------------------------------
            # H. Add report entries.
            # ------------------------------------------------

            report.extend([

                f"DATASET: {name}",

                "-" * 75,

                f"Primary observations: {primary_count:,}",

                f"Excluded matched pairs: {excluded_count:,}",

                f"Sensitivity observations: {sensitivity_count:,}",

                f"Remaining exclusion pairs: {remaining_exclusions:,}",

                f"Method Code errors: {output_method_errors:,}",

                f"Reconciliation: {'PASS' if reconciliation else 'FAIL'}",

                f"Qualifier verification: "
                f"{'PASS' if no_remaining_exclusions else 'FAIL'}",

                f"Method Code verification: "
                f"{'PASS' if method_consistency else 'FAIL'}",

                f"Overall verification: "
                f"{'PASS' if verification else 'FAIL'}",

                f"Output: {output_file}",

                "",
            ])

            total_primary += primary_count
            total_sensitivity += sensitivity_count
            total_excluded += excluded_count

            if not verification:

                raise RuntimeError(
                    f"Verification failed for dataset: {name}"
                )

        # ----------------------------------------------------
        # 4. FINAL RECONCILIATION
        # ----------------------------------------------------

        overall_reconciliation = (
            total_primary - total_excluded
            == total_sensitivity
        )

        report.extend([

            "=" * 75,

            "OVERALL SUMMARY",

            "=" * 75,

            f"Total primary observations: {total_primary:,}",

            f"Total excluded matched pairs: {total_excluded:,}",

            f"Total sensitivity observations: {total_sensitivity:,}",

            "",

            "Overall reconciliation: "
            + (
                "PASS"
                if overall_reconciliation
                else "FAIL"
            ),

        ])

        REPORT_FILE.write_text(
            "\n".join(report),
            encoding="utf-8"
        )

        print("\n" + "=" * 75)
        print("FINAL SUMMARY")
        print("=" * 75)

        print(
            f"Primary observations: {total_primary:,}"
        )

        print(
            f"Excluded pairs: {total_excluded:,}"
        )

        print(
            f"Sensitivity observations: {total_sensitivity:,}"
        )

        print(
            "Overall reconciliation: "
            + (
                "PASS"
                if overall_reconciliation
                else "FAIL"
            )
        )

        print(f"\nReport saved: {REPORT_FILE}")

        if not overall_reconciliation:

            raise RuntimeError(
                "Overall reconciliation failed."
            )

        print(
            "\nMethod-consistent Request Exclusion "
            "sensitivity construction completed successfully."
        )

    finally:

        con.close()


if __name__ == "__main__":
    main()
