
from pathlib import Path
import duckdb

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUTS = {
    "2024": (
        ROOT / "data/processed/matched_temporal_dataset/"
        "matched_train_2024.parquet"
    ),
    "shared": (
        ROOT / "data/processed/matched_temporal_dataset/"
        "matched_test_2025_shared.parquet"
    ),
    "new": (
        ROOT / "data/processed/matched_temporal_dataset/"
        "matched_test_2025_new.parquet"
    ),
}

OUTPUT_DIR = (
    ROOT / "data/processed/"
    "request_exclusion_sensitivity"
)

REPORT_DIR = (
    ROOT / "reports/matched_temporal_analysis"
)

REPORT_FILE = (
    REPORT_DIR / "request_exclusion_sensitivity_summary.txt"
)

# EPA active Request Exclusion qualifier codes.
REQUEST_EXCLUSION_CODES = [
    "RA", "RB", "RC", "RD", "RE",
    "RF", "RG", "RH", "RI", "RJ",
    "RK", "RL", "RM", "RN", "RO",
    "RP", "RQ", "RR", "RS", "RT",
]


# ============================================================
# 2. MAIN PROCESS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for name, path in INPUTS.items():
        if not path.is_file():
            raise FileNotFoundError(path)

    con = duckdb.connect()

    try:

        con.execute("SET memory_limit = '8GB'")
        con.execute("SET threads = 4")
        con.execute("SET preserve_insertion_order = false")

        # Register Request Exclusion codes.
        codes_sql = ", ".join(
            f"'{code}'" for code in REQUEST_EXCLUSION_CODES
        )

        report = [
            "REQUEST EXCLUSION SENSITIVITY DATASET REPORT",
            "=" * 75,
            "",
            "Exclusion rule:",
            "Exclude a matched pair if either target_qualifier",
            "or lag_qualifier is an active Request Exclusion code.",
            "",
            "Primary datasets remain unchanged.",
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
                OUTPUT_DIR / f"{name}_request_exclusion_filtered.parquet"
            )

            input_path = input_file.as_posix().replace("'", "''")
            output_path = output_file.as_posix().replace("'", "''")

            # Check primary dataset count.
            primary_count = con.execute(
                "SELECT COUNT(*) FROM read_parquet(?)",
                [str(input_file)]
            ).fetchone()[0]

            # Count pairs that will be excluded.
            excluded_count = con.execute(
                f"""
                SELECT COUNT(*)
                FROM read_parquet('{input_path}')
                WHERE
                    UPPER(TRIM(COALESCE(target_qualifier, '')))
                        IN ({codes_sql})
                    OR
                    UPPER(TRIM(COALESCE(lag_qualifier, '')))
                        IN ({codes_sql})
                """
            ).fetchone()[0]

            # Create separate sensitivity dataset.
            con.execute(f"""
                COPY (
                    SELECT *
                    FROM read_parquet('{input_path}')
                    WHERE
                        UPPER(TRIM(COALESCE(target_qualifier, '')))
                            NOT IN ({codes_sql})
                        AND
                        UPPER(TRIM(COALESCE(lag_qualifier, '')))
                            NOT IN ({codes_sql})
                )
                TO '{output_path}'
                (FORMAT PARQUET, COMPRESSION ZSTD)
            """)

            # Verify saved output.
            sensitivity_count = con.execute(
                "SELECT COUNT(*) FROM read_parquet(?)",
                [str(output_file)]
            ).fetchone()[0]

            # Confirm no Request Exclusion codes remain.
            remaining_exclusions = con.execute(
                f"""
                SELECT COUNT(*)
                FROM read_parquet('{output_path}')
                WHERE
                    UPPER(TRIM(COALESCE(target_qualifier, '')))
                        IN ({codes_sql})
                    OR
                    UPPER(TRIM(COALESCE(lag_qualifier, '')))
                        IN ({codes_sql})
                """
            ).fetchone()[0]

            # Reconciliation check.
            reconciliation = (
                primary_count - excluded_count
                == sensitivity_count
            )

            verification = (
                remaining_exclusions == 0
                and reconciliation
            )

            print(f"Primary observations: {primary_count:,}")
            print(f"Excluded matched pairs: {excluded_count:,}")
            print(f"Sensitivity observations: {sensitivity_count:,}")
            print(f"Remaining exclusion codes: {remaining_exclusions:,}")
            print(f"Reconciliation: {'PASS' if reconciliation else 'FAIL'}")
            print(f"Verification: {'PASS' if verification else 'FAIL'}")

            report.extend([
                f"DATASET: {name}",
                "-" * 75,
                f"Primary observations: {primary_count:,}",
                f"Excluded matched pairs: {excluded_count:,}",
                f"Sensitivity observations: {sensitivity_count:,}",
                f"Remaining exclusion codes: {remaining_exclusions:,}",
                f"Reconciliation: {'PASS' if reconciliation else 'FAIL'}",
                f"Verification: {'PASS' if verification else 'FAIL'}",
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
        # Final summary.
        # ----------------------------------------------------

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
                if total_primary - total_excluded == total_sensitivity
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
        print(f"Primary observations: {total_primary:,}")
        print(f"Excluded pairs: {total_excluded:,}")
        print(f"Sensitivity observations: {total_sensitivity:,}")
        print(f"Report saved: {REPORT_FILE}")

        if total_primary - total_excluded != total_sensitivity:
            raise RuntimeError("Overall reconciliation failed.")

        print("\nSensitivity dataset construction completed successfully.")

    finally:
        con.close()


if __name__ == "__main__":
    main()
