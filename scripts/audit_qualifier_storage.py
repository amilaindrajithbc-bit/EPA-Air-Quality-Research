
from pathlib import Path
from datetime import datetime
import re

import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "matched_temporal_dataset_method_consistent"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "temporal_analysis"
    / "qualifier_audit"
)

DATASETS = {
    "2024_primary": INPUT_DIR / "matched_train_2024.parquet",
    "2025_shared_primary": INPUT_DIR / "matched_test_2025_shared.parquet",
    "2025_new_primary": INPUT_DIR / "matched_test_2025_new.parquet",
}

QUALIFIER_COLUMNS = [
    "target_qualifier",
    "lag_qualifier",
]

EPA_REFERENCE = (
    "https://aqs.epa.gov/aqsweb/documents/codetables/qualifiers.html"
)


# ============================================================
# 2. EPA QUALIFIER CLASSIFICATIONS
# ============================================================

# Active Request Exclusion qualifiers
REQUEST_EXCLUSION = {
    "RA", "RB", "RC", "RD", "RE",
    "RF", "RG", "RH", "RI", "RJ",
    "RK", "RL", "RM", "RN", "RO",
    "RP", "RQ", "RR", "RS", "RT",
}


# Legacy / inactive Request Exclusion qualifiers
LEGACY_REQUEST_EXCLUSION = {
    "E", "RU",
}


# Active Informational Only qualifiers
INFORMATIONAL_ONLY = {
    "IA", "IB", "IC", "ID", "IE",
    "IF", "IG", "IH", "II", "IJ",
    "IK", "IL", "IM", "IN", "IO",
    "IP", "IQ", "IR", "IS", "IT",
    "J",
}


# Legacy / inactive Informational Only qualifiers
LEGACY_INFORMATIONAL_ONLY = {
    "A", "B", "C", "D", "F", "G", "H",
    "I", "IU", "K", "L", "M", "N",
    "O", "P", "Q", "R", "S", "U", "Z",
}


# Active Quality Assurance qualifiers
QUALITY_ASSURANCE = {
    "1", "1V", "2", "3", "4", "5", "6", "7", "9",
    "CB", "CC", "CF", "CL",
    "DI", "DN",
    "EH",
    "FB", "FX",
    "HT",
    "LB", "LJ", "LK", "LL",
    "MD", "MS", "MX",
    "ND", "NS",
    "QP", "QT", "QX",
    "SB", "SP", "SQ", "SS", "SX",
    "TB", "TT",
    "V", "VB", "W",
    "X", "XC", "XS",
    "Y",
}


# Legacy / inactive Quality Assurance qualifiers
LEGACY_QUALITY_ASSURANCE = {
    "8", "PQ", "T",
}


# Null Data qualifiers
NULL_DATA = {
    "AA", "AB", "AC", "AD", "AE",
    "AF", "AG", "AH", "AI", "AJ",
    "AK", "AL", "AM", "AN", "AO",
    "AP", "AQ", "AR", "AS", "AT",
    "AU", "AV", "AW", "AX", "AY", "AZ",
    "BA", "BB", "BC", "BD", "BE", "BF",
    "BG", "BH", "BI", "BJ", "BK", "BL",
    "BM", "BN", "BR",
    "CS",
    "DA", "DL",
    "EC",
    "FI",
    "MB", "MC",
    "QV",
    "SA", "SC",
    "ST", "SV",
    "TC", "TS",
    "XX",
}


# Missing QA/QC Audit qualifiers
MISSING_QA_QC_AUDIT = {
    "1C", "1F",
}


# ============================================================
# 3. QUALIFIER NORMALISATION
# ============================================================

def normalize_qualifier(value):
    """
    Convert qualifier values into a consistent format.

    Null, empty and whitespace-only values become <BLANK>.
    Other values are converted to uppercase strings.
    """

    if value is None:
        return "<BLANK>"

    value = str(value).strip().upper()

    if value in {"", "NAN", "NONE", "NULL"}:
        return "<BLANK>"

    return value


# ============================================================
# 4. QUALIFIER CLASSIFICATION
# ============================================================

def classify_qualifier(value):
    """
    Classify an EPA AQS qualifier.

    Unknown and multiple codes are flagged for review.
    """

    code = normalize_qualifier(value)

    if code == "<BLANK>":
        return "Blank / No Qualifier"

    # Detect multiple codes stored in one field.
    if re.search(r"[,;|/+\s]", code):
        return "Multiple Codes / Needs Review"

    if code in REQUEST_EXCLUSION:
        return "Request Exclusion"

    if code in LEGACY_REQUEST_EXCLUSION:
        return "Legacy Request Exclusion"

    if code in INFORMATIONAL_ONLY:
        return "Informational Only"

    if code in LEGACY_INFORMATIONAL_ONLY:
        return "Legacy Informational Only"

    if code in QUALITY_ASSURANCE:
        return "Quality Assurance"

    if code in LEGACY_QUALITY_ASSURANCE:
        return "Legacy Quality Assurance"

    if code in NULL_DATA:
        return "Null Data"

    if code in MISSING_QA_QC_AUDIT:
        return "Missing QA/QC Audit"

    return "Unknown / Needs Review"


# ============================================================
# 5. SAFE CSV WRITING
# ============================================================

def safe_write_csv(dataframe, output_path):
    """
    Save a CSV report.

    If the original file is locked, for example by Excel,
    save a timestamped alternative instead.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        dataframe.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig",
        )

        print(f"Saved: {output_path}")

        return output_path

    except PermissionError:

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        alternative_path = output_path.with_name(
            f"{output_path.stem}_{timestamp}{output_path.suffix}"
        )

        dataframe.to_csv(
            alternative_path,
            index=False,
            encoding="utf-8-sig",
        )

        print(
            "\nWARNING: Original report could not be overwritten."
        )

        print(
            "The original file may be open in Excel."
        )

        print(
            f"Alternative report saved: {alternative_path}"
        )

        return alternative_path


# ============================================================
# 6. AUDIT ONE DATASET
# ============================================================

def audit_dataset(
    connection,
    dataset_name,
    parquet_path,
):
    """
    Audit target_qualifier and lag_qualifier.

    DuckDB performs aggregation directly on Parquet files.
    This avoids loading millions of records into Pandas.
    """

    print("\n" + "=" * 75)
    print(f"Auditing dataset: {dataset_name}")
    print("=" * 75)

    if not parquet_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {parquet_path}"
        )

    dataset_frequency = []

    for column in QUALIFIER_COLUMNS:

        print(f"\nAuditing column: {column}")

        query = f"""
            SELECT
                COALESCE(
                    NULLIF(
                        UPPER(TRIM(CAST("{column}" AS VARCHAR))),
                        ''
                    ),
                    '<BLANK>'
                ) AS qualifier_value,

                COUNT(*) AS frequency

            FROM read_parquet(?)

            GROUP BY 1

            ORDER BY frequency DESC
        """

        result = connection.execute(
            query,
            [str(parquet_path)],
        ).fetchdf()

        result["dataset"] = dataset_name

        result["qualifier_column"] = column

        result["classification"] = (
            result["qualifier_value"].apply(
                classify_qualifier
            )
        )

        dataset_frequency.append(result)

        print(
            f"Distinct qualifier values: {len(result):,}"
        )

        print(
            f"Total qualifier records: "
            f"{result['frequency'].sum():,}"
        )

    combined = pd.concat(
        dataset_frequency,
        ignore_index=True,
    )

    print(f"\nCompleted: {dataset_name}")

    return combined


# ============================================================
# 7. CLASSIFICATION SUMMARY
# ============================================================

def build_classification_summary(frequency_df):
    """
    Summarise qualifier frequencies by dataset,
    qualifier column and classification.
    """

    summary = (
        frequency_df
        .groupby(
            [
                "dataset",
                "qualifier_column",
                "classification",
            ],
            as_index=False,
        )
        .agg(
            total_records=("frequency", "sum"),

            distinct_qualifier_values=(
                "qualifier_value",
                "nunique",
            ),
        )
        .sort_values(
            [
                "dataset",
                "qualifier_column",
                "classification",
            ]
        )
    )

    return summary


# ============================================================
# 8. MANUAL REVIEW REPORT
# ============================================================

def build_review_report(frequency_df):
    """
    Extract unknown, multiple and legacy qualifier values.

    Legacy codes are reported separately for visibility.
    They are not automatically treated as unknown.
    """

    review_categories = {
        "Unknown / Needs Review",
        "Multiple Codes / Needs Review",
        "Legacy Request Exclusion",
        "Legacy Informational Only",
        "Legacy Quality Assurance",
    }

    review_df = frequency_df[
        frequency_df["classification"].isin(
            review_categories
        )
    ].copy()

    review_df = review_df.sort_values(
        [
            "dataset",
            "qualifier_column",
            "classification",
            "frequency",
        ],
        ascending=[
            True,
            True,
            True,
            False,
        ],
    )

    return review_df


# ============================================================
# 9. AUDIT VALIDATION
# ============================================================

def validate_audit(
    frequency_df,
    datasets,
):
    """
    Validate the completeness of the audit execution.
    """

    print("\n" + "=" * 75)
    print("AUDIT VALIDATION")
    print("=" * 75)

    passed = True

    expected_combinations = (
        len(datasets) * len(QUALIFIER_COLUMNS)
    )

    actual_combinations = (
        frequency_df[
            ["dataset", "qualifier_column"]
        ]
        .drop_duplicates()
        .shape[0]
    )

    # Check all datasets and columns were processed.
    if actual_combinations == expected_combinations:

        print(
            f"PASS: All {expected_combinations} "
            "dataset/column combinations audited."
        )

    else:

        print(
            "FAIL: Some dataset/column combinations "
            "were not audited."
        )

        passed = False

    # Check missing frequencies.
    if frequency_df["frequency"].isna().any():

        print("FAIL: Missing frequency values detected.")

        passed = False

    else:

        print("PASS: No missing frequency values.")

    # Check negative frequencies.
    if (frequency_df["frequency"] < 0).any():

        print("FAIL: Negative frequency values detected.")

        passed = False

    else:

        print("PASS: No negative frequency values.")

    # Check unknown and multiple qualifier occurrences.
    unknown_count = frequency_df.loc[
        frequency_df["classification"].isin(
            {
                "Unknown / Needs Review",
                "Multiple Codes / Needs Review",
            }
        ),
        "frequency",
    ].sum()

    print(
        f"\nUnknown / multiple qualifier occurrences: "
        f"{unknown_count:,}"
    )

    if unknown_count == 0:

        print(
            "PASS: No unknown or multiple qualifier "
            "occurrences detected."
        )

    else:

        print(
            "REVIEW REQUIRED: Inspect the manual review CSV."
        )

    return passed


# ============================================================
# 10. OVERALL CLASSIFICATION RESULTS
# ============================================================

def print_overall_summary(frequency_df):
    """
    Print total occurrences for each classification.
    """

    print("\n" + "=" * 75)
    print("QUALIFIER CLASSIFICATION COUNTS")
    print("=" * 75)

    overall_summary = (
        frequency_df
        .groupby(
            "classification",
            as_index=False,
        )
        .agg(
            total_occurrences=("frequency", "sum"),

            distinct_values=("qualifier_value", "nunique"),
        )
        .sort_values(
            "total_occurrences",
            ascending=False,
        )
    )

    print(
        overall_summary.to_string(index=False)
    )

    total_occurrences = (
        frequency_df["frequency"].sum()
    )

    print(
        f"\nTotal qualifier occurrences: "
        f"{total_occurrences:,}"
    )


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 75)
    print("EPA AQS QUALIFIER CLASSIFICATION AUDIT")
    print("=" * 75)

    print(f"\nEPA reference: {EPA_REFERENCE}")

    print(f"Project root: {PROJECT_ROOT}")

    print(f"Input directory: {INPUT_DIR}")

    print(f"Output directory: {OUTPUT_DIR}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Check input files
    # --------------------------------------------------------

    print("\nChecking input datasets...")

    for dataset_name, parquet_path in DATASETS.items():

        if not parquet_path.exists():

            raise FileNotFoundError(
                f"\nMissing dataset: {dataset_name}\n"
                f"Expected path: {parquet_path}"
            )

        print(
            f"FOUND: {dataset_name} "
            f"({parquet_path.name})"
        )

    # --------------------------------------------------------
    # Connect to DuckDB
    # --------------------------------------------------------

    connection = duckdb.connect(
        database=":memory:"
    )

    all_frequency_results = []

    try:

        # ----------------------------------------------------
        # Audit all datasets
        # ----------------------------------------------------

        for dataset_name, parquet_path in DATASETS.items():

            result = audit_dataset(
                connection=connection,
                dataset_name=dataset_name,
                parquet_path=parquet_path,
            )

            all_frequency_results.append(result)

        # ----------------------------------------------------
        # Combine frequency results
        # ----------------------------------------------------

        frequency_df = pd.concat(
            all_frequency_results,
            ignore_index=True,
        )

        # ----------------------------------------------------
        # Build summary and review reports
        # ----------------------------------------------------

        summary_df = build_classification_summary(
            frequency_df
        )

        review_df = build_review_report(
            frequency_df
        )

        # ----------------------------------------------------
        # Save CSV reports
        # ----------------------------------------------------

        print("\n" + "=" * 75)
        print("SAVING AUDIT REPORTS")
        print("=" * 75)

        safe_write_csv(
            frequency_df,
            OUTPUT_DIR / "qualifier_value_frequency.csv",
        )

        safe_write_csv(
            summary_df,
            OUTPUT_DIR / "qualifier_classification_summary.csv",
        )

        safe_write_csv(
            review_df,
            OUTPUT_DIR / "qualifier_values_needing_review.csv",
        )

        # ----------------------------------------------------
        # Validate audit
        # ----------------------------------------------------

        validation_passed = validate_audit(
            frequency_df=frequency_df,
            datasets=DATASETS,
        )

        # ----------------------------------------------------
        # Print overall results
        # ----------------------------------------------------

        print_overall_summary(
            frequency_df
        )

        # ----------------------------------------------------
        # Final status
        # ----------------------------------------------------

        print("\n" + "=" * 75)
        print("AUDIT COMPLETED")
        print("=" * 75)

        print(
            f"\nTotal qualifier frequency rows: "
            f"{len(frequency_df):,}"
        )

        print(
            f"Manual review rows: "
            f"{len(review_df):,}"
        )

        if validation_passed:

            print("\nBasic audit validation: PASS")

        else:

            print("\nBasic audit validation: CHECK REQUIRED")

        print("\nOutput directory:")
        print(OUTPUT_DIR)

    finally:

        connection.close()


# ============================================================
# 12. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\n" + "=" * 75)
        print("AUDIT FAILED")
        print("=" * 75)

        print(f"\nError: {error}")

        raise
