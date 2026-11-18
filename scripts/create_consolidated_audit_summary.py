
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")
REPORTS = ROOT / "reports" / "data_quality_audit"
OUTPUT_DIR = REPORTS / "consolidated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Results verified by the audit scripts already run.
annual = pd.DataFrame([
    {
        "year": 2024,
        "original_annual_records": 8_139_551,
        "method_filtered_records": 8_019_863,
        "invalid_timestamps": 0,
        "records_missing_series_key": 0,
        "duplicate_key_groups": 0,
        "excess_duplicate_rows": 0,
        "exact_one_hour_pairs": 7_984_657,
        "negative_measurements": 211_151,
        "zero_measurements": 86_405,
        "records_ge_100": 2_823,
        "records_ge_500": 54,
        "records_ge_1000": 4,
        "qualified_records": 642_265,
        "blank_qualifier_records": 7_377_598,
        "disallowed_qualifier_matches": 0,
    },
    {
        "year": 2025,
        "original_annual_records": 8_367_660,
        "method_filtered_records": 8_282_535,
        "invalid_timestamps": 0,
        "records_missing_series_key": 0,
        "duplicate_key_groups": 0,
        "excess_duplicate_rows": 0,
        "exact_one_hour_pairs": 8_248_438,
        "negative_measurements": 196_839,
        "zero_measurements": 71_532,
        "records_ge_100": 4_945,
        "records_ge_500": 165,
        "records_ge_1000": 14,
        "qualified_records": 688_683,
        "blank_qualifier_records": 7_593_852,
        "disallowed_qualifier_matches": 0,
    },
])

# Temporal pairs containing negative measurements.
negative_pairs = pd.DataFrame([
    {
        "year": 2024,
        "exact_hour_pairs": 7_984_657,
        "negative_target_pairs": 207_693,
        "negative_lag_pairs": 208_084,
        "pairs_with_either_negative": 339_190,
        "pairs_both_nonnegative": 7_645_467,
        "pairs_both_negative": 76_587,
    },
    {
        "year": 2025,
        "exact_hour_pairs": 8_248_438,
        "negative_target_pairs": 193_301,
        "negative_lag_pairs": 193_948,
        "pairs_with_either_negative": 315_160,
        "pairs_both_nonnegative": 7_933_278,
        "pairs_both_negative": 72_089,
    },
])

annual_path = OUTPUT_DIR / "consolidated_annual_audit.csv"
pairs_path = OUTPUT_DIR / "consolidated_negative_pair_audit.csv"
summary_path = OUTPUT_DIR / "consolidated_audit_summary.txt"

annual.to_csv(annual_path, index=False)
negative_pairs.to_csv(pairs_path, index=False)

with open(summary_path, "w", encoding="utf-8") as f:
    f.write("EPA PM2.5 CONSOLIDATED DATA-QUALITY AUDIT\n")
    f.write("=" * 48 + "\n\n")
    f.write("Project: EPA hourly PM2.5, parameter 88101\n")
    f.write("Original source data and method-filtered data are distinguished.\n")
    f.write("No source files were modified by this summary script.\n\n")

    for _, row in annual.iterrows():
        f.write(f"YEAR {int(row['year'])}\n")
        f.write("-" * 30 + "\n")
        for col, value in row.items():
            if col == "year":
                continue
            f.write(f"{col}: {int(value):,}\n")
        f.write("\n")

    f.write("NEGATIVE-MEASUREMENT TEMPORAL PAIR AUDIT\n")
    f.write("-" * 42 + "\n")
    for _, row in negative_pairs.iterrows():
        f.write(f"\nYEAR {int(row['year'])}\n")
        for col, value in row.items():
            if col == "year":
                continue
            f.write(f"{col}: {int(value):,}\n")

    f.write(
        "\nCaution: This summary consolidates previously reported results. "
        "It does not independently rerun or validate the source-data queries. "
        "Qualifier definitions and final modelling inclusion rules remain "
        "subject to verification and documented approval.\n"
    )

print("\nCONSOLIDATED AUDIT SUMMARY CREATED")
print("=" * 48)
print(f"Annual audit: {annual_path}")
print(f"Negative-pair audit: {pairs_path}")
print(f"Text summary: {summary_path}")

print("\nAnnual results:")
print(annual.to_string(index=False))

print("\nNegative-pair results:")
print(negative_pairs.to_string(index=False))
