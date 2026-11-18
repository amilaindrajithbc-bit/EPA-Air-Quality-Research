
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_FILE = (
    ROOT / "reports" / "data_quality_audit"
    / "verified_qualifier_summary"
    / "verified_qualifier_summary.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "data_quality_audit"
    / "qualifier_category_summary"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

summary = (
    df.groupby(
        ["year", "official_category"],
        dropna=False,
        as_index=False,
    )
    .agg(
        record_count=("record_count", "sum"),
        negative_count=("negative_count", "sum"),
        zero_count=("zero_count", "sum"),
        positive_count=("positive_count", "sum"),
    )
)

summary["negative_percentage"] = (
    summary["negative_count"]
    / summary["record_count"]
    * 100
).round(3)

summary["percentage_of_year_records"] = (
    summary["record_count"]
    / summary.groupby("year")["record_count"].transform("sum")
    * 100
).round(3)

summary = summary.sort_values(
    ["year", "record_count"],
    ascending=[True, False],
)

output_file = OUTPUT_DIR / "qualifier_category_summary.csv"
summary.to_csv(output_file, index=False)

print("\nQUALIFIER CATEGORY SUMMARY")
print(summary.to_string(index=False))
print(f"\nSaved: {output_file}")
print("\nNo source data was modified.")
