
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_DIR = (
    ROOT / "reports/data_quality_audit/filtered_measurement_quality"
)
OUTPUT_DIR = (
    ROOT / "reports/data_quality_audit/qualifier_review"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for year in (2024, 2025):
    path = INPUT_DIR / f"qualifier_counts_{year}.csv"

    df = pd.read_csv(path, dtype=str).fillna("")

    # Preserve the original qualifier code and record count.
    df["qualifier"] = df["qualifier"].str.strip().str.upper()
    df["records"] = pd.to_numeric(df["records"], errors="coerce").fillna(0)

    df = df[df["qualifier"] != ""].sort_values(
        "records", ascending=False
    )

    output = OUTPUT_DIR / f"all_qualifier_codes_{year}.csv"
    df.to_csv(output, index=False)

    print(f"\n{'=' * 55}")
    print(f"ALL QUALIFIER CODES: {year}")
    print(f"Distinct codes: {len(df)}")
    print(f"Records represented in qualifier report: {df['records'].sum():,.0f}")
    print(df.to_string(index=False))
    print(f"Saved: {output}")

print("\nQualifier-code review completed.")
