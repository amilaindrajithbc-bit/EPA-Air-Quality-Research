
from pathlib import Path
import pandas as pd
import duckdb

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "temporal_analysis"
    / "extreme_error_analysis"
    / "original_record_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUTPUT = OUTPUT_DIR / "site_25_009_2006_original_records.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "site_25_009_2006_audit_summary.txt"

# ============================================================
# 2. SITE AND DATE FILTERS
# ============================================================

STATE_CODE = 25
COUNTY_CODE = 9
SITE_NUM = 2006

START_DATE = "2024-11-08"
END_DATE = "2024-11-11"

# ============================================================
# 3. VALIDATE INPUT
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input Parquet file not found:\n{INPUT_FILE}"
    )

print("=" * 65)
print("EPA PM2.5 EXTREME SITE OBSERVATION AUDIT")
print("=" * 65)

print(f"\nInput file: {INPUT_FILE}")
print(f"Output directory: {OUTPUT_DIR}")

# ============================================================
# 4. READ ORIGINAL SITE OBSERVATIONS
# ============================================================

con = duckdb.connect()

# Escape single quotes in the path for SQL.
parquet_path = str(INPUT_FILE).replace("\\", "/").replace("'", "''")

query = f"""
SELECT *
FROM read_parquet('{parquet_path}')
WHERE TRY_CAST("State Code" AS INTEGER) = {STATE_CODE}
  AND TRY_CAST("County Code" AS INTEGER) = {COUNTY_CODE}
  AND TRY_CAST("Site Num" AS INTEGER) = {SITE_NUM}
  AND TRY_CAST("Date GMT" AS DATE)
      BETWEEN DATE '{START_DATE}' AND DATE '{END_DATE}'
ORDER BY
    "Date GMT",
    "Time GMT",
    "POC"
"""

print("\nReading observations from Parquet...")
df = con.execute(query).fetchdf()
con.close()

if df.empty:
    raise ValueError(
        "No observations found for the selected site and date range. "
        "Check the site identifiers and source dataset."
    )

print(f"\nTotal observations extracted: {len(df):,}")

# ============================================================
# 5. DATA PREPARATION
# ============================================================

measurement_column = "Sample Measurement"

if measurement_column not in df.columns:
    raise KeyError(
        f"Expected column '{measurement_column}' was not found."
    )

df[measurement_column] = pd.to_numeric(
    df[measurement_column],
    errors="coerce"
)

# Create a numeric measurement series for analysis.
measurements = df[measurement_column].dropna()

# ============================================================
# 6. SAVE ORIGINAL OBSERVATIONS
# ============================================================

df.to_csv(CSV_OUTPUT, index=False)

print(f"\nOriginal observations saved:")
print(CSV_OUTPUT)

# ============================================================
# 7. EXTREME OBSERVATION ANALYSIS
# ============================================================

high_values = df.loc[
    df[measurement_column] >= 100
].copy()

high_values.to_csv(
    OUTPUT_DIR / "site_25_009_2006_observations_ge_100.csv",
    index=False
)

# ============================================================
# 8. GENERATE AUDIT SUMMARY
# ============================================================

def distinct_values(column):
    if column not in df.columns:
        return "Column not available"

    values = (
        df[column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    return ", ".join(sorted(values)) if values else "None"


summary = []

summary.append("=" * 65)
summary.append("EPA PM2.5 ORIGINAL RECORD AUDIT")
summary.append("=" * 65)

summary.append("")
summary.append("SITE IDENTIFICATION")
summary.append(f"State Code: {STATE_CODE}")
summary.append(f"County Code: {COUNTY_CODE}")
summary.append(f"Site Number: {SITE_NUM}")

summary.append("")
summary.append("DATE RANGE")
summary.append(f"Start Date GMT: {START_DATE}")
summary.append(f"End Date GMT: {END_DATE}")

summary.append("")
summary.append("OBSERVATION COUNTS")
summary.append(f"Total observations: {len(df):,}")
summary.append(f"Valid numeric measurements: {len(measurements):,}")
summary.append(
    f"Missing/non-numeric measurements: "
    f"{df[measurement_column].isna().sum():,}"
)
summary.append(f"Measurements >= 100: {len(high_values):,}")

summary.append("")
summary.append("MEASUREMENT STATISTICS")

if not measurements.empty:
    summary.append(f"Minimum: {measurements.min()}")
    summary.append(f"Maximum: {measurements.max()}")
    summary.append(f"Mean: {measurements.mean():.4f}")
    summary.append(f"Median: {measurements.median():.4f}")
    summary.append(f"Standard deviation: {measurements.std():.4f}")
else:
    summary.append("No valid numeric measurements available.")

summary.append("")
summary.append("MONITORING SERIES AND METHOD DETAILS")

for column in [
    "POC",
    "Method Code",
    "Method Type",
    "Units of Measure",
    "Qualifier"
]:
    summary.append(f"{column}: {distinct_values(column)}")

summary.append("")
summary.append("OBSERVATIONS WITH MEASUREMENTS >= 100")

if not high_values.empty:
    display_columns = [
        col for col in [
            "Date GMT",
            "Time GMT",
            "POC",
            "Sample Measurement",
            "Units of Measure",
            "Qualifier",
            "Method Code",
            "Method Type"
        ]
        if col in high_values.columns
    ]

    summary.append(
        high_values[display_columns].to_string(index=False)
    )
else:
    summary.append("No observations >= 100 found.")

summary.append("")
summary.append("OUTPUT FILES")
summary.append(str(CSV_OUTPUT))
summary.append(
    str(OUTPUT_DIR / "site_25_009_2006_observations_ge_100.csv")
)

SUMMARY_OUTPUT.write_text(
    "\n".join(summary),
    encoding="utf-8"
)

# ============================================================
# 9. DISPLAY COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)

print(f"\nTotal observations: {len(df):,}")
print(f"Observations >= 100: {len(high_values):,}")

print("\nFiles created:")
print(f"1. {CSV_OUTPUT}")
print(f"2. {SUMMARY_OUTPUT}")
print(
    f"3. {OUTPUT_DIR / 'site_25_009_2006_observations_ge_100.csv'}"
)

print("\nOpen the output folder using:")
print(
    r"explorer reports\temporal_analysis\extreme_error_analysis\original_record_audit"
)
