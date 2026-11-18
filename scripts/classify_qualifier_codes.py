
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

# Official EPA AQS qualifier type and description mappings
# for codes observed in the current audit.
QA = {
    "1": ("Deviation from a CFR/Critical Criteria Requirement", "QA"),
    "1V": ("Data reviewed and validated", "QA"),
    "2": ("Operational Deviation", "QA"),
    "3": ("Field Issue", "QA"),
    "4": ("Lab Issue", "QA"),
    "5": ("Outlier", "QA"),
    "6": ("QAPP Issue", "QA"),
    "MD": ("Value less than MDL", "QA"),
    "NS": ("Influenced by nearby source", "QA"),
    "QX": ("Does not meet QC criteria", "QA"),
    "QT": ("Temperature Sensor Questionable", "QA"),
    "SX": ("Does Not Meet Siting Criteria", "QA"),
    "TT": ("Transport Temperature is Out of Specs", "QA"),
    "V": ("Validated Value", "QA"),
    "VB": ("Value below normal; no reason to invalidate", "QA"),
    "W": ("Flow Rate Average out of Spec", "QA"),
    "Y": ("Elapsed Sample Time out of Spec", "QA"),
}

INFORM = {
    "IA": "African Dust",
    "IC": "Chemical Spills & Industrial Accidents",
    "ID": "Cleanup After a Major Disaster",
    "IE": "Demolition",
    "IF": "Fire - Canadian",
    "IG": "Fire - Mexico/Central America",
    "IH": "Fireworks",
    "II": "High Pollen Count",
    "IJ": "High Winds",
    "IK": "Infrequent Large Gatherings",
    "IL": "Other",
    "IM": "Prescribed Fire",
    "IP": "Structural Fire",
    "IR": "Unique Traffic Disruption",
    "IS": "Volcanic Eruptions",
    "IT": "Wildfire - U.S.",
    "J": "Construction",
}

REQEXC = {
    "RA": "African Dust",
    "RF": "Fire - Canadian",
    "RG": "Fire - Mexico/Central America",
    "RH": "Fireworks",
    "RI": "High Pollen Count",
    "RJ": "High Winds",
    "RL": "Other",
    "RM": "Prescribed Fire",
    "RP": "Structural Fire",
    "RR": "Unique Traffic Disruption",
    "RT": "Wildfire - U.S.",
}

def classify(code):
    if code in QA:
        description, category = QA[code]
        return category, description

    if code in INFORM:
        return "INFORM", INFORM[code]

    if code in REQEXC:
        return "REQEXC", REQEXC[code]

    return "UNMAPPED", "Verify against current EPA reference"

all_reports = []

for year in (2024, 2025):
    source = INPUT_DIR / f"qualifier_counts_{year}.csv"

    if not source.exists():
        raise FileNotFoundError(f"Missing report: {source}")

    df = pd.read_csv(source, dtype=str).fillna("")

    df["qualifier"] = df["qualifier"].str.strip().str.upper()
    df["records"] = pd.to_numeric(
        df["records"], errors="coerce"
    ).fillna(0)

    # Keep the measurement-quality columns if available.
    for col in (
        "negative_measurements",
        "measurements_ge_100",
        "measurements_ge_500",
        "measurements_ge_1000",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            ).fillna(0)

    classified = df["qualifier"].apply(classify)
    df["qualifier_type"] = classified.apply(lambda x: x[0])
    df["official_description"] = classified.apply(lambda x: x[1])
    df["year"] = year

    output = OUTPUT_DIR / f"classified_qualifiers_{year}.csv"
    df.to_csv(output, index=False)

    all_reports.append(df)

    print(f"\n{'=' * 65}")
    print(f"QUALIFIER CLASSIFICATION: {year}")
    print(f"{'=' * 65}")

    summary_columns = {
        "records": "qualifier_code_record_count",
    }
    summary = (
        df.groupby("qualifier_type", dropna=False)
        .agg(**{
            "qualifier_codes": ("qualifier", "nunique"),
            "qualifier_code_record_count": ("records", "sum"),
        })
        .reset_index()
    )
    print(summary.to_string(index=False))

    unmapped = df[df["qualifier_type"] == "UNMAPPED"]
    if not unmapped.empty:
        print("\nWARNING: Verify these codes manually:")
        print(unmapped[["qualifier", "records"]].to_string(index=False))
    else:
        print("\nAll observed codes have a classification mapping.")

    print(f"Saved: {output}")

combined = pd.concat(all_reports, ignore_index=True)

combined.to_csv(
    OUTPUT_DIR / "classified_qualifiers_both_years.csv",
    index=False,
)

combined_summary = (
    combined.groupby(
        ["year", "qualifier_type"], dropna=False
    )
    .agg(
        qualifier_codes=("qualifier", "nunique"),
        qualifier_code_record_count=("records", "sum"),
    )
    .reset_index()
)

combined_summary.to_csv(
    OUTPUT_DIR / "qualifier_type_summary_both_years.csv",
    index=False,
)

print("\nCombined classification report saved.")
print(f"Output directory: {OUTPUT_DIR}")
print("\nClassification completed.")
