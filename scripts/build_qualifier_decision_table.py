
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")
DATA_DIR = ROOT / "data" / "processed" / "method_filtered"
OUTPUT_DIR = ROOT / "reports" / "data_quality_audit" / "qualifier_decisions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    2024: DATA_DIR / "pm25_2024_method_filtered.parquet",
    2025: DATA_DIR / "pm25_2025_method_filtered.parquet",
}

# Definitions transcribed from the official EPA AQS Qualifiers table.
EPA_CODES = {
    "1": ("Deviation from a CFR/Critical Criteria Requirement", "QA"),
    "1V": ("Data reviewed and validated", "QA"),
    "2": ("Operational Deviation", "QA"),
    "3": ("Field Issue", "QA"),
    "4": ("Lab Issue", "QA"),
    "5": ("Outlier", "QA"),
    "6": ("QAPP Issue", "QA"),
    "7": ("Below Lowest Calibration Level", "QA"),
    "9": ("Negative value detected - zero reported", "QA"),
    "MD": ("Value less than MDL", "QA"),
    "MS": ("Value reported is 1/2 MDL substituted", "QA"),
    "NS": ("Influenced by nearby source", "QA"),
    "QT": ("Temperature Sensor Questionable", "QA"),
    "QX": ("Does not meet QC criteria", "QA"),
    "SX": ("Does Not Meet Siting Criteria", "QA"),
    "TT": ("Transport Temperature is Out of Specs", "QA"),
    "V": ("Validated Value", "QA"),
    "VB": ("Value below normal; no reason to invalidate", "QA"),
    "W": ("Flow Rate Average out of Spec", "QA"),
    "Y": ("Elapsed Sample Time out of Spec", "QA"),
    "IA": ("African Dust", "INFORM"),
    "IC": ("Chemical Spills & Industrial Accidents", "INFORM"),
    "ID": ("Cleanup After a Major Disaster", "INFORM"),
    "IE": ("Demolition", "INFORM"),
    "IF": ("Fire - Canadian", "INFORM"),
    "IG": ("Fire - Mexico/Central America", "INFORM"),
    "IH": ("Fireworks", "INFORM"),
    "II": ("High Pollen Count", "INFORM"),
    "IJ": ("High Winds", "INFORM"),
    "IK": ("Infrequent Large Gatherings", "INFORM"),
    "IL": ("Other event", "INFORM"),
    "IM": ("Prescribed Fire", "INFORM"),
    "IP": ("Structural Fire", "INFORM"),
    "IR": ("Unique Traffic Disruption", "INFORM"),
    "IS": ("Volcanic Eruptions", "INFORM"),
    "IT": ("Wildfire - U.S.", "INFORM"),
    "J": ("Construction", "INFORM"),
    "RA": ("African Dust", "REQEXC"),
    "RF": ("Fire - Canadian", "REQEXC"),
    "RG": ("Fire - Mexico/Central America", "REQEXC"),
    "RH": ("Fireworks", "REQEXC"),
    "RI": ("High Pollen Count", "REQEXC"),
    "RJ": ("High Winds", "REQEXC"),
    "RL": ("Other", "REQEXC"),
    "RM": ("Prescribed Fire", "REQEXC"),
    "RP": ("Structural Fire", "REQEXC"),
    "RR": ("Unique Traffic Disruption", "REQEXC"),
    "RT": ("Wildfire - U.S.", "REQEXC"),
}

# EPA's current disallowed-qualifier list for parameter 88101.
DISALLOWED_88101 = {
    "LK", "LL", "CC", "LJ", "9", "ND", "CL", "SS", "CB"
}


def proposed_treatment(code, category):
    """
    Provisional research treatment, not an EPA instruction to delete data.
    Final decisions must be documented in the dissertation.
    """
    if code in DISALLOWED_88101:
        return "Investigate: EPA lists code as disallowed for 88101"

    if category == "REQEXC":
        return "Retain in primary; consider event-exclusion sensitivity analysis"

    if code in {"5", "QX"}:
        return "Flag for review; consider a documented sensitivity analysis"

    if category == "QA":
        return "Retain provisionally; review code-specific meaning"

    if category == "INFORM":
        return "Retain in primary; consider event-related sensitivity analysis"

    return "Unmapped: verify against the current EPA reference table"


con = duckdb.connect()

try:
    frames = []

    for year, file_path in FILES.items():
        if not file_path.exists():
            raise FileNotFoundError(f"Missing expected file: {file_path}")

        path_sql = str(file_path).replace("\\", "/").replace("'", "''")

        query = f"""
            SELECT
                {year} AS year,
                CASE
                    WHEN "Qualifier" IS NULL
                         OR TRIM(CAST("Qualifier" AS VARCHAR)) = ''
                    THEN '(blank)'
                    ELSE UPPER(TRIM(CAST("Qualifier" AS VARCHAR)))
                END AS qualifier_code,
                COUNT(*) AS record_count
            FROM read_parquet('{path_sql}')
            WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
              AND TRY_CAST("Date GMT" AS DATE) >= DATE '{year}-01-01'
              AND TRY_CAST("Date GMT" AS DATE) < DATE '{year + 1}-01-01'
            GROUP BY 1, 2
        """

        frames.append(con.execute(query).df())

    counts = pd.concat(frames, ignore_index=True)

finally:
    con.close()

rows = []

for _, row in counts.iterrows():
    code = row["qualifier_code"]
    year = int(row["year"])
    count = int(row["record_count"])

    if code == "(blank)":
        description = "No qualifier recorded"
        category = "NONE"
        treatment = "Retain provisionally"
    elif code in EPA_CODES:
        description, category = EPA_CODES[code]
        treatment = proposed_treatment(code, category)
    else:
        description = "NOT MAPPED - verify against EPA reference"
        category = "UNKNOWN"
        treatment = "Do not decide until verified"

    rows.append({
        "year": year,
        "qualifier_code": code,
        "epa_description": description,
        "epa_category": category,
        "record_count": count,
        "disallowed_for_88101": code in DISALLOWED_88101,
        "proposed_treatment": treatment,
    })

result = pd.DataFrame(rows).sort_values(
    ["qualifier_code", "year"]
)

# Put both years side by side for easier comparison.
wide_counts = result.pivot_table(
    index=[
        "qualifier_code",
        "epa_description",
        "epa_category",
        "disallowed_for_88101",
        "proposed_treatment",
    ],
    columns="year",
    values="record_count",
    fill_value=0,
    aggfunc="sum",
).reset_index()

wide_counts.columns.name = None
wide_counts = wide_counts.rename(columns={
    2024: "records_2024",
    2025: "records_2025",
})

wide_path = OUTPUT_DIR / "qualifier_decision_table.csv"
long_path = OUTPUT_DIR / "qualifier_counts_by_year.csv"
unknown_path = OUTPUT_DIR / "unmapped_qualifiers.csv"
summary_path = OUTPUT_DIR / "qualifier_audit_summary.txt"

wide_counts.to_csv(wide_path, index=False)
result.to_csv(long_path, index=False)

unknown = result[
    (result["epa_category"] == "UNKNOWN")
    | (
        (result["qualifier_code"] != "(blank)")
        & (~result["qualifier_code"].isin(EPA_CODES))
    )
]
unknown.to_csv(unknown_path, index=False)

with open(summary_path, "w", encoding="utf-8") as f:
    f.write("EPA PM2.5 QUALIFIER AUDIT\n")
    f.write("========================\n\n")
    f.write("Source: method-filtered Parquet files\n")
    f.write("Parameter code: 88101\n\n")

    for year in sorted(FILES):
        subset = result[result["year"] == year]
        total = int(subset["record_count"].sum())
        qualified = int(
            subset.loc[
                subset["qualifier_code"] != "(blank)", "record_count"
            ].sum()
        )
        disallowed = int(
            subset.loc[
                subset["disallowed_for_88101"], "record_count"
            ].sum()
        )

        f.write(f"{year}\n")
        f.write(f"Records counted: {total:,}\n")
        f.write(f"Records with a qualifier: {qualified:,}\n")
        f.write(f"Records without a qualifier: {total - qualified:,}\n")
        f.write(f"Records carrying an EPA-disallowed code: {disallowed:,}\n\n")

    f.write(f"Unmapped qualifier rows in report: {len(unknown)}\n")
    f.write(
        "Proposed treatments are provisional research decisions, "
        "not automatic EPA deletion rules.\n"
    )

print("\nQUALIFIER AUDIT COMPLETED")
print("=" * 60)
print(f"Decision table: {wide_path}")
print(f"Year-specific counts: {long_path}")
print(f"Unmapped codes: {unknown_path}")
print(f"Summary: {summary_path}")

print("\nCounts by qualifier and year:")
print(wide_counts.to_string(index=False))

if not unknown.empty:
    print("\nWARNING: Some codes need verification:")
    print(unknown[["year", "qualifier_code", "record_count"]].to_string(index=False))
