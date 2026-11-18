
from pathlib import Path
import re

import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUTS = {
    2024: ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    2025: ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
}

OUTPUT_DIR = ROOT / "reports/data_quality_audit/qualifier_review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

QA = {
    "1", "1V", "2", "3", "4", "5", "6", "MD", "NS",
    "QX", "QT", "SX", "TT", "V", "VB", "W", "Y",
}
INFORM = {
    "IA", "IC", "ID", "IE", "IF", "IG", "IH", "II", "IJ",
    "IK", "IL", "IM", "IP", "IR", "IS", "IT", "J",
}
REQEXC = {
    "RA", "RF", "RG", "RH", "RI", "RJ", "RL", "RM", "RP",
    "RR", "RT",
}

def parse_codes(value):
    if value is None or pd.isna(value):
        return []
    value = str(value).strip().upper()
    if not value:
        return []
    return [
        token for token in re.split(r"[,;|\s]+", value)
        if token
    ]

def classify(code):
    if code in QA:
        return "QA"
    if code in INFORM:
        return "INFORM"
    if code in REQEXC:
        return "REQEXC"
    return "UNMAPPED"

con = duckdb.connect()
all_summaries = []
all_code_rows = []

for year, path in INPUTS.items():
    print(f"\nAuditing qualifier structure for {year}")

    if not path.exists():
        raise FileNotFoundError(path)

    escaped_path = str(path).replace("\\", "/").replace("'", "''")

    # Use the same GMT-year restriction as the previous audits.
    df = con.execute(f"""
        SELECT
            "State Code" AS state_code,
            "County Code" AS county_code,
            "Site Num" AS site_num,
            "Parameter Code" AS parameter_code,
            "POC" AS poc,
            "Date GMT" AS date_gmt,
            "Qualifier" AS qualifier
        FROM read_parquet('{escaped_path}')
        WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
          AND TRY_CAST("Date GMT" AS TIMESTAMP) >=
              TIMESTAMP '{year}-01-01 00:00:00'
          AND TRY_CAST("Date GMT" AS TIMESTAMP) <
              TIMESTAMP '{year + 1}-01-01 00:00:00'
    """).fetchdf()

    total = len(df)
    code_frequency = {}
    category_records = {"QA": 0, "INFORM": 0, "REQEXC": 0, "UNMAPPED": 0}
    records_with_qualifier = 0
    records_with_multiple_codes = 0
    records_with_multiple_categories = 0

    for value in df["qualifier"]:
        codes = parse_codes(value)
        unique_codes = set(codes)

        if unique_codes:
            records_with_qualifier += 1

        if len(unique_codes) > 1:
            records_with_multiple_codes += 1

        categories = {classify(code) for code in unique_codes}

        if len(categories) > 1:
            records_with_multiple_categories += 1

        # Count each record at most once per category.
        for category in categories:
            category_records[category] += 1

        # Count each code at most once per record.
        for code in unique_codes:
            code_frequency[code] = code_frequency.get(code, 0) + 1

    summary = {
        "year": year,
        "total_records": total,
        "records_with_any_qualifier": records_with_qualifier,
        "records_without_qualifier": total - records_with_qualifier,
        "records_with_multiple_codes": records_with_multiple_codes,
        "records_with_multiple_categories": records_with_multiple_categories,
        "unique_records_with_QA": category_records["QA"],
        "unique_records_with_INFORM": category_records["INFORM"],
        "unique_records_with_REQEXC": category_records["REQEXC"],
        "unique_records_with_UNMAPPED": category_records["UNMAPPED"],
    }
    all_summaries.append(summary)

    for code, count in sorted(
        code_frequency.items(), key=lambda item: (-item[1], item[0])
    ):
        all_code_rows.append({
            "year": year,
            "qualifier_code": code,
            "qualifier_type": classify(code),
            "records_with_code": count,
        })

    print(pd.Series(summary).to_string())

    print("\nRecords affected by each category (overlap is possible):")
    for category, count in category_records.items():
        print(f"  {category}: {count:,}")

    print(f"\nDistinct qualifier codes: {len(code_frequency)}")

pd.DataFrame(all_summaries).to_csv(
    OUTPUT_DIR / "qualifier_field_structure_summary.csv",
    index=False,
)
pd.DataFrame(all_code_rows).to_csv(
    OUTPUT_DIR / "qualifier_field_structure_code_counts.csv",
    index=False,
)

con.close()

print("\nAudit complete.")
print(f"Reports saved in: {OUTPUT_DIR}")
