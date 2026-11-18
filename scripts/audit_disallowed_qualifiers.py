
from pathlib import Path
import re

import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUTS = {
    2024: ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    2025: ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
}

OUTPUT_DIR = ROOT / "reports/data_quality_audit/disallowed_qualifier_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# EPA disallowed-qualifier reference list for parameter 88101.
DISALLOWED = {"LK", "LL", "CC", "LJ", "9", "ND", "CL", "SS", "CB"}

con = duckdb.connect()

def quote_path(path):
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"

def parse_qualifiers(value):
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []

    # Qualifier codes may be separated by commas, semicolons,
    # pipes, or whitespace in a combined field.
    return [
        token.upper()
        for token in re.split(r"[,;|\s]+", text)
        if token
    ]

year_summaries = []
all_code_counts = []

for year, path in INPUTS.items():
    print(f"\nAuditing {year}: {path}")

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    source = quote_path(path)

    # Restrict to the intended parameter and GMT calendar year.
    df = con.execute(f"""
        SELECT
            "Date GMT" AS date_gmt,
            "Parameter Code" AS parameter_code,
            "Qualifier" AS qualifier
        FROM read_parquet({source})
        WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
          AND TRY_CAST("Date GMT" AS TIMESTAMP) >=
              TIMESTAMP '{year}-01-01 00:00:00'
          AND TRY_CAST("Date GMT" AS TIMESTAMP) <
              TIMESTAMP '{year + 1}-01-01 00:00:00'
    """).fetchdf()

    total_records = len(df)
    code_counts = {}
    flagged_rows = 0
    combination_counts = {}

    for value in df["qualifier"]:
        codes = parse_qualifiers(value)
        matched = sorted(set(codes) & DISALLOWED)

        for code in set(codes):
            code_counts[code] = code_counts.get(code, 0) + 1

        if matched:
            flagged_rows += 1
            combination = "+".join(matched)
            combination_counts[combination] = (
                combination_counts.get(combination, 0) + 1
            )

    for code in sorted(DISALLOWED):
        all_code_counts.append({
            "year": year,
            "qualifier_code": code,
            "records_with_code": code_counts.get(code, 0),
        })

    summary = {
        "year": year,
        "total_records": total_records,
        "records_with_any_disallowed_qualifier": flagged_rows,
        "records_without_disallowed_qualifier": total_records - flagged_rows,
        "percentage_with_disallowed_qualifier": (
            100 * flagged_rows / total_records if total_records else 0
        ),
    }
    year_summaries.append(summary)

    pd.DataFrame([
        {
            "year": year,
            "qualifier_code": code,
            "records_with_code": code_counts.get(code, 0),
        }
        for code in sorted(code_counts)
    ]).to_csv(
        OUTPUT_DIR / f"all_qualifier_code_counts_{year}.csv",
        index=False
    )

    pd.DataFrame([
        {
            "year": year,
            "disallowed_qualifier_combination": combination,
            "records": count,
        }
        for combination, count in sorted(
            combination_counts.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]).to_csv(
        OUTPUT_DIR / f"disallowed_qualifier_combinations_{year}.csv",
        index=False
    )

    print(pd.Series(summary).to_string())
    print("\nCounts for EPA disallowed qualifier codes:")
    for code in sorted(DISALLOWED):
        print(f"  {code}: {code_counts.get(code, 0):,}")

pd.DataFrame(year_summaries).to_csv(
    OUTPUT_DIR / "disallowed_qualifier_summary.csv",
    index=False
)

pd.DataFrame(all_code_counts).to_csv(
    OUTPUT_DIR / "disallowed_qualifier_counts_both_years.csv",
    index=False
)

con.close()

print("\nAudit completed.")
print(f"Reports saved in: {OUTPUT_DIR}")
