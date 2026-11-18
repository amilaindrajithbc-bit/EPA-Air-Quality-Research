
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILES = {
    2024: ROOT / "data" / "processed" / "method_filtered"
          / "pm25_2024_method_filtered.parquet",
    2025: ROOT / "data" / "processed" / "method_filtered"
          / "pm25_2025_method_filtered.parquet",
}

OUTPUT_DIR = (
    ROOT / "reports" / "data_quality_audit"
    / "qualifier_decisions"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Official EPA disallowed-qualifier list for parameter 88101.
DISALLOWED = {
    "LK": "Analyte identified; reported value may be biased high",
    "LL": "Analyte identified; reported value may be biased low",
    "CC": "Clean canister residue",
    "LJ": "Analyte identification acceptable; reported value is an estimate",
    "9": "Negative value detected - zero reported",
    "ND": "No value detected, zero reported",
    "CL": "Surrogate recoveries outside control limits",
    "SS": "Value substituted from secondary monitor",
    "CB": "Values have been blank corrected",
}

con = duckdb.connect()
results = []

try:
    for year, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        path_sql = str(path).replace("\\", "/").replace("'", "''")

        for code, description in DISALLOWED.items():
            query = f"""
                SELECT COUNT(*) AS record_count
                FROM read_parquet('{path_sql}')
                WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
                  AND TRY_CAST("Date GMT" AS DATE)
                      >= DATE '{year}-01-01'
                  AND TRY_CAST("Date GMT" AS DATE)
                      < DATE '{year + 1}-01-01'
                  AND UPPER(TRIM(CAST("Qualifier" AS VARCHAR))) = ?
            """

            count = con.execute(query, [code]).fetchone()[0]

            results.append({
                "year": year,
                "parameter_code": 88101,
                "qualifier_code": code,
                "epa_description": description,
                "record_count": int(count),
            })
finally:
    con.close()

df = pd.DataFrame(results)

output_path = OUTPUT_DIR / "verified_disallowed_qualifier_counts.csv"
df.to_csv(output_path, index=False)

print("\nEPA DISALLOWED-QUALIFIER VERIFICATION")
print("=" * 65)
print(df.to_string(index=False))

print("\nTOTAL MATCHES BY YEAR")
print(df.groupby("year")["record_count"].sum().to_string())

print(f"\nSaved: {output_path}")
print("\nReference:")
print(
    "https://aqs.epa.gov/aqsweb/documents/codetables/"
    "disallowed_qualifiers.html"
)
