
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUTS = {
    2024: ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    2025: ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
}

OUTPUT_DIR = ROOT / "reports/data_quality_audit/negative_measurement_investigation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Current EPA method table values for parameter 88101.
# Add other methods only after verifying their entries in the official table.
METHOD_LIMITS = {
    "170": {"minimum": -10.0, "federal_mdl": 5.0},
    "183": {"minimum": -10.0, "federal_mdl": 2.0},
    "184": {"minimum": -10.0, "federal_mdl": 2.0},
    "209": {"minimum": -10.0, "federal_mdl": 5.0},
}

con = duckdb.connect()
results = []

for year, path in INPUTS.items():
    source = str(path).replace("\\", "/").replace("'", "''")

    df = con.execute(f"""
        SELECT
            TRY_CAST("Sample Measurement" AS DOUBLE) AS measurement,
            TRIM(CAST("Method Code" AS VARCHAR)) AS method_code,
            UPPER(TRIM(CAST("Qualifier" AS VARCHAR))) AS qualifier
        FROM read_parquet('{source}')
        WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
          AND TRY_CAST("Date GMT" AS TIMESTAMP) >=
              TIMESTAMP '{year}-01-01 00:00:00'
          AND TRY_CAST("Date GMT" AS TIMESTAMP) <
              TIMESTAMP '{year + 1}-01-01 00:00:00'
    """).fetchdf()

    df["measurement"] = pd.to_numeric(df["measurement"], errors="coerce")

    for method, limits in METHOD_LIMITS.items():
        group = df[df["method_code"] == method].copy()
        minimum = limits["minimum"]

        row = {
            "year": year,
            "method_code": method,
            "federal_mdl": limits["federal_mdl"],
            "minimum_allowed_value": minimum,
            "total_records": len(group),
            "negative_records": int((group["measurement"] < 0).sum()),
            "exactly_minus_10": int((group["measurement"] == -10.0).sum()),
            "below_method_minimum": int((group["measurement"] < minimum).sum()),
            "negative_MD_records": int(
                ((group["measurement"] < 0) & (group["qualifier"] == "MD")).sum()
            ),
            "negative_without_qualifier": int(
                ((group["measurement"] < 0) & (
                    group["qualifier"].isna() |
                    (group["qualifier"] == "") |
                    (group["qualifier"] == "NAN")
                )).sum()
            ),
        }
        results.append(row)

summary = pd.DataFrame(results)
summary.to_csv(OUTPUT_DIR / "negative_method_limit_check.csv", index=False)

print(summary.to_string(index=False))
print(f"\nSaved: {OUTPUT_DIR / 'negative_method_limit_check.csv'}")

con.close()
