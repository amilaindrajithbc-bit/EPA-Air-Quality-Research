
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")
INPUTS = {
    2024: ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    2025: ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
}
OUT = ROOT / "reports/data_quality_audit/negative_measurement_investigation"
OUT.mkdir(parents=True, exist_ok=True)

# Limits confirmed so far from the EPA parameter 88101 method table.
# Leave unverified methods blank rather than guessing.
MINIMUMS = {
    "170": -10.0,
    "181": -10.0,
    "182": -10.0,
    "183": -10.0,
    "184": -10.0,
    "209": -10.0,
    "636": 0.0,
    "638": 0.0,
    "736": 0.0,
    "738": 0.0,
    "195": 0.0,
}

con = duckdb.connect()
reports = []

for year, path in INPUTS.items():
    source = str(path).replace("\\", "/").replace("'", "''")

    df = con.execute(f"""
        SELECT
            TRIM(CAST("Method Code" AS VARCHAR)) AS method_code,
            TRY_CAST("Sample Measurement" AS DOUBLE) AS measurement,
            UPPER(TRIM(CAST("Qualifier" AS VARCHAR))) AS qualifier
        FROM read_parquet('{source}')
        WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
          AND TRY_CAST("Date GMT" AS TIMESTAMP) >=
              TIMESTAMP '{year}-01-01 00:00:00'
          AND TRY_CAST("Date GMT" AS TIMESTAMP) <
              TIMESTAMP '{year + 1}-01-01 00:00:00'
    """).fetchdf()

    for method, group in df.groupby("method_code", dropna=False):
        method = str(method)
        minimum = MINIMUMS.get(method)

        negative = group["measurement"] < 0
        row = {
            "year": year,
            "method_code": method,
            "total_records": len(group),
            "negative_records": int(negative.sum()),
            "minimum_observed": group["measurement"].min(),
            "exactly_minus_10": int((group["measurement"] == -10).sum()),
            "minimum_verified_for_audit": minimum,
            "records_below_verified_minimum": (
                int((group["measurement"] < minimum).sum())
                if minimum is not None else None
            ),
            "negative_records_with_MD": int(
                (negative & (group["qualifier"] == "MD")).sum()
            ),
        }
        reports.append(row)

result = pd.DataFrame(reports)
result.to_csv(OUT / "all_methods_negative_limit_audit.csv", index=False)

print(result.sort_values(
    ["year", "negative_records"], ascending=[True, False]
).to_string(index=False))
print(f"\nSaved: {OUT / 'all_methods_negative_limit_audit.csv'}")

con.close()
