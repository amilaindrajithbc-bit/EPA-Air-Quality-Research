
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")
CSV = ROOT / "reports" / "baseline_site_metrics_2025.csv"
OUT = ROOT / "reports" / "baseline_site_comparison_2025.txt"

con = duckdb.connect()
csv_path = str(CSV).replace("\\", "/")

sites = con.execute(f"""
    SELECT *
    FROM read_csv_auto('{csv_path}', header = true)
""").fetchdf()

print("\nTOP 10 SITES BY MAE (HIGHEST ERROR)")
print(
    sites.sort_values("mae", ascending=False)
    .head(10)
    .to_string(index=False)
)

print("\nBOTTOM 10 SITES BY MAE (LOWEST ERROR)")
print(
    sites.sort_values("mae", ascending=True)
    .head(10)
    .to_string(index=False)
)

print("\nSITES WITH AT LEAST 10,000 EVALUATED PAIRS")
print(
    sites[sites["evaluated_pairs"] >= 10000]
    .sort_values("mae", ascending=False)
    .head(10)
    .to_string(index=False)
)

with open(OUT, "w", encoding="utf-8") as f:
    f.write("TOP 10 SITES BY MAE\n")
    f.write(
        sites.sort_values("mae", ascending=False)
        .head(10).to_string(index=False)
    )
    f.write("\n\nBOTTOM 10 SITES BY MAE\n")
    f.write(
        sites.sort_values("mae", ascending=True)
        .head(10).to_string(index=False)
    )
    f.write("\n\nHIGHEST MAE AMONG SITES WITH >= 10000 PAIRS\n")
    f.write(
        sites[sites["evaluated_pairs"] >= 10000]
        .sort_values("mae", ascending=False)
        .head(10).to_string(index=False)
    )

print(f"\nSaved comparison to: {OUT}")
