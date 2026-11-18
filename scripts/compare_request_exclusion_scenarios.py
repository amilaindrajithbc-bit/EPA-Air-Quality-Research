
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_DIR = (
    ROOT / "reports" / "data_quality_audit"
    / "request_exclusion_temporal_audit"
)

OUTPUT_DIR = INPUT_DIR / "scenario_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results = []

for year in (2024, 2025):
    file_path = (
        INPUT_DIR
        / f"request_exclusion_pair_combinations_{year}.csv"
    )

    df = pd.read_csv(file_path)

    # Ensure the flag columns are integers.
    df["target_flagged"] = df["target_flagged"].astype(int)
    df["lag_flagged"] = df["lag_flagged"].astype(int)

    total_pairs = int(df["pair_count"].sum())

    scenarios = {
        "Baseline: retain all pairs": pd.Series(
            [True] * len(df), index=df.index
        ),
        "Exclude flagged targets": df["target_flagged"] == 0,
        "Exclude flagged lags": df["lag_flagged"] == 0,
        "Exclude either flagged observation": (
            (df["target_flagged"] == 0)
            & (df["lag_flagged"] == 0)
        ),
    }

    for scenario_name, mask in scenarios.items():
        retained = int(df.loc[mask, "pair_count"].sum())
        removed = total_pairs - retained

        results.append({
            "year": year,
            "scenario": scenario_name,
            "baseline_pairs": total_pairs,
            "retained_pairs": retained,
            "removed_pairs": removed,
            "retained_percentage": round(
                retained / total_pairs * 100, 4
            ),
            "removed_percentage": round(
                removed / total_pairs * 100, 4
            ),
        })

summary = pd.DataFrame(results)

output_file = (
    OUTPUT_DIR / "request_exclusion_scenario_comparison.csv"
)
summary.to_csv(output_file, index=False)

print("\nREQUEST EXCLUSION SCENARIO COMPARISON")
print(summary.to_string(index=False))
print(f"\nSaved: {output_file}")
print("\nNo source Parquet files were modified.")
