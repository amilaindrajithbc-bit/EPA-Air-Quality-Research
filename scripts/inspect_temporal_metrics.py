
from pathlib import Path
import pandas as pd

REPORT_DIR = Path("reports/temporal_analysis")

FILES = [
    "temporal_concentration_band_metrics.csv",
    "temporal_prediction_error_metrics.csv",
]


def inspect_file(filename):
    path = REPORT_DIR / filename

    print("\n" + "=" * 80)
    print(f"FILE: {filename}")
    print("=" * 80)

    if not path.exists():
        print(f"File not found: {path}")
        return

    df = pd.read_csv(path)

    print("\nColumns:")
    print(df.columns.tolist())

    if "concentration_band" in df.columns:
        print("\nConcentration-band values:")
        print(df["concentration_band"].value_counts(dropna=False).to_string())

    if "dataset" in df.columns and "model" in df.columns:
        group_columns = ["dataset", "model"]

        if "concentration_band" in df.columns:
            group_columns.append("concentration_band")

        numeric_columns = [
            col for col in [
                "observations",
                "MAE",
                "RMSE",
                "R2",
                "mean_bias",
                "underprediction_rate_pct",
                "overprediction_rate_pct",
            ]
            if col in df.columns
        ]

        print("\nGrouped results:")
        print(
            df.groupby(
                group_columns,
                dropna=False
            )[numeric_columns]
            .agg({
                col: "sum" if col == "observations" else "first"
                for col in numeric_columns
            })
            .to_string()
        )

    if "overprediction_rate_pct" in df.columns:
        print("\nOverprediction-rate range:")
        print(df["overprediction_rate_pct"].describe().to_string())

    if "underprediction_rate_pct" in df.columns:
        print("\nUnderprediction-rate range:")
        print(df["underprediction_rate_pct"].describe().to_string())


if __name__ == "__main__":
    for filename in FILES:
        inspect_file(filename)
