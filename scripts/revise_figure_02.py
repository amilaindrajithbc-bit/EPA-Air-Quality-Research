
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path.cwd()

METRICS = (
    ROOT
    / "reports"
    / "temporal_analysis"
    / "temporal_prediction_error_metrics.csv"
)

OUT = (
    ROOT
    / "reports"
    / "dissertation_figures"
)

OUTPUT_FILE = (
    OUT
    / "figure_02_concentration_band_errors_final.png"
)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

print("=" * 65)
print("FINAL FIGURE 2 - CONCENTRATION BAND ERRORS")
print("=" * 65)

if not METRICS.exists():
    raise FileNotFoundError(
        f"Metrics file not found: {METRICS}"
    )

OUT.mkdir(
    parents=True,
    exist_ok=True
)

metrics = pd.read_csv(METRICS)

print("\nMetrics loaded:", metrics.shape)

required_columns = [
    "model",
    "dataset",
    "concentration_band",
    "MAE",
    "underprediction_rate_pct"
]

missing_columns = [
    column
    for column in required_columns
    if column not in metrics.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


# ============================================================
# 3. FILTER HISTGRADIENTBOOSTING RESULTS
# ============================================================

data = metrics[
    (
        metrics["model"]
        == "HistGradientBoosting"
    )
    &
    (
        metrics["concentration_band"]
        != "ALL"
    )
].copy()

bands = [
    "<5",
    "5-15",
    "15-35",
    "35-100",
    "100-500",
    ">=500"
]

datasets = [
    (
        "2025_shared_sites",
        "Shared Monitoring Sites"
    ),
    (
        "2025_new_sites",
        "New Monitoring Sites"
    )
]


# ============================================================
# 4. VERIFY EXPECTED DATASETS
# ============================================================

for dataset_name, _ in datasets:

    subset = data[
        data["dataset"] == dataset_name
    ]

    if subset.empty:

        raise ValueError(
            f"No HistGradientBoosting results "
            f"found for {dataset_name}"
        )

    print(
        f"\n{dataset_name}: "
        f"{len(subset)} concentration-band records"
    )


# ============================================================
# 5. CREATE TWO-PANEL FIGURE
# ============================================================

fig, axes = plt.subplots(
    nrows=1,
    ncols=2,
    figsize=(17, 7)
)

fig.suptitle(
    "HistGradientBoosting Prediction Errors "
    "Across PM2.5 Concentration Bands",
    fontsize=16,
    y=0.98
)


# ============================================================
# 6. PLOT EACH DATASET
# ============================================================

for ax, (dataset_name, title) in zip(
    axes,
    datasets
):

    subset = data[
        data["dataset"] == dataset_name
    ].copy()

    subset = (
        subset
        .set_index("concentration_band")
        .reindex(bands)
    )

    x = np.arange(len(bands))

    mae = pd.to_numeric(
        subset["MAE"],
        errors="coerce"
    ).to_numpy(dtype=float)

    underprediction = pd.to_numeric(
        subset["underprediction_rate_pct"],
        errors="coerce"
    ).to_numpy(dtype=float)


    # --------------------------------------------------------
    # MAE BARS
    # --------------------------------------------------------

    valid_mae = np.isfinite(mae)

    ax.bar(
        x[valid_mae],
        mae[valid_mae],
        width=0.65,
        label="MAE"
    )


    # --------------------------------------------------------
    # X-AXIS
    # --------------------------------------------------------

    ax.set_xticks(x)

    ax.set_xticklabels(
        bands,
        rotation=30,
        ha="right"
    )

    # Important: reserve space for all six categories
    ax.set_xlim(
        -0.5,
        len(bands) - 0.5
    )

    ax.set_xlabel(
        "Actual PM2.5 Concentration Band (µg/m³)"
    )

    ax.set_ylabel(
        "Mean Absolute Error (µg/m³)"
    )

    ax.set_title(title)

    ax.grid(
        axis="y",
        alpha=0.25
    )


    # --------------------------------------------------------
    # UNDERPREDICTION RATE
    # --------------------------------------------------------

    ax2 = ax.twinx()

    valid_rate = np.isfinite(
        underprediction
    )

    ax2.plot(
        x[valid_rate],
        underprediction[valid_rate],
        marker="o",
        linewidth=2,
        label="Underprediction Rate"
    )

    ax2.set_ylabel(
        "Underprediction Rate (%)"
    )

    ax2.set_ylim(
        0,
        105
    )


    # --------------------------------------------------------
    # HANDLE MISSING CONCENTRATION BANDS
    # --------------------------------------------------------

    for i, band in enumerate(bands):

        if not np.isfinite(mae[i]):

            # Place annotation inside the chart
            ax.text(
                i,
                0.05,
                "No\nobservations",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                clip_on=True
            )


    # --------------------------------------------------------
    # COMBINED LEGEND
    # --------------------------------------------------------

    handles1, labels1 = (
        ax.get_legend_handles_labels()
    )

    handles2, labels2 = (
        ax2.get_legend_handles_labels()
    )

    ax.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper left",
        fontsize=9
    )


# ============================================================
# 7. FINAL LAYOUT
# ============================================================

fig.subplots_adjust(
    left=0.07,
    right=0.94,
    bottom=0.19,
    top=0.86,
    wspace=0.28
)


# ============================================================
# 8. SAVE FINAL FIGURE
# ============================================================

fig.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 9. COMPLETION
# ============================================================

print("\n" + "=" * 65)

print("FINAL FIGURE GENERATED SUCCESSFULLY")

print("=" * 65)

print("\nSaved file:")

print(OUTPUT_FILE)

print("\nAll six concentration bands are included.")

print("Missing bands are explicitly annotated.")

print("\nCompleted.")
