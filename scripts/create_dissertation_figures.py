
from pathlib import Path
import sys
import duckdb
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path.cwd()

TEMPORAL = ROOT / "reports" / "temporal_analysis"
QUALITY = ROOT / "reports" / "data_quality_audit"

OUT = ROOT / "reports" / "dissertation_figures"

METRICS = TEMPORAL / "temporal_prediction_error_metrics.csv"
SITES = TEMPORAL / "temporal_per_site_metrics.csv"

ELIG = (
    QUALITY / "temporal_eligibility"
    / "temporal_eligibility_audit.csv"
)

SITE_ELIG = (
    QUALITY / "temporal_site_eligibility"
    / "temporal_site_eligibility_audit.csv"
)

PARQUET = (
    ROOT / "data" / "processed" / "temporal_dataset"
    / "temporal_test_2025_shared_sites.parquet"
)


# ============================================================
# 2. HELPER FUNCTION
# ============================================================

def save_figure(fig, filename):

    output_path = OUT / filename

    if output_path.exists():

        print("Already exists - skipped:", filename)

        plt.close(fig)
        return

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", filename)


# ============================================================
# 3. CHECK INPUT FILES
# ============================================================

def check_files():

    required = [
        METRICS,
        SITES,
        ELIG,
        SITE_ELIG,
        PARQUET
    ]

    missing = [
        str(p) for p in required
        if not p.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing input files:\n"
            + "\n".join(missing)
        )


# ============================================================
# 4. FIGURE 1 - TEMPORAL MODEL PERFORMANCE
# ============================================================

def create_figure_1(metrics):

    filename = "figure_01_temporal_model_performance.png"

    if (OUT / filename).exists():

        print("Already exists - skipped:", filename)
        return

    data = metrics[
        metrics["concentration_band"] == "ALL"
    ].copy()

    models = [
        "TrainingMeanBaseline",
        "Ridge",
        "HistGradientBoosting"
    ]

    datasets = [
        "2025_shared_sites",
        "2025_new_sites"
    ]

    labels = [
        "Training Mean Baseline",
        "Ridge",
        "HistGradientBoosting"
    ]

    x = range(len(models))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, dataset in enumerate(datasets):

        subset = (
            data[data["dataset"] == dataset]
            .set_index("model")
            .reindex(models)
        )

        positions = [
            value + (i - 0.5) * width
            for value in x
        ]

        ax.bar(
            positions,
            subset["MAE"],
            width=width,
            label=(
                "Shared Sites"
                if i == 0
                else "New Sites"
            )
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)

    ax.set_ylabel("Mean Absolute Error (µg/m³)")

    ax.set_title(
        "Temporal Model Performance on 2025 Test Data"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, filename)


# ============================================================
# 5. FIGURE 2 - CONCENTRATION BAND ERRORS
# ============================================================

def create_figure_2(metrics):

    filename = "figure_02_concentration_band_errors.png"

    if (OUT / filename).exists():

        print("Already exists - skipped:", filename)
        return

    bands = [
        "<5",
        "5-15",
        "15-35",
        "35-100",
        "100-500",
        ">=500"
    ]

    data = metrics[
        (metrics["model"] == "HistGradientBoosting")
        & (metrics["concentration_band"] != "ALL")
    ].copy()

    datasets = [
        "2025_shared_sites",
        "2025_new_sites"
    ]

    titles = [
        "Shared Monitoring Sites",
        "New Monitoring Sites"
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    for ax, dataset, title in zip(
        axes, datasets, titles
    ):

        subset = (
            data[data["dataset"] == dataset]
            .set_index("concentration_band")
            .reindex(bands)
        )

        x = list(range(len(bands)))

        ax.bar(
            x,
            subset["MAE"]
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            bands,
            rotation=30
        )

        ax.set_xlabel(
            "Actual PM2.5 Concentration Band (µg/m³)"
        )

        ax.set_ylabel("MAE (µg/m³)")
        ax.set_title(title)

        ax.grid(axis="y", alpha=0.25)

        ax2 = ax.twinx()

        ax2.plot(
            x,
            subset["underprediction_rate_pct"],
            marker="o",
            label="Underprediction Rate"
        )

        ax2.set_ylabel(
            "Underprediction Rate (%)"
        )

        ax2.set_ylim(0, 105)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()

        ax.legend(
            h1 + h2,
            l1 + l2,
            loc="upper left"
        )

    fig.suptitle(
        "HistGradientBoosting Prediction Errors "
        "Across PM2.5 Concentration Bands"
    )

    save_figure(fig, filename)


# ============================================================
# 6. FIGURE 3 - MULTI-SITE EXTREME EPISODE
# ============================================================

def create_figure_3():

    filename = "figure_03_multisite_episode_2025-03-06.png"

    if (OUT / filename).exists():

        print("Already exists - skipped:", filename)
        return

    query = """
    SELECT
        time_local,

        ROUND(
            AVG(target_pm25)
            FILTER (WHERE site_key = 21), 1
        ) AS site_21,

        ROUND(
            AVG(target_pm25)
            FILTER (WHERE site_key = 22), 1
        ) AS site_22,

        ROUND(
            AVG(target_pm25)
            FILTER (WHERE site_key = 16), 1
        ) AS site_16,

        ROUND(
            AVG(target_pm25)
            FILTER (WHERE site_key = 25), 1
        ) AS site_25

    FROM read_parquet(?)

    WHERE state_key = 35
      AND county_key = 13
      AND CAST(date_local AS VARCHAR) = ?
      AND site_key IN (21, 22, 16, 25)

    GROUP BY time_local

    ORDER BY time_local
    """

    data = duckdb.sql(
        query,
        params=[
            str(PARQUET),
            "2025-03-06"
        ]
    ).df()

    if len(data) != 24:

        raise ValueError(
            f"Expected 24 hourly records, got {len(data)}"
        )

    data["time_label"] = (
        data["time_local"]
        .astype(str)
        .str[:5]
    )

    data.to_csv(
        OUT / "figure_03_multisite_episode_data.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    for column, label in [
        ("site_21", "Site 21"),
        ("site_22", "Site 22"),
        ("site_16", "Site 16"),
        ("site_25", "Site 25")
    ]:

        ax.plot(
            data["time_label"],
            data[column],
            marker="o",
            label=label
        )

    ax.set_xlabel(
        "Local Time - 6 March 2025"
    )

    ax.set_ylabel(
        "Hourly Mean PM2.5 (µg/m³)"
    )

    ax.set_title(
        "Hourly PM2.5 Measurements Across Four Monitoring Sites"
    )

    ax.tick_params(
        axis="x",
        rotation=45
    )

    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, filename)


# ============================================================
# 7. FIGURE 4 - SITE-LEVEL ERROR DISTRIBUTION
# ============================================================

def create_figure_4(site_metrics):

    filename = "figure_04_site_level_mae_distribution.png"

    if (OUT / filename).exists():

        print("Already exists - skipped:", filename)
        return

    data = site_metrics[
        site_metrics["model"]
        == "HistGradientBoosting"
    ]

    shared = data[
        data["dataset"] == "2025_shared_sites"
    ]["MAE"].dropna()

    new = data[
        data["dataset"] == "2025_new_sites"
    ]["MAE"].dropna()

    if shared.empty or new.empty:

        raise ValueError(
            "Site-level MAE data is incomplete."
        )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.boxplot(
        [shared, new],
        showfliers=False
    )

    # Compatible with different Matplotlib versions
    ax.set_xticks([1, 2])

    ax.set_xticklabels([
        f"Shared Sites (n={len(shared)})",
        f"New Sites (n={len(new)})"
    ])

    ax.set_ylabel(
        "Site-Level MAE (µg/m³)"
    )

    ax.set_title(
        "Distribution of Site-Level Errors "
        "for HistGradientBoosting"
    )

    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, filename)

    summary = data.groupby(
        "dataset"
    )["MAE"].agg(
        ["count", "median", "mean", "min", "max"]
    )

    summary.to_csv(
        OUT / "figure_04_site_level_mae_summary.csv"
    )


# ============================================================
# 8. FIGURE 5 - TEMPORAL DATA ELIGIBILITY
# ============================================================

def create_figure_5():

    filename = "figure_05_temporal_data_eligibility.png"

    if (OUT / filename).exists():

        print("Already exists - skipped:", filename)
        return

    data = pd.read_csv(ELIG)

    data = data.sort_values("year")

    if not data["reconciliation_pass"].astype(bool).all():

        raise ValueError(
            "Temporal eligibility reconciliation failed."
        )

    data.to_csv(
        OUT / "figure_05_temporal_eligibility_data.csv",
        index=False
    )

    site_audit = pd.read_csv(SITE_ELIG)

    site_audit.to_csv(
        OUT / "temporal_site_eligibility_audit_copy.csv",
        index=False
    )

    x = range(len(data))

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.bar(
        list(x),
        data["eligible_records"],
        label="Eligible Records"
    )

    ax.bar(
        list(x),
        data["combined_exclusions"],
        bottom=data["eligible_records"],
        label="Excluded Negative Measurements"
    )

    ax.set_xticks(list(x))

    ax.set_xticklabels(
        data["year"].astype(str)
    )

    ax.set_ylabel(
        "Number of Records"
    )

    ax.set_title(
        "Temporal Dataset Eligibility After Quality Checks"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, filename)


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("DISSERTATION FIGURE GENERATION")
    print("=" * 65)

    check_files()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nReading existing CSV files...")

    metrics = pd.read_csv(METRICS)

    site_metrics = pd.read_csv(SITES)

    print("Metrics loaded:", metrics.shape)

    print("Site metrics loaded:", site_metrics.shape)

    print("\nCreating missing figures...")

    create_figure_1(metrics)

    create_figure_2(metrics)

    create_figure_3()

    create_figure_4(site_metrics)

    create_figure_5()

    print("\n" + "=" * 65)
    print("FIGURE GENERATION COMPLETED")
    print("=" * 65)

    print("\nOutput folder:")

    print(OUT)


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nERROR:", error)

        sys.exit(1)

