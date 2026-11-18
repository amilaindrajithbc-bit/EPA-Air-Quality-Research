
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

# Page configuration is handled by app.py.
# Do not call st.set_page_config() again here.


# ============================================================
# PATHS AND CONSTANTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "reports" / "temporal_analysis"

MODEL_METRICS_FILE = REPORT_DIR / "temporal_model_metrics.csv"
CONCENTRATION_METRICS_FILE = (
    REPORT_DIR / "temporal_concentration_band_metrics.csv"
)
PREDICTION_ERROR_FILE = (
    REPORT_DIR / "temporal_prediction_error_metrics.csv"
)
SITE_METRICS_FILE = REPORT_DIR / "temporal_per_site_metrics.csv"

DATASET_LABELS = {
    "2025_shared_sites": "Shared Monitoring Sites",
    "2025_new_sites": "New Monitoring Sites",
}

MODEL_LABELS = {
    "TrainingMeanBaseline": "Training Mean Baseline",
    "Ridge": "Ridge Regression",
    "HistGradientBoosting": "HistGradientBoosting",
}

MODEL_ORDER = [
    "Training Mean Baseline",
    "Ridge Regression",
    "HistGradientBoosting",
]

DATASET_ORDER = [
    "Shared Monitoring Sites",
    "New Monitoring Sites",
]

BAND_ORDER = [
    "<5",
    "5-15",
    "15-35",
    "35-100",
    "100-500",
    ">=500",
]


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 30px;
        font-weight: 700;
        color: #17365D;
    }

    .sub-title {
        font-size: 15px;
        color: #64748b;
    }

    .section-title {
        font-size: 23px;
        font-weight: 650;
        color: #17365D;
    }

    div[data-testid="stMetric"] {
        background-color: #F3F6FA;
        padding: 14px;
        border-radius: 9px;
        border: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_csv_file(file_path, required_columns):
    """
    Load a CSV file and validate its required columns.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    dataframe = pd.read_csv(file_path)

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file_path.name} is missing columns: "
            f"{missing_columns}"
        )

    return dataframe


def prepare_labels(dataframe):
    """
    Convert internal dataset and model names into readable labels.
    """

    dataframe = dataframe.copy()

    if "dataset" in dataframe.columns:
        dataframe["Dataset"] = (
            dataframe["dataset"]
            .map(DATASET_LABELS)
            .fillna(dataframe["dataset"])
        )

    if "model" in dataframe.columns:
        dataframe["Model"] = (
            dataframe["model"]
            .map(MODEL_LABELS)
            .fillna(dataframe["model"])
        )

    return dataframe


def format_numeric_columns(dataframe, columns, decimals=4):
    """
    Format numeric columns for display without changing source data.
    """

    display_dataframe = dataframe.copy()

    for column in columns:
        if column in display_dataframe.columns:
            display_dataframe[column] = (
                pd.to_numeric(
                    display_dataframe[column],
                    errors="coerce",
                ).round(decimals)
            )

    return display_dataframe


def add_physical_site_identifier(dataframe):
    """
    Create a physical site identifier using all three EPA keys.

    Do not use site_key alone because site numbers can repeat
    between different counties and states.
    """

    dataframe = dataframe.copy()

    key_columns = [
        "state_key",
        "county_key",
        "site_key",
    ]

    for column in key_columns:
        dataframe[column] = (
            dataframe[column].astype("string").str.strip()
        )

    dataframe["physical_site_id"] = (
        dataframe["state_key"]
        + "-"
        + dataframe["county_key"]
        + "-"
        + dataframe["site_key"]
    )

    return dataframe


def show_empty_message(message):
    st.info(message)


def concentration_band_order(dataframe):
    """
    Return only concentration bands that exist in the data,
    in the intended research order.
    """

    available = dataframe["concentration_band"].dropna().unique()

    return [
        band
        for band in BAND_ORDER
        if band in available
    ]


# ============================================================
# LOAD RESEARCH OUTPUTS
# ============================================================

st.markdown(
    '<div class="main-title">Temporal Model Analysis</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-title">'
    'Evaluation of 2025 test-period performance across shared '
    'and new EPA monitoring-site populations.'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


try:

    model_metrics = load_csv_file(
        MODEL_METRICS_FILE,
        [
            "observations",
            "MAE",
            "RMSE",
            "R2",
            "dataset",
            "model",
        ],
    )

    concentration_metrics = load_csv_file(
        CONCENTRATION_METRICS_FILE,
        [
            "observations",
            "MAE",
            "RMSE",
            "R2",
            "dataset",
            "model",
            "concentration_band",
        ],
    )

    prediction_errors = load_csv_file(
        PREDICTION_ERROR_FILE,
        [
            "observations",
            "MAE",
            "RMSE",
            "R2",
            "mean_bias",
            "underprediction_count",
            "underprediction_rate_pct",
            "overprediction_rate_pct",
            "mean_actual",
            "mean_predicted",
            "dataset",
            "model",
            "concentration_band",
        ],
    )

    site_metrics = load_csv_file(
        SITE_METRICS_FILE,
        [
            "dataset",
            "model",
            "state_key",
            "county_key",
            "site_key",
            "observations",
            "MAE",
            "RMSE",
            "R2",
        ],
    )

except Exception as error:

    st.error(f"Unable to load temporal analysis results: {error}")
    st.stop()


# ============================================================
# PREPARE DATA
# ============================================================

model_metrics = prepare_labels(model_metrics)

concentration_metrics = prepare_labels(concentration_metrics)

prediction_errors = prepare_labels(prediction_errors)

site_metrics = prepare_labels(site_metrics)

numeric_columns = [
    "observations",
    "MAE",
    "RMSE",
    "R2",
    "processing_seconds",
]

for dataframe in [
    model_metrics,
    concentration_metrics,
    prediction_errors,
    site_metrics,
]:

    for column in numeric_columns:
        if column in dataframe.columns:
            dataframe[column] = pd.to_numeric(
                dataframe[column],
                errors="coerce",
            )

for column in [
    "mean_bias",
    "underprediction_count",
    "underprediction_rate_pct",
    "overprediction_rate_pct",
    "mean_actual",
    "mean_predicted",
]:

    prediction_errors[column] = pd.to_numeric(
        prediction_errors[column],
        errors="coerce",
    )
site_metrics = add_physical_site_identifier(site_metrics)

# Remove rows with incomplete physical site identifiers.
site_metrics = site_metrics.dropna(
    subset=["physical_site_id"]
)

# Add model and dataset ordering for consistent charts.
for dataframe in [
    model_metrics,
    concentration_metrics,
    prediction_errors,
    site_metrics,
]:

    if "Dataset" in dataframe.columns:
        dataframe["Dataset"] = pd.Categorical(
            dataframe["Dataset"],
            categories=DATASET_ORDER,
            ordered=True,
        )

    if "Model" in dataframe.columns:
        dataframe["Model"] = pd.Categorical(
            dataframe["Model"],
            categories=MODEL_ORDER,
            ordered=True,
        )


# ============================================================
# SIDEBAR FILTERS
# ============================================================

with st.sidebar:

    st.title("Temporal Analysis")

    st.caption("EPA PM2.5 Research Project")

    st.divider()

    st.subheader("Analysis Filters")

    selected_datasets = st.multiselect(
        "Test population",
        options=DATASET_ORDER,
        default=DATASET_ORDER,
    )

    selected_models = st.multiselect(
        "Models",
        options=MODEL_ORDER,
        default=MODEL_ORDER,
    )

    st.divider()

    st.caption(
        "Research period: 2024 training and 2025 testing"
    )

    st.caption(
        "Target: PM2.5 (µg/m³)"
    )


# Apply filters.
model_view = model_metrics[
    model_metrics["Dataset"].isin(selected_datasets)
    & model_metrics["Model"].isin(selected_models)
].copy()

concentration_view = concentration_metrics[
    concentration_metrics["Dataset"].isin(selected_datasets)
    & concentration_metrics["Model"].isin(selected_models)
].copy()

error_view = prediction_errors[
    prediction_errors["Dataset"].isin(selected_datasets)
    & prediction_errors["Model"].isin(selected_models)
].copy()

site_view = site_metrics[
    site_metrics["Dataset"].isin(selected_datasets)
    & site_metrics["Model"].isin(selected_models)
].copy()


# ============================================================
# 1. OVERALL TEMPORAL MODEL PERFORMANCE
# ============================================================

st.markdown(
    '<div class="section-title">'
    '1. Overall Temporal Model Performance'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Comparison of model performance across the 2025 "
    "shared-site and new-site test populations."
)

if model_view.empty:

    show_empty_message(
        "No overall model metrics are available for the selected filters."
    )

else:

    left, right = st.columns(2)

    with left:

        st.subheader("Mean Absolute Error (MAE)")

        fig_mae = px.bar(
            model_view,
            x="Model",
            y="MAE",
            color="Dataset",
            barmode="group",
            text_auto=".3f",
            category_orders={
                "Model": MODEL_ORDER,
                "Dataset": DATASET_ORDER,
            },
        )

        fig_mae.update_layout(
            xaxis_title="Model",
            yaxis_title="MAE (µg/m³)",
            height=400,
            legend_title="Dataset",
        )

        st.plotly_chart(
            fig_mae,
            width="stretch",
        )

    with right:

        st.subheader("Root Mean Squared Error (RMSE)")

        fig_rmse = px.bar(
            model_view,
            x="Model",
            y="RMSE",
            color="Dataset",
            barmode="group",
            text_auto=".3f",
            category_orders={
                "Model": MODEL_ORDER,
                "Dataset": DATASET_ORDER,
            },
        )

        fig_rmse.update_layout(
            xaxis_title="Model",
            yaxis_title="RMSE (µg/m³)",
            height=400,
            legend_title="Dataset",
        )

        st.plotly_chart(
            fig_rmse,
            width="stretch",
        )

    st.subheader("Coefficient of Determination (R²)")

    fig_r2 = px.bar(
        model_view,
        x="Model",
        y="R2",
        color="Dataset",
        barmode="group",
        text_auto=".4f",
        category_orders={
            "Model": MODEL_ORDER,
            "Dataset": DATASET_ORDER,
        },
    )

    fig_r2.add_hline(
        y=0,
        line_dash="dash",
        line_color="red",
    )

    fig_r2.update_layout(
        xaxis_title="Model",
        yaxis_title="R²",
        height=400,
    )

    st.plotly_chart(
        fig_r2,
        width="stretch",
    )

    st.subheader("Detailed Model Performance")

    performance_table = model_view[
        [
            "Dataset",
            "Model",
            "observations",
            "MAE",
            "RMSE",
            "R2",
        ]
    ].copy()

    performance_table.columns = [
        "Dataset",
        "Model",
        "Observations",
        "MAE",
        "RMSE",
        "R²",
    ]

    performance_table = format_numeric_columns(
        performance_table,
        ["MAE", "RMSE", "R²"],
    )

    performance_table["Observations"] = (
        performance_table["Observations"]
        .map(lambda value: f"{int(value):,}")
    )

    st.dataframe(
        performance_table,
        width="stretch",
        hide_index=True,
    )


st.divider()


# ============================================================
# 2. CONCENTRATION-BAND ERROR ANALYSIS
# ============================================================

st.markdown(
    '<div class="section-title">'
    '2. Concentration-Band Error Analysis'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Model errors are examined across observed PM2.5 concentration ranges."
)

if concentration_view.empty:

    show_empty_message(
        "No concentration-band metrics are available for the selected filters."
    )

else:

    concentration_view["concentration_band"] = (
        concentration_view["concentration_band"].astype("string")
    )

    available_bands = concentration_band_order(
        concentration_view
    )

    concentration_view["concentration_band"] = pd.Categorical(
        concentration_view["concentration_band"],
        categories=available_bands,
        ordered=True,
    )

    # --------------------------------------------------------
    # MAE AND RMSE CHARTS
    # --------------------------------------------------------

    st.subheader("MAE Across PM2.5 Concentration Bands")

    fig_band_mae = px.bar(
        concentration_view,
        x="concentration_band",
        y="MAE",
        color="Model",
        barmode="group",
        facet_col="Dataset",
        category_orders={
            "concentration_band": available_bands,
            "Model": MODEL_ORDER,
            "Dataset": DATASET_ORDER,
        },
        labels={
            "concentration_band": "Observed PM2.5 Concentration Band",
            "MAE": "MAE (µg/m³)",
        },
    )

    # Give each dataset facet its own Y-axis scale.
    fig_band_mae.update_yaxes(matches=None)

    fig_band_mae.update_layout(
        height=480,
        legend_title="Model",
    )

    st.plotly_chart(
        fig_band_mae,
        width="stretch",
    )

    st.caption(
        "The shared-site and new-site panels use independent Y-axis scales. "
        "Compare values using the axis labels rather than bar heights alone. "
        "The absence of a bar in the new-site ≥500 band indicates that "
        "there are no observations in that band."
    )

    st.subheader("RMSE Across PM2.5 Concentration Bands")

    fig_band_rmse = px.bar(
        concentration_view,
        x="concentration_band",
        y="RMSE",
        color="Model",
        barmode="group",
        facet_col="Dataset",
        category_orders={
            "concentration_band": available_bands,
            "Model": MODEL_ORDER,
            "Dataset": DATASET_ORDER,
        },
        labels={
            "concentration_band": "Observed PM2.5 Concentration Band",
            "RMSE": "RMSE (µg/m³)",
        },
    )

    # Give each dataset facet its own Y-axis scale.
    fig_band_rmse.update_yaxes(matches=None)

    fig_band_rmse.update_layout(
        height=480,
        legend_title="Model",
    )

    st.plotly_chart(
        fig_band_rmse,
        width="stretch",
    )

    st.caption(
        "The shared-site and new-site panels use independent Y-axis scales. "
        "Compare values using the axis labels rather than bar heights alone."
    ) 
        # --------------------------------------------------------
    # CONCENTRATION-BAND TABLE
    # --------------------------------------------------------

    st.subheader("Concentration-Band Metrics")

    band_table = concentration_view[
        [
            "Dataset",
            "Model",
            "concentration_band",
            "observations",
            "MAE",
            "RMSE",
            "R2",
        ]
    ].copy()

    band_table.columns = [
        "Dataset",
        "Model",
        "Concentration Band",
        "Observations",
        "MAE",
        "RMSE",
        "R²",
    ]

    band_table = format_numeric_columns(
        band_table,
        ["MAE", "RMSE", "R²"],
    )

    band_table["Observations"] = (
        band_table["Observations"]
        .map(lambda value: f"{int(value):,}")
    )

    st.dataframe(
        band_table,
        width="stretch",
        hide_index=True,
    )

    st.info(
        "Concentration-band R² values require cautious interpretation "
        "because restricting the observed range reduces target variability. "
        "MAE, RMSE and prediction bias should also be considered."
    )


st.divider()


# ============================================================
# 3. PREDICTION ERROR AND UNDERPREDICTION ANALYSIS
# ============================================================

st.markdown(
    '<div class="section-title">'
    '3. Prediction Error and Underprediction Analysis'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Examines prediction bias and the frequency of underprediction "
    "across the 2025 test populations."
)

if error_view.empty:

    show_empty_message(
        "No prediction-error metrics are available for the selected filters."
    )

else:

    # Exclude overall rows where concentration_band is null.
    band_error_view = error_view.dropna(
        subset=["concentration_band"]
    ).copy()

    band_error_view["concentration_band"] = (
        band_error_view["concentration_band"].astype("string")
    )

    available_error_bands = concentration_band_order(
        band_error_view
    )

    band_error_view["concentration_band"] = pd.Categorical(
        band_error_view["concentration_band"],
        categories=available_error_bands,
        ordered=True,
    )

    # --------------------------------------------------------
    # UNDERPREDICTION RATE
    # --------------------------------------------------------

    st.subheader("Underprediction Rate by Concentration Band")

    fig_under = px.bar(
        band_error_view,
        x="concentration_band",
        y="underprediction_rate_pct",
        color="Model",
        barmode="group",
        facet_col="Dataset",
        category_orders={
            "concentration_band": available_error_bands,
            "Model": MODEL_ORDER,
            "Dataset": DATASET_ORDER,
        },
        labels={
            "concentration_band": "Observed PM2.5 Concentration Band",
            "underprediction_rate_pct": "Underprediction Rate (%)",
        },
    )

    fig_under.update_yaxes(
        range=[0, 100],
        title="Underprediction Rate (%)",
    )

    fig_under.update_layout(
        height=460,
        legend_title="Model",
    )

    st.plotly_chart(
        fig_under,
        width="stretch",
    )

    # --------------------------------------------------------
    # OVERPREDICTION RATE
    # --------------------------------------------------------

    st.subheader("Overprediction Rate by Concentration Band")

    fig_over = px.bar(
        band_error_view,
        x="concentration_band",
        y="overprediction_rate_pct",
        color="Model",
        barmode="group",
        facet_col="Dataset",
        category_orders={
            "concentration_band": available_error_bands,
            "Model": MODEL_ORDER,
            "Dataset": DATASET_ORDER,
        },
        labels={
            "concentration_band": "Observed PM2.5 Concentration Band",
            "overprediction_rate_pct": "Overprediction Rate (%)",
        },
    )

    fig_over.update_yaxes(
        range=[0, 100],
        title="Overprediction Rate (%)",
    )

    fig_over.update_layout(
        height=460,
        legend_title="Model",
    )

    st.plotly_chart(
        fig_over,
        width="stretch",
    )

    # --------------------------------------------------------
    # MEAN PREDICTION BIAS
    # --------------------------------------------------------

    st.subheader("Mean Prediction Bias by Concentration Band")

    fig_bias = px.bar(
        band_error_view,
        x="concentration_band",
        y="mean_bias",
        color="Model",
        barmode="group",
        facet_col="Dataset",
        category_orders={
            "concentration_band": available_error_bands,
            "Model": MODEL_ORDER,
            "Dataset": DATASET_ORDER,
        },
        labels={
            "concentration_band": "Observed PM2.5 Concentration Band",
            "mean_bias": "Mean Bias (µg/m³)",
        },
    )

    fig_bias.add_hline(
        y=0,
        line_dash="dash",
        line_color="red",
    )

    fig_bias.update_layout(
        height=480,
        legend_title="Model",
    )

    st.plotly_chart(
        fig_bias,
        width="stretch",
    )

    # --------------------------------------------------------
    # ERROR DETAIL TABLE
    # --------------------------------------------------------

    st.subheader("Prediction Error Details")

    error_columns = [
        "Dataset",
        "Model",
        "concentration_band",
        "observations",
        "mean_actual",
        "mean_predicted",
        "mean_bias",
        "underprediction_count",
        "underprediction_rate_pct",
        "overprediction_rate_pct",
    ]

    error_table = error_view[error_columns].copy()

    error_table.columns = [
        "Dataset",
        "Model",
        "Concentration Band",
        "Observations",
        "Mean Actual",
        "Mean Predicted",
        "Mean Bias",
        "Underprediction Count",
        "Underprediction Rate (%)",
        "Overprediction Rate (%)",
    ]

    error_table = format_numeric_columns(
        error_table,
        [
            "Mean Actual",
            "Mean Predicted",
            "Mean Bias",
            "Underprediction Rate (%)",
            "Overprediction Rate (%)",
        ],
    )

    error_table["Observations"] = (
        error_table["Observations"]
        .map(lambda value: f"{int(value):,}")
    )

    error_table["Underprediction Count"] = (
        error_table["Underprediction Count"]
        .map(lambda value: f"{int(value):,}")
    )

    st.dataframe(
        error_table,
        width="stretch",
        hide_index=True,
    )

    st.warning(
        "High underprediction rates at elevated PM2.5 concentrations "
        "indicate an important limitation of the evaluated models. "
        "These results should not be interpreted as operational "
        "forecasting performance."
    )


st.divider()


# ============================================================
# 4. PHYSICAL MONITORING SITE PERFORMANCE
# ============================================================

st.markdown(
    '<div class="section-title">'
    '4. Physical Monitoring Site Performance'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Site-level results use the complete three-part physical site identifier."
)

if site_view.empty:

    show_empty_message(
        "No site-level metrics are available for the selected filters."
    )

else:

    # --------------------------------------------------------
    # SITE SUMMARY
    # --------------------------------------------------------

    # Each physical site appears once per model.
    # For the site summary, use HistGradientBoosting as the
    # primary evaluated model to avoid counting the same site
    # multiple times across models.

    primary_site_view = site_view[
        site_view["Model"] == "HistGradientBoosting"
    ].copy()

    if primary_site_view.empty:

        # If the user excludes HistGradientBoosting, use the
        # first selected model available in the filtered data.
        primary_model = (
            site_view["Model"].dropna().iloc[0]
        )

        primary_site_view = site_view[
            site_view["Model"] == primary_model
        ].copy()

        st.caption(
            f"Site summary is using {primary_model} because "
            "HistGradientBoosting is not selected."
        )

    # A unique physical site should occur only once in the
    # selected model's site-level results.
    primary_site_view = primary_site_view.drop_duplicates(
        subset=["Dataset", "physical_site_id"]
    )

    # Correct physical site counts: unique complete site IDs.
    site_summary = (
        primary_site_view
        .groupby("Dataset", observed=True)
        .agg(
            Physical_Sites=("physical_site_id", "nunique"),
            Total_Observations=("observations", "sum"),
            Median_Site_MAE=("MAE", "median"),
            Mean_Site_MAE=("MAE", "mean"),
            Median_Site_RMSE=("RMSE", "median"),
        )
        .reset_index()
    )

# --------------------------------------------------------
    # SITE-LEVEL BOXPLOTS
    # --------------------------------------------------------

    left, right = st.columns(2)

    with left:

        st.subheader("Distribution of Site-Level MAE")

        fig_site_mae = px.box(
            primary_site_view,
            x="Dataset",
            y="MAE",
            color="Dataset",
            category_orders={
                "Dataset": DATASET_ORDER,
            },
            labels={
                "Dataset": "Test Population",
                "MAE": "Site-Level MAE (µg/m³)",
            },
        )

        fig_site_mae.update_layout(
            showlegend=False,
            height=430,
        )

        st.plotly_chart(
            fig_site_mae,
            width="stretch",
        )

    with right:

        st.subheader("Distribution of Site-Level RMSE")

        fig_site_rmse = px.box(
            primary_site_view,
            x="Dataset",
            y="RMSE",
            color="Dataset",
            category_orders={
                "Dataset": DATASET_ORDER,
            },
            labels={
                "Dataset": "Test Population",
                "RMSE": "Site-Level RMSE (µg/m³)",
            },
        )

        fig_site_rmse.update_layout(
            showlegend=False,
            height=430,
        )

        st.plotly_chart(
            fig_site_rmse,
            width="stretch",
        )

    # --------------------------------------------------------
    # SITE-LEVEL SUMMARY TABLE
    # --------------------------------------------------------

    st.subheader("Site-Level Summary")

    summary_display = site_summary.copy()

    summary_display.columns = [
        "Dataset",
        "Physical Sites",
        "Total Observations",
        "Median Site MAE",
        "Mean Site MAE",
        "Median Site RMSE",
    ]

    summary_display = format_numeric_columns(
        summary_display,
        [
            "Median Site MAE",
            "Mean Site MAE",
            "Median Site RMSE",
        ],
    )

    summary_display["Physical Sites"] = (
        summary_display["Physical Sites"]
        .map(lambda value: f"{int(value):,}")
    )

    summary_display["Total Observations"] = (
        summary_display["Total Observations"]
        .map(lambda value: f"{int(value):,}")
    )

    st.dataframe(
        summary_display,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "The site summary uses one row per physical monitoring site "
        "and the HistGradientBoosting site-level results where available. "
        "Observation totals are therefore not multiplied by the number "
        "of evaluated models."
    )

    # --------------------------------------------------------
    # HIGHEST SITE-LEVEL MAE
    # --------------------------------------------------------

    st.subheader("Highest Site-Level MAE")

    highest_site_mae = site_view.copy()

    highest_site_mae = highest_site_mae.sort_values(
        by="MAE",
        ascending=False,
    ).head(10)

    highest_site_mae["Physical Site"] = (
        highest_site_mae["physical_site_id"]
    )

    highest_table = highest_site_mae[
        [
            "Dataset",
            "Model",
            "Physical Site",
            "observations",
            "MAE",
            "RMSE",
            "R2",
        ]
    ].copy()

    highest_table.columns = [
        "Dataset",
        "Model",
        "Physical Site",
        "Observations",
        "MAE",
        "RMSE",
        "R²",
    ]

    highest_table = format_numeric_columns(
        highest_table,
        ["MAE", "RMSE", "R²"],
    )

    highest_table["Observations"] = (
        highest_table["Observations"]
        .map(lambda value: f"{int(value):,}")
    )

    st.dataframe(
        highest_table,
        width="stretch",
        hide_index=True,
    )


st.divider()


# ============================================================
# 5. DOWNLOAD ANALYSIS RESULTS
# ============================================================

st.markdown(
    '<div class="section-title">'
    '5. Download Analysis Results'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Download the underlying CSV files used in this analysis."
)

download_col1, download_col2, download_col3, download_col4 = (
    st.columns(4)
)

with download_col1:

    st.download_button(
        label="Download Model Metrics",
        data=model_metrics.to_csv(index=False).encode("utf-8"),
        file_name="temporal_model_metrics.csv",
        mime="text/csv",
        width="stretch",
    )

with download_col2:

    st.download_button(
        label="Download Concentration Metrics",
        data=concentration_metrics.to_csv(index=False).encode("utf-8"),
        file_name="temporal_concentration_band_metrics.csv",
        mime="text/csv",
        width="stretch",
    )

with download_col3:

    st.download_button(
        label="Download Prediction Errors",
        data=prediction_errors.to_csv(index=False).encode("utf-8"),
        file_name="temporal_prediction_error_metrics.csv",
        mime="text/csv",
        width="stretch",
    )

with download_col4:

    st.download_button(
        label="Download Site Metrics",
        data=site_metrics.to_csv(index=False).encode("utf-8"),
        file_name="temporal_per_site_metrics.csv",
        mime="text/csv",
        width="stretch",
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "EPA PM2.5 Research & Prediction System | "
    "MSc Computer Science Dissertation | "
    "Research data: U.S. EPA parameter 88101"
)
