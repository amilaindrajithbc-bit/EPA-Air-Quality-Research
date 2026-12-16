
import streamlit as st
import plotly.express as px

from src.utils.config import APP_TITLE, APP_ICON

from src.data.data_loader import (
    validate_input_files,
    load_model_metrics,
    load_concentration_metrics,
    get_dataset_statistics,
    get_temporal_site_statistics,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# APPLICATION STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 32px;
        font-weight: 700;
        color: #17365D;
    }

    .sub-title {
        font-size: 15px;
        color: #64748b;
    }

    .section-title {
        font-size: 21px;
        font-weight: 600;
        color: #17365D;
    }

    div[data-testid="stMetric"] {
        background-color: #F3F6FA;
        padding: 16px;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🌍 EPA PM2.5")

    st.caption("Research Evaluation Dashboard")

    st.divider()

    st.subheader("Research Information")

    st.write("**Data Source:** U.S. EPA")
    st.write("**Parameter:** PM2.5 (88101)")
    st.write("**Research Period:** 2024–2025")

    st.write(
        "**Models:** Persistence, Ridge, HistGradientBoosting"
    )

    st.write(
        "**Evaluation:** Strict UTC temporal transfer"
    )

    st.divider()

    st.caption(
        "MSc Computer Science Dissertation Project"
    )


# ============================================================
# APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    'EPA PM2.5 Research & Prediction System'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-title">'
    'Environmental Data Analysis | Spatial and Temporal '
    'Generalisation | Machine Learning Evaluation'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# INPUT VALIDATION
# ============================================================

missing_files = validate_input_files()

if missing_files:

    st.error(
        "Some required research files could not be found."
    )

    for file_path in missing_files:
        st.write(f"- {file_path}")

    st.stop()


# ============================================================
# LOAD RESEARCH OUTPUTS
# ============================================================

try:

    model_metrics = load_model_metrics()

    concentration_metrics = load_concentration_metrics()

    dataset_statistics = get_dataset_statistics()

    site_statistics = get_temporal_site_statistics()

except Exception as error:

    st.error(
        f"Unable to load research data: {error}"
    )

    st.stop()


# ============================================================
# VALIDATE REPORT STRUCTURE
# ============================================================

required_metric_columns = {
    "n",
    "MAE",
    "RMSE",
    "R2",
    "Bias_pred_minus_actual",
    "Underprediction_percent",
    "dataset",
    "model",
}

required_concentration_columns = {
    "dataset",
    "model",
    "concentration_band",
    "n",
    "MAE",
    "RMSE",
}

if not required_metric_columns.issubset(
    model_metrics.columns
):

    st.error(
        "The model metrics file has an unexpected structure."
    )

    st.stop()


if not required_concentration_columns.issubset(
    concentration_metrics.columns
):

    st.error(
        "The concentration-band metrics file has "
        "an unexpected structure."
    )

    st.stop()


# ============================================================
# DATASET AND MODEL LABELS
# ============================================================

dataset_labels = {
    "2025_Shared_Sites": "Shared Monitoring Sites",
    "2025_New_Sites": "New Monitoring Sites",
}

model_labels = {
    "Persistence": "Persistence",
    "Ridge": "Ridge Regression",
    "HistGradientBoosting": "HistGradientBoosting",
}


performance_data = model_metrics.copy()

performance_data["Dataset"] = (
    performance_data["dataset"].map(dataset_labels)
)

performance_data["Model"] = (
    performance_data["model"].map(model_labels)
)

performance_data = performance_data.dropna(
    subset=["Dataset", "Model"]
)


concentration_data = concentration_metrics.copy()

concentration_data["Dataset"] = (
    concentration_data["dataset"].map(dataset_labels)
)

concentration_data["Model"] = (
    concentration_data["model"].map(model_labels)
)

concentration_data = concentration_data.dropna(
    subset=["Dataset", "Model"]
)


if performance_data.empty:

    st.error(
        "No recognised strict UTC model results were found."
    )

    st.stop()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_record_count(dataset_name):

    result = dataset_statistics[
        dataset_statistics["Dataset"] == dataset_name
    ]

    if result.empty:
        return 0

    return int(result.iloc[0]["Records"])


def get_site_count(dataset_name):

    result = site_statistics[
        site_statistics["Dataset"] == dataset_name
    ]

    if result.empty:
        return 0

    return int(
        result.iloc[0]["Physical Monitoring Sites"]
    )


# ============================================================
# RESEARCH OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">'
    'Research Overview'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Overview of the EPA PM2.5 datasets and the final "
    "strict UTC temporal transfer experiment."
)


train_records = get_record_count(
    "2024 Strict UTC Training"
)

shared_records = get_record_count(
    "2025 Shared Sites Test"
)

new_records = get_record_count(
    "2025 New Sites Test"
)

filtered_2024 = get_record_count(
    "2024 Method Filtered"
)

filtered_2025 = get_record_count(
    "2025 Method Filtered"
)

total_test_records = shared_records + new_records

total_method_filtered = filtered_2024 + filtered_2025


training_sites = get_site_count(
    "2024 Strict UTC Training"
)

shared_sites = get_site_count(
    "2025 Shared Sites Test"
)

new_sites = get_site_count(
    "2025 New Sites Test"
)


col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "2024 Training Records",
        f"{train_records:,}"
    )

with col2:

    st.metric(
        "2025 Test Records",
        f"{total_test_records:,}"
    )

with col3:

    st.metric(
        "Method-filtered Records",
        f"{total_method_filtered:,}"
    )

with col4:

    st.metric(
        "2025 Physical Sites",
        f"{shared_sites + new_sites:,}"
    )


st.divider()


# ============================================================
# DATASET OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">'
    'Dataset Overview'
    '</div>',
    unsafe_allow_html=True,
)

left, right = st.columns(2)

with left:

    st.subheader("Research Dataset Statistics")

    display_data = dataset_statistics.copy()

    display_data["Records"] = (
        display_data["Records"].map(
            lambda value: f"{value:,}"
        )
    )

    st.dataframe(
        display_data,
        width="stretch",
        hide_index=True,
    )


with right:

    st.subheader("Physical Monitoring Site Coverage")

    st.dataframe(
        site_statistics,
        width="stretch",
        hide_index=True,
    )


# ============================================================
# DATASET DISTRIBUTION
# ============================================================

st.subheader("Dataset Record Distribution")

chart_data = dataset_statistics.copy()

fig_dataset = px.bar(
    chart_data,
    x="Dataset",
    y="Records",
    color="Dataset",
    text="Records",
    title="Number of Records in Each Research Dataset",
)

fig_dataset.update_traces(
    texttemplate="%{text:,.0f}",
    textposition="outside",
)

fig_dataset.update_layout(
    showlegend=False,
    xaxis_title="Dataset",
    yaxis_title="Number of Records",
    height=420,
)

st.plotly_chart(
    fig_dataset,
    width="stretch",
)


st.divider()


# ============================================================
# TEMPORAL EXPERIMENT METHODOLOGY
# ============================================================

st.markdown(
    '<div class="section-title">'
    'Temporal Transfer Experiment'
    '</div>',
    unsafe_allow_html=True,
)

st.write(
    """
    The final temporal transfer experiment uses 2024 EPA
    observations for model training and evaluates performance
    on 2025 observations.

    The training dataset is restricted to observations before
    the 2025 UTC evaluation boundary. Evaluation is performed
    separately for previously monitored physical sites and
    new physical monitoring sites.

    The prediction approaches are Persistence, Ridge Regression,
    and HistGradientBoosting. The Persistence baseline uses the
    previous-hour PM2.5 measurement as the prediction.
    """
)

st.info(
    "The 2025 data had been explored previously and should not "
    "be described as an untouched or completely independent "
    "research holdout."
)


# ============================================================
# TEMPORAL MODEL PERFORMANCE
# ============================================================

st.markdown(
    '<div class="section-title">'
    'Temporal Model Performance'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Evaluation results from the strict UTC 2025 temporal "
    "transfer experiment."
)


# ------------------------------------------------------------
# MAE COMPARISON
# ------------------------------------------------------------

fig_mae = px.bar(
    performance_data,
    x="Model",
    y="MAE",
    color="Dataset",
    barmode="group",
    text_auto=".3f",
    title="Mean Absolute Error Comparison",
)

fig_mae.update_layout(
    xaxis_title="Model",
    yaxis_title="MAE (µg/m³)",
    height=450,
)

st.plotly_chart(
    fig_mae,
    width="stretch",
)


# ------------------------------------------------------------
# RMSE COMPARISON
# ------------------------------------------------------------

fig_rmse = px.bar(
    performance_data,
    x="Model",
    y="RMSE",
    color="Dataset",
    barmode="group",
    text_auto=".3f",
    title="Root Mean Squared Error Comparison",
)

fig_rmse.update_layout(
    xaxis_title="Model",
    yaxis_title="RMSE (µg/m³)",
    height=450,
)

st.plotly_chart(
    fig_rmse,
    width="stretch",
)


# ------------------------------------------------------------
# R-SQUARED COMPARISON
# ------------------------------------------------------------

fig_r2 = px.bar(
    performance_data,
    x="Model",
    y="R2",
    color="Dataset",
    barmode="group",
    text_auto=".3f",
    title="Coefficient of Determination Comparison",
)

fig_r2.update_layout(
    xaxis_title="Model",
    yaxis_title="R²",
    height=450,
)

st.plotly_chart(
    fig_r2,
    width="stretch",
)


# ============================================================
# DETAILED MODEL EVALUATION
# ============================================================

st.subheader("Detailed Model Evaluation")

performance_table = performance_data[
    [
        "Dataset",
        "Model",
        "n",
        "MAE",
        "RMSE",
        "R2",
        "Bias_pred_minus_actual",
        "Underprediction_percent",
    ]
].copy()

performance_table.columns = [
    "Dataset",
    "Model",
    "Observations",
    "MAE (µg/m³)",
    "RMSE (µg/m³)",
    "R²",
    "Bias (µg/m³)",
    "Underprediction (%)",
]

numeric_columns = [
    "MAE (µg/m³)",
    "RMSE (µg/m³)",
    "R²",
    "Bias (µg/m³)",
    "Underprediction (%)",
]

performance_table[numeric_columns] = (
    performance_table[numeric_columns].round(4)
)

st.dataframe(
    performance_table,
    width="stretch",
    hide_index=True,
)


# ============================================================
# CONCENTRATION-BAND ERROR ANALYSIS
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    'Concentration-Band Error Analysis'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Model MAE across different observed PM2.5 concentration bands."
)


selected_dataset = st.selectbox(
    "Select test population",
    options=[
        "2025_Shared_Sites",
        "2025_New_Sites",
    ],
    format_func=lambda value: dataset_labels[value],
)


band_data = concentration_data[
    concentration_data["dataset"] == selected_dataset
].copy()


if not band_data.empty:

    fig_band = px.bar(
        band_data,
        x="concentration_band",
        y="MAE",
        color="Model",
        barmode="group",
        text_auto=".2f",
        title=(
            "MAE by PM2.5 Concentration Band — "
            + dataset_labels[selected_dataset]
        ),
    )

    fig_band.update_layout(
        xaxis_title="Observed PM2.5 Concentration (µg/m³)",
        yaxis_title="Mean Absolute Error (µg/m³)",
        height=450,
    )

    st.plotly_chart(
        fig_band,
        width="stretch",
    )


    band_table = band_data[
        [
            "model",
            "concentration_band",
            "n",
            "MAE",
            "RMSE",
        ]
    ].copy()

    band_table.columns = [
        "Model",
        "Concentration Band",
        "Observations",
        "MAE (µg/m³)",
        "RMSE (µg/m³)",
    ]

    st.dataframe(
        band_table,
        width="stretch",
        hide_index=True,
    )

else:

    st.warning(
        "No concentration-band results are available "
        "for the selected test population."
    )


# ============================================================
# KEY RESEARCH FINDINGS
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    'Key Research Findings'
    '</div>',
    unsafe_allow_html=True,
)


for dataset_code, dataset_label in dataset_labels.items():

    subset = performance_data[
        performance_data["dataset"] == dataset_code
    ]

    if subset.empty:
        continue

    st.subheader(dataset_label)

    best_mae = subset.loc[
        subset["MAE"].idxmin()
    ]

    best_rmse = subset.loc[
        subset["RMSE"].idxmin()
    ]

    best_r2 = subset.loc[
        subset["R2"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Lowest MAE",
            best_mae["Model"],
            f"{best_mae['MAE']:.4f} µg/m³",
        )

    with col2:

        st.metric(
            "Lowest RMSE",
            best_rmse["Model"],
            f"{best_rmse['RMSE']:.4f} µg/m³",
        )

    with col3:

        st.metric(
            "Highest R²",
            best_r2["Model"],
            f"{best_r2['R2']:.4f}",
        )


st.info(
    """
    **Overall interpretation**

    Persistence achieved the lowest MAE in both 2025 test
    populations. Ridge achieved the best RMSE and R² for
    shared monitoring sites. Persistence achieved the best
    results across all three metrics for new monitoring sites.

    HistGradientBoosting did not outperform these simpler
    approaches in the overall evaluation. Error analysis also
    indicates that prediction errors increase at higher PM2.5
    concentration levels.
    """
)


# ============================================================
# RESEARCH LIMITATIONS
# ============================================================

st.divider()

st.subheader("Research Limitations")

st.write(
    """
    - The evaluation uses previously explored 2025 data.
    - The new-site evaluation population contains fewer
      observations than the shared-site population.
    - High-concentration observations are relatively rare,
      limiting the strength of conclusions about extreme events.
    - Performance metrics describe the evaluated datasets
      and should not be interpreted as proof of generalisation
      to every monitoring location or future period.
    - This application presents experimental research results;
      it is not a live operational forecasting service.
    """
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "EPA PM2.5 Research Evaluation Dashboard | "
    "MSc Computer Science Dissertation | "
    "Research data: U.S. EPA parameter 88101"
)
