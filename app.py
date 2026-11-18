
import streamlit as st
import plotly.express as px

from src.utils.config import APP_TITLE, APP_ICON

from src.data.data_loader import (
    validate_input_files,
    load_model_metrics,
    load_prediction_error_metrics,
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

    st.caption("Research & Prediction System")

    st.divider()

    st.subheader("Research Information")

    st.write("**Data Source:** U.S. EPA")

    st.write("**Parameter:** PM2.5 (88101)")

    st.write("**Research Period:** 2024–2025")

    st.write("**Models:** Ridge, HistGradientBoosting")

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

    error_metrics = load_prediction_error_metrics()

    dataset_statistics = get_dataset_statistics()

    site_statistics = get_temporal_site_statistics()

except Exception as error:

    st.error(
        f"Unable to load research data: {error}"
    )

    st.stop()


# ============================================================
# KEY PERFORMANCE INDICATORS
# ============================================================

st.markdown(
    '<div class="section-title">'
    'Research Overview'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Summary of the existing EPA PM2.5 research datasets "
    "and model evaluation outputs."
)


# Get verified dataset counts

def get_record_count(dataset_name):

    result = dataset_statistics[
        dataset_statistics["Dataset"] == dataset_name
    ]

    if result.empty:
        return 0

    return int(result.iloc[0]["Records"])


train_records = get_record_count("2024 Training")

shared_records = get_record_count("2025 Shared Sites")

new_records = get_record_count("2025 New Sites")

filtered_2024 = get_record_count("2024 Method Filtered")

filtered_2025 = get_record_count("2025 Method Filtered")

total_method_filtered = filtered_2024 + filtered_2025


# Physical monitoring sites

def get_site_count(dataset_name):

    result = site_statistics[
        site_statistics["Dataset"] == dataset_name
    ]

    if result.empty:
        return 0

    return int(
        result.iloc[0]["Physical Monitoring Sites"]
    )


training_sites = get_site_count("2024 Training")

shared_sites = get_site_count("2025 Shared Sites")

new_sites = get_site_count("2025 New Sites")


col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "2024 Training Records",
        f"{train_records:,}"
    )

with col2:

    st.metric(
        "2025 Test Records",
        f"{shared_records + new_records:,}"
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
        use_container_width=True,
        hide_index=True,
    )

with right:

    st.subheader("Physical Monitoring Site Coverage")

    st.dataframe(
        site_statistics,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# DATASET DISTRIBUTION CHART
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
    use_container_width=True,
)


st.divider()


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
    "2025 test-period performance using the existing "
    "2024-trained experimental models."
)


performance_data = model_metrics.copy()

performance_data["Dataset"] = (
    performance_data["dataset"].map({
        "2025_shared_sites": "Shared Monitoring Sites",
        "2025_new_sites": "New Monitoring Sites",
    })
)

performance_data["Model"] = performance_data["model"].map({
    "TrainingMeanBaseline": "Training Mean Baseline",
    "Ridge": "Ridge Regression",
    "HistGradientBoosting": "HistGradientBoosting",
})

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
    use_container_width=True,
)


# ============================================================
# MODEL PERFORMANCE TABLE
# ============================================================

st.subheader("Detailed Model Evaluation")

performance_table = performance_data[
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

st.dataframe(
    performance_table,
    use_container_width=True,
    hide_index=True,
)


# ============================================================
# RESEARCH FINDINGS
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    'Key Research Findings'
    '</div>',
    unsafe_allow_html=True,
)

hgb_results = performance_data[
    performance_data["Model"] == "HistGradientBoosting"
]

if not hgb_results.empty:

    for _, row in hgb_results.iterrows():

        st.write(
            f"**{row['Dataset']}** — "
            f"MAE: {row['MAE']:.4f} µg/m³, "
            f"RMSE: {row['RMSE']:.4f} µg/m³, "
            f"R²: {row['R2']:.4f}"
        )

st.info(
    "HistGradientBoosting achieved the lowest MAE among "
    "the three evaluated model approaches in both 2025 "
    "test populations. Its R² values remain low, indicating "
    "limited overall explanatory performance."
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
