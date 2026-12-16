from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports" / "temporal_analysis"

STRICT_DIR = REPORT_DIR / "temporal_transfer_2025_utc_strict"
STRICT_METRICS_FILE = STRICT_DIR / "temporal_transfer_2025_utc_strict_metrics.csv"
STRICT_BANDS_FILE = STRICT_DIR / "temporal_transfer_2025_utc_strict_concentration_bands.csv"
STRICT_CONFIG_FILE = STRICT_DIR / "temporal_transfer_2025_utc_strict_config.json"
STRICT_SUMMARY_FILE = STRICT_DIR / "temporal_transfer_2025_utc_strict_summary.txt"

HISTORICAL_MODEL_FILE = REPORT_DIR / "temporal_model_metrics.csv"
HISTORICAL_BANDS_FILE = REPORT_DIR / "temporal_concentration_band_metrics.csv"
HISTORICAL_ERRORS_FILE = REPORT_DIR / "temporal_prediction_error_metrics.csv"
HISTORICAL_SITES_FILE = REPORT_DIR / "temporal_per_site_metrics.csv"


DATASET_ORDER = [
    "Shared Monitoring Sites",
    "New Monitoring Sites",
]

STRICT_DATASET_LABELS = {
    "2025_Shared_Sites": "Shared Monitoring Sites",
    "2025_New_Sites": "New Monitoring Sites",
}

STRICT_MODEL_LABELS = {
    "Persistence": "Persistence",
    "Ridge": "Ridge Regression",
    "HistGradientBoosting": "HistGradientBoosting",
}

STRICT_MODEL_ORDER = [
    "Persistence",
    "Ridge Regression",
    "HistGradientBoosting",
]

HISTORICAL_DATASET_LABELS = {
    "2025_shared_sites": "Shared Monitoring Sites",
    "2025_new_sites": "New Monitoring Sites",
}

HISTORICAL_MODEL_LABELS = {
    "TrainingMeanBaseline": "Training-Mean Baseline",
    "Ridge": "Ridge Regression",
    "HistGradientBoosting": "HistGradientBoosting",
}

HISTORICAL_MODEL_ORDER = [
    "Training-Mean Baseline",
    "Ridge Regression",
    "HistGradientBoosting",
]

BAND_ORDER = ["<5", "5-15", "15-35", "35-100", "100-500", ">=500"]


# ============================================================
# DATA ACCESS
# ============================================================

def read_optional_csv(
    path: Path,
    dtype: dict | None = None,
) -> tuple[pd.DataFrame, str | None]:
    if not path.is_file():
        return pd.DataFrame(), f"File not found: {path}"

    try:
        return pd.read_csv(path, dtype=dtype), None
    except Exception as exc:
        return pd.DataFrame(), f"Could not read {path.name}: {exc}"


def read_optional_json(
    path: Path,
) -> tuple[dict | list | None, str | None]:
    if not path.is_file():
        return None, f"File not found: {path}"

    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle), None
    except Exception as exc:
        return None, f"Could not read {path.name}: {exc}"


def read_optional_text(
    path: Path,
) -> tuple[str | None, str | None]:
    if not path.is_file():
        return None, f"File not found: {path}"

    try:
        return path.read_text(encoding="utf-8"), None
    except Exception as exc:
        return None, f"Could not read {path.name}: {exc}"


# ============================================================
# DATA PREPARATION
# ============================================================

def add_display_labels(
    frame: pd.DataFrame,
    dataset_labels: dict[str, str],
    model_labels: dict[str, str],
) -> pd.DataFrame:

    result = frame.copy()

    if "dataset" in result.columns:
        raw = result["dataset"].astype("string").str.strip()
        result["Dataset"] = raw.map(dataset_labels).fillna(raw)

    if "model" in result.columns:
        raw = result["model"].astype("string").str.strip()
        result["Model"] = raw.map(model_labels).fillna(raw)

    return result


def coerce_numeric(
    frame: pd.DataFrame,
    columns: Iterable[str],
) -> pd.DataFrame:

    result = frame.copy()

    for column in columns:
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

    return result


def apply_display_order(
    frame: pd.DataFrame,
    dataset_order: list[str] = DATASET_ORDER,
    model_order: list[str] | None = None,
) -> pd.DataFrame:

    result = frame.copy()

    if "Dataset" in result.columns:
        extras = sorted(
            str(value)
            for value in result["Dataset"].dropna().unique()
            if str(value) not in dataset_order
        )

        result["Dataset"] = pd.Categorical(
            result["Dataset"],
            categories=dataset_order + extras,
            ordered=True,
        )

    if model_order is not None and "Model" in result.columns:
        extras = sorted(
            str(value)
            for value in result["Model"].dropna().unique()
            if str(value) not in model_order
        )

        result["Model"] = pd.Categorical(
            result["Model"],
            categories=model_order + extras,
            ordered=True,
        )

    return result


def filter_results(
    frame: pd.DataFrame,
    datasets: list[str],
    models: list[str],
) -> pd.DataFrame:
    """
    Filter report rows using the displayed labels selected in Streamlit.

    Convert categorical/string columns and selected values to normalised
    strings before comparison. This avoids mismatches caused by pandas
    Categorical columns or whitespace in CSV labels.
    """
    if frame.empty:
        return frame.copy()

    result = frame.copy()
    mask = pd.Series(True, index=result.index)

    if "Dataset" in result.columns:
        selected_dataset_values = {
            str(value).strip() for value in datasets
        }
        dataset_values = result["Dataset"].astype("string").str.strip()
        mask &= dataset_values.isin(selected_dataset_values)

    if "Model" in result.columns:
        selected_model_values = {
            str(value).strip() for value in models
        }
        model_values = result["Model"].astype("string").str.strip()
        mask &= model_values.isin(selected_model_values)

    return result.loc[mask].copy()


def get_available_options(
    frame: pd.DataFrame,
    column: str,
    preferred_order: list[str],
) -> list[str]:

    if frame.empty or column not in frame.columns:
        return []

    available = {
        str(value)
        for value in frame[column].dropna().unique()
    }

    ordered = [
        value
        for value in preferred_order
        if value in available
    ]

    ordered.extend(sorted(available - set(ordered)))

    return ordered


def concentration_order(
    values: Iterable[object],
) -> list[str]:

    available = [
        str(value)
        for value in values
        if pd.notna(value)
    ]

    known = [
        band
        for band in BAND_ORDER
        if band in available
    ]

    unknown = sorted(set(available) - set(known))

    return known + unknown


# ============================================================
# VALIDATION
# ============================================================

def validate_metric_rows(
    frame: pd.DataFrame,
    key_columns: list[str],
    label: str,
) -> bool:

    if frame.empty:
        return True

    missing = [
        column
        for column in key_columns
        if column not in frame.columns
    ]

    if missing:
        st.error(
            f"{label}: cannot validate duplicate keys. "
            f"Missing columns: {missing}"
        )
        return False

    duplicates = frame.duplicated(
        subset=key_columns,
        keep=False,
    )

    if duplicates.any():
        st.warning(
            f"{label}: {int(duplicates.sum()):,} rows share duplicate "
            f"keys {key_columns}. The records have not been removed "
            "or aggregated. Inspect the source report."
        )

        st.dataframe(
            frame.loc[duplicates].sort_values(key_columns),
            width="stretch",
            hide_index=True,
        )

        return False

    return True


def add_physical_site_id(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    required = [
        "state_key",
        "county_key",
        "site_key",
    ]

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Cannot construct physical-site ID; missing {missing}"
        )

    result = frame.copy()

    for column in required:
        result[column] = (
            result[column]
            .astype("string")
            .str.strip()
        )

    invalid = (
        result[required].isna()
        | result[required].eq("")
    ).any(axis=1)

    result["physical_site_id"] = (
        result["state_key"]
        + "-"
        + result["county_key"]
        + "-"
        + result["site_key"]
    )

    result.loc[invalid, "physical_site_id"] = pd.NA

    return result.dropna(
        subset=["physical_site_id"]
    )


# ============================================================
# FORMATTING
# ============================================================

def format_counts(
    frame: pd.DataFrame,
    column: str,
) -> pd.DataFrame:

    result = frame.copy()

    if column in result.columns:
        result[column] = result[column].map(
            lambda value: (
                f"{int(value):,}"
                if pd.notna(value)
                and float(value).is_integer()
                else "—"
            )
        )

    return result


def format_metrics(
    frame: pd.DataFrame,
    columns: Iterable[str],
    decimals: int = 4,
) -> pd.DataFrame:

    result = frame.copy()

    for column in columns:
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            ).round(decimals)

    return result


def render_metric_table(
    frame: pd.DataFrame,
    count_column: str,
    metrics: list[tuple[str, str]],
    key: str,
) -> None:

    if frame.empty:
        st.info(
            "No rows are available for the selected filters."
        )
        return

    wanted = [
        "Dataset",
        "Model",
    ]

    if count_column in frame.columns:
        wanted.append(count_column)

    wanted.extend(
        source
        for source, _ in metrics
        if source in frame.columns
    )

    table = frame[wanted].copy()

    rename = {}

    if count_column in table.columns:
        rename[count_column] = "Observations"

    rename.update({
        source: label
        for source, label in metrics
    })

    table = table.rename(columns=rename)

    metric_labels = [
        label
        for source, label in metrics
        if source in frame.columns
    ]

    table = format_metrics(
        table,
        metric_labels,
    )

    table = format_counts(
        table,
        "Observations",
    )

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        key=key,
    )


def show_metric_winners(
    frame: pd.DataFrame,
    dataset_column: str = "Dataset",
) -> None:

    if frame.empty:
        st.info(
            "No model results are available for the current selection."
        )
        return

    for dataset in frame[dataset_column].dropna().unique():

        subset = frame.loc[
            frame[dataset_column] == dataset
        ].copy()

        st.markdown(f"**{dataset}**")

        metrics = [
            ("MAE", "min", "Lowest MAE"),
            ("RMSE", "min", "Lowest RMSE"),
            ("R2", "max", "Highest R²"),
        ]

        for metric, direction, description in metrics:

            if metric not in subset.columns:
                continue

            valid = subset.dropna(
                subset=[metric]
            )

            if valid.empty:
                continue

            if direction == "min":
                index = valid[metric].idxmin()
            else:
                index = valid[metric].idxmax()

            winner = valid.loc[index]

            st.write(
                f"- {description}: **{winner['Model']}** "
                f"({winner[metric]:.4f})."
            )


# ============================================================
# CHARTS
# ============================================================

def make_metric_bar(
    frame: pd.DataFrame,
    metric: str,
    title: str,
    y_label: str,
    dataset_facet: bool = False,
):

    if frame.empty or metric not in frame.columns:
        return None

    plot = frame.copy()

    plot[metric] = pd.to_numeric(
        plot[metric],
        errors="coerce",
    )

    plot = plot.dropna(
        subset=[metric]
    )

    if plot.empty:
        return None

    kwargs = {
        "data_frame": plot,
        "x": "Model",
        "y": metric,
        "color": "Dataset",
        "barmode": "group",
        "title": title,
        "labels": {
            metric: y_label,
        },
    }

    if "n" in plot.columns:
        kwargs["hover_data"] = {
            "n": ":,",
        }
    elif "observations" in plot.columns:
        kwargs["hover_data"] = {
            "observations": ":,",
        }

    if dataset_facet:
        kwargs["facet_col"] = "Dataset"
        kwargs["color"] = "Model"

    fig = px.bar(**kwargs)

    fig.update_layout(
        height=430,
        legend_title_text=(
            "Model"
            if dataset_facet
            else "Test population"
        ),
        margin=dict(
            l=25,
            r=20,
            t=65,
            b=35,
        ),
    )

    return fig


def render_download(
    label: str,
    frame: pd.DataFrame,
    filename: str,
    key: str,
) -> None:

    if frame.empty:
        st.caption(
            f"{label}: unavailable."
        )
        return

    st.download_button(
        label=label,
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        width="stretch",
        key=key,
    )


# ============================================================
# PAGE HEADER
# ============================================================

st.markdown(
    """
    <style>
    .model-analysis-title {
        font-size: 1.9rem;
        font-weight: 700;
        color: #17365D;
        margin-bottom: 0.15rem;
    }

    .model-analysis-subtitle {
        color: #64748b;
        font-size: 0.98rem;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="model-analysis-title">PM2.5 Model Analysis</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="model-analysis-subtitle">'
    'Temporal transfer performance, concentration-dependent error, '
    'prediction bias and physical monitoring-site variability.'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Primary results and earlier supplementary results are deliberately "
    "displayed separately because they represent different experimental designs."
)

st.divider()


# ============================================================
# LOAD REPORTS
# ============================================================

STRICT_METRIC_COLUMNS = [
    "n",
    "MAE",
    "RMSE",
    "R2",
    "dataset",
    "model",
]

STRICT_BAND_COLUMNS = [
    "dataset",
    "model",
    "concentration_band",
    "n",
    "MAE",
    "RMSE",
]

strict_metrics, strict_metrics_error = read_optional_csv(
    STRICT_METRICS_FILE
)

strict_bands, strict_bands_error = read_optional_csv(
    STRICT_BANDS_FILE
)

strict_config, strict_config_error = read_optional_json(
    STRICT_CONFIG_FILE
)

strict_summary, strict_summary_error = read_optional_text(
    STRICT_SUMMARY_FILE
)

historical_model, historical_model_error = read_optional_csv(
    HISTORICAL_MODEL_FILE
)

historical_bands, historical_bands_error = read_optional_csv(
    HISTORICAL_BANDS_FILE
)

historical_errors, historical_errors_error = read_optional_csv(
    HISTORICAL_ERRORS_FILE
)

historical_sites, historical_sites_error = read_optional_csv(
    HISTORICAL_SITES_FILE,
    dtype={
        "state_key": "string",
        "county_key": "string",
        "site_key": "string",
    },
)


# ============================================================
# STRICT-UTC SCHEMA VALIDATION
# ============================================================

if not strict_metrics.empty:

    missing = sorted(
        set(STRICT_METRIC_COLUMNS)
        - set(strict_metrics.columns)
    )

    if missing:
        strict_metrics_error = (
            f"Strict-UTC metrics schema is missing: {missing}"
        )
        strict_metrics = pd.DataFrame()


if not strict_bands.empty:

    missing = sorted(
        set(STRICT_BAND_COLUMNS)
        - set(strict_bands.columns)
    )

    if missing:
        strict_bands_error = (
            f"Strict-UTC concentration schema is missing: {missing}"
        )
        strict_bands = pd.DataFrame()


strict_metrics = add_display_labels(
    strict_metrics,
    STRICT_DATASET_LABELS,
    STRICT_MODEL_LABELS,
)

strict_bands = add_display_labels(
    strict_bands,
    STRICT_DATASET_LABELS,
    STRICT_MODEL_LABELS,
)


strict_metrics = coerce_numeric(
    strict_metrics,
    [
        "n",
        "MAE",
        "RMSE",
        "R2",
        "Bias_pred_minus_actual",
        "Underprediction_percent",
    ],
)

strict_bands = coerce_numeric(
    strict_bands,
    [
        "n",
        "MAE",
        "RMSE",
    ],
)


if not strict_metrics.empty:

    validate_metric_rows(
        strict_metrics,
        ["dataset", "model"],
        "Strict-UTC overall metrics",
    )

    strict_metrics = strict_metrics.dropna(
        subset=[
            "Dataset",
            "Model",
            "n",
            "MAE",
            "RMSE",
        ]
    )

    strict_metrics = strict_metrics.loc[
        strict_metrics["n"] > 0
    ].copy()


if not strict_bands.empty:

    validate_metric_rows(
        strict_bands,
        [
            "dataset",
            "model",
            "concentration_band",
        ],
        "Strict-UTC concentration-band metrics",
    )

    strict_bands = strict_bands.dropna(
        subset=[
            "Dataset",
            "Model",
            "concentration_band",
            "n",
            "MAE",
            "RMSE",
        ]
    )

    strict_bands = strict_bands.loc[
        strict_bands["n"] > 0
    ].copy()


strict_metrics = apply_display_order(
    strict_metrics,
    model_order=STRICT_MODEL_ORDER,
)

strict_bands = apply_display_order(
    strict_bands,
    model_order=STRICT_MODEL_ORDER,
)


# ============================================================
# TABS
# ============================================================

primary_tab, historical_tab = st.tabs(
    [
        "Primary Evaluation — Strict UTC 2025",
        "Supplementary Historical Analysis",
    ]
)


# ============================================================
# TAB 1: PRIMARY STRICT-UTC EVALUATION
# ============================================================

with primary_tab:

    primary_view = pd.DataFrame()
    primary_band_view = pd.DataFrame()

    st.subheader(
        "Primary Temporal Transfer Evaluation"
    )

    st.caption(
        "The primary experiment evaluates 2024-trained approaches "
        "on the 2025 strict-UTC shared-site and new-site populations."
    )

    st.info(
        "The 2025 observations were previously explored during this project. "
        "Describe these results as a subsequent-year temporal transfer "
        "evaluation, not as a completely untouched test set."
    )

    if strict_metrics.empty:

        st.error(
            "Primary strict-UTC model metrics are unavailable or invalid. "
            f"{strict_metrics_error or 'Check the report files and their schema.'}"
        )

    else:

        dataset_options = get_available_options(
            strict_metrics,
            "Dataset",
            DATASET_ORDER,
        )

        model_options = get_available_options(
            strict_metrics,
            "Model",
            STRICT_MODEL_ORDER,
        )

        filter_left, filter_right = st.columns(2)

        with filter_left:

            selected_datasets = st.multiselect(
                "Test population",
                options=dataset_options,
                default=dataset_options,
                key="strict_utc_population_filter",
            )

        with filter_right:

            selected_models = st.multiselect(
                "Model",
                options=model_options,
                default=model_options,
                key="strict_utc_model_filter",
            )

        primary_view = filter_results(
            strict_metrics,
            selected_datasets,
            selected_models,
        )

        primary_band_view = filter_results(
            strict_bands,
            selected_datasets,
            selected_models,
        )

        with st.expander("Filter verification", expanded=False):
            st.write(
                {
                    "Selected populations": selected_datasets,
                    "Selected models": selected_models,
                    "Available metric rows": len(strict_metrics),
                    "Filtered metric rows": len(primary_view),
                    "Available concentration-band rows": len(strict_bands),
                    "Filtered concentration-band rows": len(primary_band_view),
                    "Models remaining": (
                        sorted(primary_view["Model"].dropna().astype(str).unique().tolist())
                        if "Model" in primary_view.columns
                        else []
                    ),
                }
            )

        # ----------------------------------------------------
        # OVERALL PERFORMANCE
        # ----------------------------------------------------

        if primary_view.empty:

            st.warning(
                "No primary results match the selected filters."
            )

        else:

            st.subheader(
                "1. Overall Performance"
            )

            metric_left, metric_right = st.columns(2)

            with metric_left:

                fig = make_metric_bar(
                    primary_view,
                    "MAE",
                    "Mean Absolute Error",
                    "MAE (µg/m³)",
                )

                if fig is not None:
                    st.plotly_chart(
                        fig,
                        width="stretch",
                        key="strict_utc_mae_chart",
                    )

            with metric_right:

                fig = make_metric_bar(
                    primary_view,
                    "RMSE",
                    "Root Mean Squared Error",
                    "RMSE (µg/m³)",
                )

                if fig is not None:
                    st.plotly_chart(
                        fig,
                        width="stretch",
                        key="strict_utc_rmse_chart",
                    )

            fig = make_metric_bar(
                primary_view,
                "R2",
                "Coefficient of Determination",
                "R²",
            )

            if fig is not None:

                fig.add_hline(
                    y=0,
                    line_dash="dash",
                    line_color="grey",
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                    key="strict_utc_r2_chart",
                )

            st.markdown(
                "**Metric-specific results**"
            )

            render_metric_table(
                primary_view,
                count_column="n",
                metrics=[
                    ("MAE", "MAE (µg/m³)"),
                    ("RMSE", "RMSE (µg/m³)"),
                    ("R2", "R²"),
                    ("Bias_pred_minus_actual", "Mean bias (µg/m³)"),
                    ("Underprediction_percent", "Underprediction (%)"),
                ],
                key="strict_utc_metric_table",
            )

            st.subheader(
                "Which model performs best?"
            )

            st.caption(
                "The best model can differ by metric. Lower MAE and RMSE "
                "are better; higher R² is better."
            )

            show_metric_winners(
                primary_view
            )

            # ------------------------------------------------
            # PREDICTION BIAS
            # ------------------------------------------------

            if "Bias_pred_minus_actual" in primary_view.columns:

                st.subheader(
                    "Prediction Bias"
                )

                st.caption(
                    "Bias is defined as predicted minus actual. Negative "
                    "values indicate average underprediction; positive "
                    "values indicate average overprediction."
                )

                bias_view = primary_view.dropna(
                    subset=["Bias_pred_minus_actual"]
                )

                if not bias_view.empty:

                    fig = make_metric_bar(
                        bias_view,
                        "Bias_pred_minus_actual",
                        "Mean Prediction Bias",
                        "Mean bias (µg/m³)",
                    )

                    if fig is not None:

                        fig.add_hline(
                            y=0,
                            line_dash="dash",
                            line_color="grey",
                        )

                        st.plotly_chart(
                            fig,
                            width="stretch",
                            key="strict_utc_bias_chart",
                        )

        # ----------------------------------------------------
        # CONCENTRATION-BAND ANALYSIS
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "2. Concentration-Band Error Analysis"
        )

        if primary_band_view.empty:

            st.info(
                "No concentration-band report rows are available "
                "for the selected populations and models."
            )

            if strict_bands_error:
                st.caption(strict_bands_error)

        else:

            band_values = concentration_order(
                primary_band_view[
                    "concentration_band"
                ].dropna().unique()
            )

            primary_band_view["concentration_band"] = pd.Categorical(
                primary_band_view["concentration_band"].astype(str),
                categories=band_values,
                ordered=True,
            )

            band_left, band_right = st.columns(2)

            with band_left:

                fig = px.bar(
                    primary_band_view,
                    x="concentration_band",
                    y="MAE",
                    color="Model",
                    barmode="group",
                    facet_col="Dataset",
                    category_orders={
                        "concentration_band": band_values,
                        "Model": STRICT_MODEL_ORDER,
                        "Dataset": DATASET_ORDER,
                    },
                    hover_data={"n": ":,"},
                    title="MAE by Observed PM2.5 Concentration",
                    labels={
                        "concentration_band": "Observed PM2.5 band",
                        "MAE": "MAE (µg/m³)",
                    },
                )

                fig.update_yaxes(matches=None)
                fig.update_layout(height=470)

                st.plotly_chart(
                    fig,
                    width="stretch",
                    key="strict_utc_band_mae",
                )

            with band_right:

                fig = px.bar(
                    primary_band_view,
                    x="concentration_band",
                    y="RMSE",
                    color="Model",
                    barmode="group",
                    facet_col="Dataset",
                    category_orders={
                        "concentration_band": band_values,
                        "Model": STRICT_MODEL_ORDER,
                        "Dataset": DATASET_ORDER,
                    },
                    hover_data={"n": ":,"},
                    title="RMSE by Observed PM2.5 Concentration",
                    labels={
                        "concentration_band": "Observed PM2.5 band",
                        "RMSE": "RMSE (µg/m³)",
                    },
                )

                fig.update_yaxes(matches=None)
                fig.update_layout(height=470)

                st.plotly_chart(
                    fig,
                    width="stretch",
                    key="strict_utc_band_rmse",
                )

            band_table = primary_band_view[
                [
                    "Dataset",
                    "Model",
                    "concentration_band",
                    "n",
                    "MAE",
                    "RMSE",
                ]
            ].copy()

            band_table = band_table.rename(
                columns={
                    "concentration_band": "Observed PM2.5 band",
                    "n": "Observations",
                    "MAE": "MAE (µg/m³)",
                    "RMSE": "RMSE (µg/m³)",
                }
            )

            band_table = format_metrics(
                band_table,
                [
                    "MAE (µg/m³)",
                    "RMSE (µg/m³)",
                ],
            )

            band_table = format_counts(
                band_table,
                "Observations",
            )

            st.dataframe(
                band_table,
                width="stretch",
                hide_index=True,
                key="strict_utc_band_table",
            )

            st.caption(
                "Concentration-band metrics are conditional on the observed "
                "concentration range. Interpret high-concentration estimates "
                "alongside their observation counts; sparse bands provide "
                "less stable evidence than densely populated bands."
            )

        # ----------------------------------------------------
        # RESEARCH INTERPRETATION
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "3. Research Interpretation"
        )

        if not primary_view.empty:

            for dataset in primary_view["Dataset"].dropna().unique():

                subset = primary_view.loc[
                    primary_view["Dataset"] == dataset
                ]

                st.markdown(
                    f"**{dataset}**"
                )

                for metric, direction, label in [
                    ("MAE", "min", "MAE"),
                    ("RMSE", "min", "RMSE"),
                    ("R2", "max", "R²"),
                ]:

                    if metric not in subset.columns:
                        continue

                    valid = subset.dropna(
                        subset=[metric]
                    )

                    if valid.empty:
                        continue

                    if direction == "min":
                        index = valid[metric].idxmin()
                    else:
                        index = valid[metric].idxmax()

                    row = valid.loc[index]

                    st.write(
                        f"- {label}: {row['Model']} has the strongest "
                        f"result ({row[metric]:.4f})."
                    )

        st.warning(
            "This is a retrospective temporal-transfer evaluation. "
            "It should not be described as operational next-hour forecasting "
            "unless the deployed prediction workflow and information-availability "
            "assumptions have been independently demonstrated."
        )

    # --------------------------------------------------------
    # CONFIGURATION AND PROVENANCE
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "4. Experiment Configuration and Provenance"
    )

    if strict_config is not None:

        with st.expander(
            "View strict-UTC configuration"
        ):
            st.json(strict_config)

    else:

        st.caption(
            strict_config_error
            or "Strict-UTC configuration is unavailable."
        )

    if strict_summary:

        with st.expander(
            "View strict-UTC execution summary"
        ):
            st.text(strict_summary)

    else:

        st.caption(
            strict_summary_error
            or "Strict-UTC summary is unavailable."
        )

    # --------------------------------------------------------
    # DOWNLOAD PRIMARY REPORTS
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "5. Download Primary Reports"
    )

    st.caption(
        "The first two downloads contain the complete saved experiment. "
        "The filtered downloads contain only the currently selected populations "
        "and models."
    )

    download_left, download_right = st.columns(2)

    with download_left:
        render_download(
            "Download complete strict-UTC metrics",
            strict_metrics,
            "temporal_transfer_2025_utc_strict_metrics.csv",
            "download_primary_metrics",
        )

    with download_right:
        render_download(
            "Download complete concentration-band metrics",
            strict_bands,
            "temporal_transfer_2025_utc_strict_concentration_bands.csv",
            "download_primary_bands",
        )

    filtered_download_left, filtered_download_right = st.columns(2)

    with filtered_download_left:
        render_download(
            "Download FILTERED strict-UTC metrics",
            primary_view,
            "temporal_transfer_2025_utc_strict_metrics_filtered.csv",
            "download_primary_metrics_filtered",
        )

    with filtered_download_right:
        render_download(
            "Download FILTERED concentration bands",
            primary_band_view,
            "temporal_transfer_2025_utc_strict_concentration_bands_filtered.csv",
            "download_primary_bands_filtered",
        )

    config_left, config_right = st.columns(2)

    with config_left:

        if STRICT_CONFIG_FILE.is_file():

            st.download_button(
                "Download experiment configuration",
                data=STRICT_CONFIG_FILE.read_bytes(),
                file_name=STRICT_CONFIG_FILE.name,
                mime="application/json",
                key="download_primary_config",
            )

    with config_right:

        if STRICT_SUMMARY_FILE.is_file():

            st.download_button(
                "Download execution summary",
                data=STRICT_SUMMARY_FILE.read_bytes(),
                file_name=STRICT_SUMMARY_FILE.name,
                mime="text/plain",
                key="download_primary_summary",
            )


# ============================================================
# TAB 2: HISTORICAL SUPPLEMENTARY ANALYSIS
# ============================================================

with historical_tab:

    # These are populated only after the relevant historical filters run.
    # Initialising them here keeps filtered downloads safe when a report
    # is unavailable or a schema check fails.
    historical_view = pd.DataFrame()
    hist_band_view = pd.DataFrame()
    hist_error_view = pd.DataFrame()
    selected_site_view = pd.DataFrame()

    st.subheader(
        "Supplementary Historical Temporal Analysis"
    )

    st.warning(
        "These reports belong to an earlier experiment. The historical "
        "Training-Mean Baseline is not the same as the Persistence baseline "
        "used in the strict-UTC experiment. Do not combine their metrics."
    )

    if historical_model.empty:

        st.info(
            "Historical model metrics are unavailable. "
            f"{historical_model_error or ''}"
        )

    else:

        required_historical = [
            "observations",
            "MAE",
            "RMSE",
            "R2",
            "dataset",
            "model",
        ]

        missing = sorted(
            set(required_historical)
            - set(historical_model.columns)
        )

        if missing:

            st.error(
                "Historical model metrics have an unexpected schema. "
                f"Missing columns: {missing}"
            )

        else:

            historical_model = add_display_labels(
                historical_model,
                HISTORICAL_DATASET_LABELS,
                HISTORICAL_MODEL_LABELS,
            )

            historical_model = coerce_numeric(
                historical_model,
                [
                    "observations",
                    "MAE",
                    "RMSE",
                    "R2",
                ],
            )

            validate_metric_rows(
                historical_model,
                ["dataset", "model"],
                "Historical overall metrics",
            )

            historical_model = historical_model.dropna(
                subset=[
                    "Dataset",
                    "Model",
                    "observations",
                    "MAE",
                    "RMSE",
                ]
            )

            historical_model = historical_model.loc[
                historical_model["observations"] > 0
            ].copy()

            historical_model = apply_display_order(
                historical_model,
                model_order=HISTORICAL_MODEL_ORDER,
            )

            historical_datasets_available = get_available_options(
                historical_model,
                "Dataset",
                DATASET_ORDER,
            )

            historical_models_available = get_available_options(
                historical_model,
                "Model",
                HISTORICAL_MODEL_ORDER,
            )

            hist_filter_left, hist_filter_right = st.columns(2)

            with hist_filter_left:

                selected_hist_datasets = st.multiselect(
                    "Historical test population",
                    historical_datasets_available,
                    default=historical_datasets_available,
                    key="historical_population_filter",
                )

            with hist_filter_right:

                selected_hist_models = st.multiselect(
                    "Historical model",
                    historical_models_available,
                    default=historical_models_available,
                    key="historical_model_filter",
                )

            historical_view = filter_results(
                historical_model,
                selected_hist_datasets,
                selected_hist_models,
            )

            # ------------------------------------------------
            # HISTORICAL OVERALL PERFORMANCE
            # ------------------------------------------------

            st.subheader(
                "1. Historical Overall Performance"
            )

            if historical_view.empty:

                st.info(
                    "No historical metrics match the selected filters."
                )

            else:

                hist_left, hist_right = st.columns(2)

                with hist_left:

                    fig = make_metric_bar(
                        historical_view,
                        "MAE",
                        "Historical Mean Absolute Error",
                        "MAE (µg/m³)",
                    )

                    if fig is not None:

                        st.plotly_chart(
                            fig,
                            width="stretch",
                            key="historical_mae_chart",
                        )

                with hist_right:

                    fig = make_metric_bar(
                        historical_view,
                        "RMSE",
                        "Historical Root Mean Squared Error",
                        "RMSE (µg/m³)",
                    )

                    if fig is not None:

                        st.plotly_chart(
                            fig,
                            width="stretch",
                            key="historical_rmse_chart",
                        )

                fig = make_metric_bar(
                    historical_view,
                    "R2",
                    "Historical Coefficient of Determination",
                    "R²",
                )

                if fig is not None:

                    fig.add_hline(
                        y=0,
                        line_dash="dash",
                        line_color="grey",
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch",
                        key="historical_r2_chart",
                    )

                render_metric_table(
                    historical_view,
                    count_column="observations",
                    metrics=[
                        ("MAE", "MAE (µg/m³)"),
                        ("RMSE", "RMSE (µg/m³)"),
                        ("R2", "R²"),
                    ],
                    key="historical_overall_table",
                )

                st.subheader(
                    "Metric-specific historical leaders"
                )

                show_metric_winners(
                    historical_view
                )

            # ------------------------------------------------
            # HISTORICAL CONCENTRATION BANDS
            # ------------------------------------------------

            st.divider()

            st.subheader(
                "2. Historical Concentration-Band Analysis"
            )

            if historical_bands.empty:

                st.info(
                    "Historical concentration-band results are unavailable. "
                    f"{historical_bands_error or ''}"
                )

            else:

                required = [
                    "observations",
                    "MAE",
                    "RMSE",
                    "dataset",
                    "model",
                    "concentration_band",
                ]

                missing = sorted(
                    set(required)
                    - set(historical_bands.columns)
                )

                if missing:

                    st.error(
                        "Historical concentration report is missing columns: "
                        f"{missing}"
                    )

                else:

                    historical_bands = add_display_labels(
                        historical_bands,
                        HISTORICAL_DATASET_LABELS,
                        HISTORICAL_MODEL_LABELS,
                    )

                    historical_bands = coerce_numeric(
                        historical_bands,
                        [
                            "observations",
                            "MAE",
                            "RMSE",
                        ],
                    )

                    validate_metric_rows(
                        historical_bands,
                        [
                            "dataset",
                            "model",
                            "concentration_band",
                        ],
                        "Historical concentration-band metrics",
                    )

                    historical_bands = historical_bands.dropna(
                        subset=[
                            "Dataset",
                            "Model",
                            "concentration_band",
                            "observations",
                            "MAE",
                            "RMSE",
                        ]
                    )

                    historical_bands = historical_bands.loc[
                        historical_bands["observations"] > 0
                    ].copy()

                    historical_bands = apply_display_order(
                        historical_bands,
                        model_order=HISTORICAL_MODEL_ORDER,
                    )

                    hist_band_view = filter_results(
                        historical_bands,
                        selected_hist_datasets,
                        selected_hist_models,
                    )

                    if hist_band_view.empty:

                        st.info(
                            "No historical concentration-band rows match "
                            "the selected filters."
                        )

                    else:

                        bands = concentration_order(
                            hist_band_view[
                                "concentration_band"
                            ].unique()
                        )

                        hist_band_view["concentration_band"] = pd.Categorical(
                            hist_band_view["concentration_band"].astype(str),
                            categories=bands,
                            ordered=True,
                        )

                        left, right = st.columns(2)

                        with left:

                            fig = px.bar(
                                hist_band_view,
                                x="concentration_band",
                                y="MAE",
                                color="Model",
                                barmode="group",
                                facet_col="Dataset",
                                category_orders={
                                    "concentration_band": bands,
                                    "Model": HISTORICAL_MODEL_ORDER,
                                    "Dataset": DATASET_ORDER,
                                },
                                hover_data={
                                    "observations": ":,"
                                },
                                title="Historical MAE by Concentration Band",
                                labels={
                                    "concentration_band": "Observed PM2.5 band",
                                    "MAE": "MAE (µg/m³)",
                                },
                            )

                            fig.update_yaxes(matches=None)
                            fig.update_layout(height=460)

                            st.plotly_chart(
                                fig,
                                width="stretch",
                                key="historical_band_mae",
                            )

                        with right:

                            fig = px.bar(
                                hist_band_view,
                                x="concentration_band",
                                y="RMSE",
                                color="Model",
                                barmode="group",
                                facet_col="Dataset",
                                category_orders={
                                    "concentration_band": bands,
                                    "Model": HISTORICAL_MODEL_ORDER,
                                    "Dataset": DATASET_ORDER,
                                },
                                hover_data={
                                    "observations": ":,"
                                },
                                title="Historical RMSE by Concentration Band",
                                labels={
                                    "concentration_band": "Observed PM2.5 band",
                                    "RMSE": "RMSE (µg/m³)",
                                },
                            )

                            fig.update_yaxes(matches=None)
                            fig.update_layout(height=460)

                            st.plotly_chart(
                                fig,
                                width="stretch",
                                key="historical_band_rmse",
                            )

                        band_table = hist_band_view[
                            [
                                "Dataset",
                                "Model",
                                "concentration_band",
                                "observations",
                                "MAE",
                                "RMSE",
                            ]
                        ].rename(
                            columns={
                                "concentration_band": "Observed PM2.5 band",
                                "observations": "Observations",
                                "MAE": "MAE (µg/m³)",
                                "RMSE": "RMSE (µg/m³)",
                            }
                        )

                        band_table = format_metrics(
                            band_table,
                            [
                                "MAE (µg/m³)",
                                "RMSE (µg/m³)",
                            ],
                        )

                        band_table = format_counts(
                            band_table,
                            "Observations",
                        )

                        st.dataframe(
                            band_table,
                            width="stretch",
                            hide_index=True,
                            key="historical_band_table",
                        )

            # ------------------------------------------------
            # HISTORICAL PREDICTION ERROR AND BIAS
            # ------------------------------------------------

            st.divider()

            st.subheader(
                "3. Historical Prediction Error and Bias"
            )

            if historical_errors.empty:

                st.info(
                    "Historical prediction-error report is unavailable. "
                    f"{historical_errors_error or ''}"
                )

            else:

                required = [
                    "dataset",
                    "model",
                ]

                missing = sorted(
                    set(required)
                    - set(historical_errors.columns)
                )

                if missing:

                    st.error(
                        "Historical prediction-error report is missing "
                        f"columns: {missing}"
                    )

                else:

                    historical_errors = add_display_labels(
                        historical_errors,
                        HISTORICAL_DATASET_LABELS,
                        HISTORICAL_MODEL_LABELS,
                    )

                    numeric_error_columns = [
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
                    ]

                    historical_errors = coerce_numeric(
                        historical_errors,
                        numeric_error_columns,
                    )

                    hist_error_view = filter_results(
                        historical_errors,
                        selected_hist_datasets,
                        selected_hist_models,
                    )

                    if hist_error_view.empty:

                        st.info(
                            "No prediction-error rows match the selected filters."
                        )

                    else:

                        if (
                            "concentration_band" in hist_error_view.columns
                            and "underprediction_rate_pct" in hist_error_view.columns
                        ):

                            hist_error_bands = hist_error_view.dropna(
                                subset=[
                                    "concentration_band",
                                    "underprediction_rate_pct",
                                ]
                            ).copy()

                            if not hist_error_bands.empty:

                                bands = concentration_order(
                                    hist_error_bands[
                                        "concentration_band"
                                    ].unique()
                                )

                                hist_error_bands["concentration_band"] = pd.Categorical(
                                    hist_error_bands[
                                        "concentration_band"
                                    ].astype(str),
                                    categories=bands,
                                    ordered=True,
                                )

                                hover_data = None

                                if "observations" in hist_error_bands.columns:
                                    hover_data = {
                                        "observations": ":,"
                                    }

                                fig = px.bar(
                                    hist_error_bands,
                                    x="concentration_band",
                                    y="underprediction_rate_pct",
                                    color="Model",
                                    barmode="group",
                                    facet_col="Dataset",
                                    category_orders={
                                        "concentration_band": bands,
                                        "Model": HISTORICAL_MODEL_ORDER,
                                        "Dataset": DATASET_ORDER,
                                    },
                                    hover_data=hover_data,
                                    title="Underprediction Rate by Concentration Band",
                                    labels={
                                        "concentration_band": "Observed PM2.5 band",
                                        "underprediction_rate_pct": "Underprediction (%)",
                                    },
                                )

                                fig.update_yaxes(
                                    range=[0, 100],
                                    matches=None,
                                )

                                fig.update_layout(height=460)

                                st.plotly_chart(
                                    fig,
                                    width="stretch",
                                    key="historical_underprediction_rate",
                                )

                        if "mean_bias" in hist_error_view.columns:

                            bias_rows = hist_error_view.dropna(
                                subset=["mean_bias"]
                            ).copy()

                            if not bias_rows.empty:

                                st.caption(
                                    "Mean bias is predicted minus actual: negative "
                                    "values indicate underprediction; positive values "
                                    "indicate overprediction."
                                )

                                if (
                                    "concentration_band" in bias_rows.columns
                                    and bias_rows["concentration_band"].notna().any()
                                ):

                                    bias_rows = bias_rows.dropna(
                                        subset=["concentration_band"]
                                    )

                                    bands = concentration_order(
                                        bias_rows[
                                            "concentration_band"
                                        ].unique()
                                    )

                                    bias_rows["concentration_band"] = pd.Categorical(
                                        bias_rows[
                                            "concentration_band"
                                        ].astype(str),
                                        categories=bands,
                                        ordered=True,
                                    )

                                    fig = px.bar(
                                        bias_rows,
                                        x="concentration_band",
                                        y="mean_bias",
                                        color="Model",
                                        barmode="group",
                                        facet_col="Dataset",
                                        category_orders={
                                            "concentration_band": bands,
                                            "Model": HISTORICAL_MODEL_ORDER,
                                            "Dataset": DATASET_ORDER,
                                        },
                                        title="Historical Mean Bias by Concentration Band",
                                        labels={
                                            "concentration_band": "Observed PM2.5 band",
                                            "mean_bias": "Mean bias (µg/m³)",
                                        },
                                    )

                                    fig.update_yaxes(matches=None)
                                    fig.update_layout(height=460)

                                else:

                                    fig = make_metric_bar(
                                        bias_rows,
                                        "mean_bias",
                                        "Historical Mean Prediction Bias",
                                        "Mean bias (µg/m³)",
                                    )

                                if fig is not None:

                                    fig.add_hline(
                                        y=0,
                                        line_dash="dash",
                                        line_color="grey",
                                    )

                                    st.plotly_chart(
                                        fig,
                                        width="stretch",
                                        key="historical_mean_bias_chart",
                                    )

                        error_display = hist_error_view.copy()

                        error_display = format_metrics(
                            error_display,
                            [
                                "MAE",
                                "RMSE",
                                "R2",
                                "mean_bias",
                                "underprediction_rate_pct",
                                "overprediction_rate_pct",
                                "mean_actual",
                                "mean_predicted",
                            ],
                        )

                        error_display = format_counts(
                            error_display,
                            "observations",
                        )

                        st.dataframe(
                            error_display,
                            width="stretch",
                            hide_index=True,
                            key="historical_error_table",
                        )

            # ------------------------------------------------
            # HISTORICAL PHYSICAL SITE ANALYSIS
            # ------------------------------------------------

            st.divider()

            st.subheader(
                "4. Historical Physical Monitoring-Site Analysis"
            )

            if historical_sites.empty:

                st.info(
                    "Historical site-level report is unavailable. "
                    f"{historical_sites_error or ''}"
                )

            else:

                required_site_columns = [
                    "dataset",
                    "model",
                    "state_key",
                    "county_key",
                    "site_key",
                    "observations",
                    "MAE",
                    "RMSE",
                    "R2",
                ]

                missing = sorted(
                    set(required_site_columns)
                    - set(historical_sites.columns)
                )

                if missing:

                    st.error(
                        "Historical site-level report is missing columns: "
                        f"{missing}"
                    )

                else:

                    site_data = add_display_labels(
                        historical_sites,
                        HISTORICAL_DATASET_LABELS,
                        HISTORICAL_MODEL_LABELS,
                    )

                    site_data = coerce_numeric(
                        site_data,
                        [
                            "observations",
                            "MAE",
                            "RMSE",
                            "R2",
                        ],
                    )

                    site_data = site_data.dropna(
                        subset=[
                            "Dataset",
                            "Model",
                            "observations",
                            "MAE",
                            "RMSE",
                        ]
                    )

                    site_data = site_data.loc[
                        site_data["observations"] > 0
                    ].copy()

                    try:

                        site_data = add_physical_site_id(
                            site_data
                        )

                    except ValueError as exc:

                        st.error(str(exc))
                        site_data = pd.DataFrame()

                    if site_data.empty:

                        st.info(
                            "No valid physical-site metric rows are available."
                        )

                    else:

                        site_data = apply_display_order(
                            site_data,
                            model_order=HISTORICAL_MODEL_ORDER,
                        )

                        site_view = filter_results(
                            site_data,
                            selected_hist_datasets,
                            selected_hist_models,
                        )

                        if site_view.empty:

                            st.info(
                                "No site-level results match the selected filters."
                            )

                        else:

                            site_key_columns = [
                                "Dataset",
                                "Model",
                                "physical_site_id",
                            ]

                            unique_site_rows = validate_metric_rows(
                                site_view,
                                site_key_columns,
                                "Site-level report",
                            )

                            if unique_site_rows:

                                available_site_models = get_available_options(
                                    site_view,
                                    "Model",
                                    HISTORICAL_MODEL_ORDER,
                                )

                                if not available_site_models:

                                    st.info(
                                        "No site-level models are available."
                                    )

                                else:

                                    if (
                                        "HistGradientBoosting"
                                        in available_site_models
                                    ):
                                        default_site_model = (
                                            "HistGradientBoosting"
                                        )
                                    else:
                                        default_site_model = (
                                            available_site_models[0]
                                        )

                                    selected_site_model = st.selectbox(
                                        "Model for site-level analysis",
                                        options=available_site_models,
                                        index=available_site_models.index(
                                            default_site_model
                                        ),
                                        key="historical_site_model_selector",
                                    )

                                    selected_site_view = site_view.loc[
                                        site_view["Model"]
                                        == selected_site_model
                                    ].copy()

                                    st.caption(
                                        f"All site-level charts and tables below "
                                        f"use {selected_site_model}. Each physical "
                                        "site contributes one site-level record; "
                                        "the distribution is not observation-weighted."
                                    )

                                    left, right = st.columns(2)

                                    with left:

                                        fig = px.box(
                                            selected_site_view,
                                            x="Dataset",
                                            y="MAE",
                                            color="Dataset",
                                            category_orders={
                                                "Dataset": DATASET_ORDER
                                            },
                                            points="outliers",
                                            title="Distribution of Site-Level MAE",
                                            labels={
                                                "MAE": "Site MAE (µg/m³)"
                                            },
                                        )

                                        fig.update_layout(
                                            showlegend=False,
                                            height=430,
                                        )

                                        st.plotly_chart(
                                            fig,
                                            width="stretch",
                                            key="historical_site_mae_box",
                                        )

                                    with right:

                                        fig = px.box(
                                            selected_site_view,
                                            x="Dataset",
                                            y="RMSE",
                                            color="Dataset",
                                            category_orders={
                                                "Dataset": DATASET_ORDER
                                            },
                                            points="outliers",
                                            title="Distribution of Site-Level RMSE",
                                            labels={
                                                "RMSE": "Site RMSE (µg/m³)"
                                            },
                                        )

                                        fig.update_layout(
                                            showlegend=False,
                                            height=430,
                                        )

                                        st.plotly_chart(
                                            fig,
                                            width="stretch",
                                            key="historical_site_rmse_box",
                                        )

                                    site_summary = (
                                        selected_site_view
                                        .groupby(
                                            "Dataset",
                                            observed=True,
                                        )
                                        .agg(
                                            Physical_Sites=(
                                                "physical_site_id",
                                                "nunique",
                                            ),
                                            Total_Observations=(
                                                "observations",
                                                "sum",
                                            ),
                                            Median_Site_MAE=(
                                                "MAE",
                                                "median",
                                            ),
                                            Mean_Site_MAE=(
                                                "MAE",
                                                "mean",
                                            ),
                                            Median_Site_RMSE=(
                                                "RMSE",
                                                "median",
                                            ),
                                            Mean_Site_RMSE=(
                                                "RMSE",
                                                "mean",
                                            ),
                                        )
                                        .reset_index()
                                    )

                                    site_summary = site_summary.rename(
                                        columns={
                                            "Physical_Sites": "Physical sites",
                                            "Total_Observations": "Site observations summed",
                                            "Median_Site_MAE": "Median site MAE (µg/m³)",
                                            "Mean_Site_MAE": "Mean site MAE (µg/m³)",
                                            "Median_Site_RMSE": "Median site RMSE (µg/m³)",
                                            "Mean_Site_RMSE": "Mean site RMSE (µg/m³)",
                                        }
                                    )

                                    site_summary = format_metrics(
                                        site_summary,
                                        [
                                            "Median site MAE (µg/m³)",
                                            "Mean site MAE (µg/m³)",
                                            "Median site RMSE (µg/m³)",
                                            "Mean site RMSE (µg/m³)",
                                        ],
                                    )

                                    site_summary = format_counts(
                                        site_summary,
                                        "Physical sites",
                                    )

                                    site_summary = format_counts(
                                        site_summary,
                                        "Site observations summed",
                                    )

                                    st.subheader(
                                        "Site-Level Summary"
                                    )

                                    st.dataframe(
                                        site_summary,
                                        width="stretch",
                                        hide_index=True,
                                        key="historical_site_summary",
                                    )

                                    st.subheader(
                                        "Highest Site-Level MAE"
                                    )

                                    worst_sites = (
                                        selected_site_view
                                        .sort_values(
                                            ["MAE", "observations"],
                                            ascending=[False, False],
                                        )
                                        .head(10)
                                        .copy()
                                    )

                                    worst_sites["Physical site"] = (
                                        worst_sites["physical_site_id"]
                                    )

                                    worst_sites = worst_sites[
                                        [
                                            "Dataset",
                                            "Model",
                                            "Physical site",
                                            "observations",
                                            "MAE",
                                            "RMSE",
                                            "R2",
                                        ]
                                    ].rename(
                                        columns={
                                            "observations": "Observations",
                                            "MAE": "MAE (µg/m³)",
                                            "RMSE": "RMSE (µg/m³)",
                                            "R2": "R²",
                                        }
                                    )

                                    worst_sites = format_metrics(
                                        worst_sites,
                                        [
                                            "MAE (µg/m³)",
                                            "RMSE (µg/m³)",
                                            "R²",
                                        ],
                                    )

                                    worst_sites = format_counts(
                                        worst_sites,
                                        "Observations",
                                    )

                                    st.dataframe(
                                        worst_sites,
                                        width="stretch",
                                        hide_index=True,
                                        key="historical_worst_sites",
                                    )

                            else:

                                st.error(
                                    "Site-level rows are not unique by dataset, "
                                    "model and physical site. The page will not "
                                    "silently discard duplicates because doing so "
                                    "could distort site distributions and summaries."
                                )

            # ------------------------------------------------
            # DOWNLOAD HISTORICAL REPORTS
            # ------------------------------------------------

            st.divider()

            st.subheader(
                "5. Download Historical Reports"
            )

            download_columns = st.columns(4)

            download_specs = [
                (
                    "Model metrics",
                    historical_model,
                    "historical_temporal_model_metrics.csv",
                    "download_historical_model",
                ),
                (
                    "Concentration bands",
                    historical_bands,
                    "historical_concentration_band_metrics.csv",
                    "download_historical_bands",
                ),
                (
                    "Prediction errors",
                    historical_errors,
                    "historical_prediction_error_metrics.csv",
                    "download_historical_errors",
                ),
                (
                    "Site metrics",
                    historical_sites,
                    "historical_per_site_metrics.csv",
                    "download_historical_sites",
                ),
            ]

            for column, spec in zip(
                download_columns,
                download_specs,
            ):

                label, frame, filename, widget_key = spec

                with column:

                    render_download(
                        f"Download complete {label}",
                        frame,
                        filename,
                        widget_key,
                    )

            st.markdown("**Filtered downloads (follow the selections above)**")

            filtered_download_columns = st.columns(4)
            filtered_download_specs = [
                (
                    "Filtered model metrics",
                    historical_view,
                    "historical_temporal_model_metrics_filtered.csv",
                    "download_historical_model_filtered",
                ),
                (
                    "Filtered concentration bands",
                    hist_band_view,
                    "historical_concentration_band_metrics_filtered.csv",
                    "download_historical_bands_filtered",
                ),
                (
                    "Filtered prediction errors",
                    hist_error_view,
                    "historical_prediction_error_metrics_filtered.csv",
                    "download_historical_errors_filtered",
                ),
                (
                    "Filtered site metrics",
                    selected_site_view,
                    "historical_per_site_metrics_filtered.csv",
                    "download_historical_sites_filtered",
                ),
            ]

            for column, spec in zip(
                filtered_download_columns,
                filtered_download_specs,
            ):
                label, frame, filename, widget_key = spec
                with column:
                    render_download(
                        label,
                        frame,
                        filename,
                        widget_key,
                    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "EPA PM2.5 Research and Prediction System | "
    "U.S. EPA parameter 88101 | "
    "Report values are displayed from the saved experiment outputs."
)