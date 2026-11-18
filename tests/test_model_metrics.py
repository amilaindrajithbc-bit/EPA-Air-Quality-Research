
from pathlib import Path
import pandas as pd
import pytest

# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_FILE = (
    PROJECT_ROOT
    / "reports"
    / "temporal_analysis"
    / "temporal_model_metrics.csv"
)


# --------------------------------------------------
# Fixture: Load metrics
# --------------------------------------------------

@pytest.fixture(scope="module")
def metrics_df():

    assert METRICS_FILE.exists(), (
        f"Metrics file not found: {METRICS_FILE}"
    )

    df = pd.read_csv(METRICS_FILE)

    required_columns = [
        "observations",
        "MAE",
        "RMSE",
        "R2",
        "dataset",
        "model",
        "processing_seconds",
    ]

    for column in required_columns:
        assert column in df.columns, (
            f"Missing column: {column}"
        )

    return df


# --------------------------------------------------
# Test 1: Metrics file exists
# --------------------------------------------------

def test_model_metrics_file_exists():

    assert METRICS_FILE.exists()


# --------------------------------------------------
# Test 2: Required columns exist
# --------------------------------------------------

def test_model_metrics_columns(metrics_df):

    required_columns = [
        "observations",
        "MAE",
        "RMSE",
        "R2",
        "dataset",
        "model",
        "processing_seconds",
    ]

    assert all(
        column in metrics_df.columns
        for column in required_columns
    )


# --------------------------------------------------
# Test 3: Dataset and model labels
# --------------------------------------------------

def test_model_labels(metrics_df):

    expected_datasets = {
        "2025_shared_sites",
        "2025_new_sites",
    }

    expected_models = {
        "TrainingMeanBaseline",
        "Ridge",
        "HistGradientBoosting",
    }

    assert set(metrics_df["dataset"]) == expected_datasets

    assert set(metrics_df["model"]) == expected_models


# --------------------------------------------------
# Test 4: No missing metric values
# --------------------------------------------------

def test_metrics_have_no_missing_values(metrics_df):

    columns = [
        "observations",
        "MAE",
        "RMSE",
        "R2",
        "processing_seconds",
    ]

    assert not metrics_df[columns].isnull().any().any()


# --------------------------------------------------
# Test 5: Metric values are valid
# --------------------------------------------------

def test_metrics_values_are_valid(metrics_df):

    assert (metrics_df["observations"] > 0).all()

    assert (metrics_df["MAE"] >= 0).all()

    assert (metrics_df["RMSE"] >= 0).all()

    assert (metrics_df["processing_seconds"] >= 0).all()

    # R2 is allowed to be negative.


# --------------------------------------------------
# Test 6: Shared-site HGB metrics
# --------------------------------------------------

def test_hgb_shared_site_metrics(metrics_df):

    result = metrics_df[
        (metrics_df["dataset"] == "2025_shared_sites")
        & (metrics_df["model"] == "HistGradientBoosting")
    ]

    assert len(result) == 1

    row = result.iloc[0]

    assert row["observations"] == 7_775_667

    assert abs(row["MAE"] - 4.063888) < 0.00001

    assert abs(row["RMSE"] - 8.310521) < 0.00001

    assert abs(row["R2"] - 0.033097) < 0.00001


# --------------------------------------------------
# Test 7: New-site HGB metrics
# --------------------------------------------------

def test_hgb_new_site_metrics(metrics_df):

    result = metrics_df[
        (metrics_df["dataset"] == "2025_new_sites")
        & (metrics_df["model"] == "HistGradientBoosting")
    ]

    assert len(result) == 1

    row = result.iloc[0]

    assert row["observations"] == 315_784

    assert abs(row["MAE"] - 3.847280) < 0.00001

    assert abs(row["RMSE"] - 6.619542) < 0.00001

    assert abs(row["R2"] - 0.049799) < 0.00001


