
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_FILE = (
    PROJECT_ROOT
    / "reports"
    / "temporal_analysis"
    / "temporal_transfer_2025_utc_strict"
    / "temporal_transfer_2025_utc_strict_metrics.csv"
)

EXPECTED_RESULTS = {
    ("2025_Shared_Sites", "Persistence"): {
        "n": 7_627_383,
        "MAE": 1.628227,
        "RMSE": 4.326187,
        "R2": 0.737834,
    },
    ("2025_Shared_Sites", "Ridge"): {
        "n": 7_627_383,
        "MAE": 1.705808,
        "RMSE": 4.185174,
        "R2": 0.754647,
    },
    ("2025_Shared_Sites", "HistGradientBoosting"): {
        "n": 7_627_383,
        "MAE": 1.717610,
        "RMSE": 5.565631,
        "R2": 0.566096,
    },
    ("2025_New_Sites", "Persistence"): {
        "n": 311_563,
        "MAE": 1.136578,
        "RMSE": 2.649345,
        "R2": 0.848285,
    },
    ("2025_New_Sites", "Ridge"): {
        "n": 311_563,
        "MAE": 1.301116,
        "RMSE": 2.658127,
        "R2": 0.847277,
    },
    ("2025_New_Sites", "HistGradientBoosting"): {
        "n": 311_563,
        "MAE": 1.265198,
        "RMSE": 3.130274,
        "R2": 0.788205,
    },
}


@pytest.fixture(scope="module")
def metrics_df():

    assert METRICS_FILE.exists(), (
        f"Final experiment metrics not found: {METRICS_FILE}"
    )

    return pd.read_csv(METRICS_FILE)


def test_metrics_file_exists():
    assert METRICS_FILE.exists()


def test_metrics_required_columns(metrics_df):

    required_columns = {
        "n",
        "MAE",
        "RMSE",
        "R2",
        "Bias_pred_minus_actual",
        "Underprediction_percent",
        "dataset",
        "model",
    }

    assert required_columns.issubset(metrics_df.columns)


def test_expected_datasets_and_models(metrics_df):

    assert set(metrics_df["dataset"]) == {
        "2025_Shared_Sites",
        "2025_New_Sites",
    }

    assert set(metrics_df["model"]) == {
        "Persistence",
        "Ridge",
        "HistGradientBoosting",
    }


def test_metrics_have_no_missing_values(metrics_df):

    required_values = [
        "n",
        "MAE",
        "RMSE",
        "R2",
        "Bias_pred_minus_actual",
        "Underprediction_percent",
        "dataset",
        "model",
    ]

    assert not metrics_df[required_values].isnull().any().any()


def test_metrics_values_are_valid(metrics_df):

    assert (metrics_df["n"] > 0).all()
    assert (metrics_df["MAE"] >= 0).all()
    assert (metrics_df["RMSE"] >= 0).all()
    assert (metrics_df["Underprediction_percent"] >= 0).all()
    assert (metrics_df["Underprediction_percent"] <= 100).all()

    # R2 and prediction bias can legitimately be negative.


@pytest.mark.parametrize(
    "key,expected",
    EXPECTED_RESULTS.items(),
)
def test_final_experiment_metrics(metrics_df, key, expected):

    dataset, model = key

    result = metrics_df[
        (metrics_df["dataset"] == dataset)
        & (metrics_df["model"] == model)
    ]

    assert len(result) == 1

    row = result.iloc[0]

    assert row["n"] == expected["n"]

    for metric in ["MAE", "RMSE", "R2"]:
        assert row[metric] == pytest.approx(
            expected[metric],
            abs=0.000001,
        )


def test_metrics_contain_exactly_six_experiments(metrics_df):
    assert len(metrics_df) == 6
