"""Tests for lag features, target, models, metrics and the dataset split (Q4-Q9)."""

import numpy as np
import pandas as pd
import pytest

from server_load.config import ProjectConfig
from server_load.dataset import build_dataset, split_dataset
from server_load.features import make_lag_features, make_target
from server_load.metrics import regression_report
from server_load.models import build_gradient_boosting, build_ridge, persistence_forecast

N_MINUTES = 12 * 24 * 60  # 12 days, enough for the 5 / 6.5-day split


@pytest.fixture
def minutes() -> pd.DataFrame:
    index = pd.to_timedelta(np.arange(5), unit="min")
    return pd.DataFrame({"cpu": [10.0, 20.0, 30.0, 40.0, 50.0]}, index=index)


def test_lags_use_only_past_values(minutes: pd.DataFrame) -> None:
    out = make_lag_features(minutes, ["cpu"], (1, 2))
    assert out["cpu_lag1"].tolist()[1:] == [10.0, 20.0, 30.0, 40.0]
    assert out["cpu_lag2"].tolist()[2:] == [10.0, 20.0, 30.0]
    assert out["cpu_lag1"].isna().iloc[0]


def test_target_is_next_value(minutes: pd.DataFrame) -> None:
    target = make_target(minutes, "cpu", 1)
    assert target.tolist()[:4] == [20.0, 30.0, 40.0, 50.0]
    assert np.isnan(target.iloc[-1])
    assert target.name == "cpu_t+1"


def test_persistence_repeats_current_value(minutes: pd.DataFrame) -> None:
    assert persistence_forecast(minutes["cpu"]).tolist() == minutes["cpu"].tolist()


def test_regression_report_known_values() -> None:
    y_true = pd.Series([1.0, 2.0, 3.0, np.nan])
    y_pred = np.array([1.0, 2.0, 5.0, 4.0])  # last pair dropped: y_true is NaN
    report = regression_report(y_true, y_pred)
    assert report["MAE"] == pytest.approx(2 / 3)
    assert report["RMSE"] == pytest.approx(np.sqrt(4 / 3))
    assert report["NRMSE"] == pytest.approx(report["RMSE"] / 1.0)  # std of [1, 2, 3] is 1


def test_regression_report_rejects_all_missing() -> None:
    with pytest.raises(ValueError):
        regression_report(pd.Series([np.nan, np.nan]), np.array([1.0, 2.0]))


@pytest.mark.parametrize("model", [build_ridge(1.0), build_gradient_boosting(0, max_iter=20)])
def test_models_handle_missing_inputs(model) -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = 2 * X["a"] + rng.normal(scale=0.1, size=200)
    X.iloc[::10, 1] = np.nan
    assert model.fit(X, y).predict(X).shape == (200,)


def test_split_is_chronological_and_complete() -> None:
    config = ProjectConfig()
    index = pd.to_timedelta(np.arange(N_MINUTES), unit="min")
    df = pd.DataFrame({col: 1.0 for col in [*config.lag_columns, *config.calendar_columns]},
                      index=index)
    df["cpu"] = np.arange(N_MINUTES, dtype=float)
    X, y = build_dataset(config, df=df)
    parts = split_dataset(X, y, config)
    train, val, test = (parts[name][0].index for name in ("train", "val", "test"))
    assert train.max() < val.min() and val.max() < test.min()
    assert len(train) + len(val) + len(test) == len(X)
    assert val.min() == pd.Timedelta(config.train_end)
    assert test.min() == pd.Timedelta(config.val_end)
