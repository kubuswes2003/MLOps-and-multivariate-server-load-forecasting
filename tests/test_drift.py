"""Tests for the chronological split (Q6) and the drift tools (Q11-Q12)."""

import numpy as np
import pandas as pd
import pytest

from server_load.drift import (
    alert_threshold,
    inject_regime_change,
    input_drift,
    rolling_error,
    sustained_alerts,
)
from server_load.split import chronological_split


@pytest.fixture
def minutes() -> pd.DataFrame:
    index = pd.to_timedelta(np.arange(3 * 24 * 60), unit="min")  # 3 days
    return pd.DataFrame({"cpu": np.full(len(index), 60.0)}, index=index)


def test_split_boundaries(minutes: pd.DataFrame) -> None:
    train, val, test = chronological_split(minutes, "1D", "2D")
    assert train.index.max() < pd.Timedelta("1D") <= val.index.min()
    assert val.index.max() < pd.Timedelta("2D") <= test.index.min()
    assert len(train) + len(val) + len(test) == len(minutes)


def test_split_rejects_wrong_order(minutes: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        chronological_split(minutes, "2D", "1D")


def test_regime_change_only_after_start_and_clipped(minutes: pd.DataFrame) -> None:
    changed = inject_regime_change(minutes, "2D", "cpu", factor=2.0)
    before = changed.index < pd.Timedelta("2D")
    assert (changed.loc[before, "cpu"] == 60.0).all()
    assert (changed.loc[~before, "cpu"] == 100.0).all()  # 120 clipped at 100
    assert (minutes["cpu"] == 60.0).all()  # original untouched


def test_rolling_error_skips_warm_up(minutes: pd.DataFrame) -> None:
    y = minutes["cpu"]
    error = rolling_error(y, y + 2.0, "1h")
    assert error[error.index < pd.Timedelta("1h")].isna().all()
    assert error.dropna().eq(2.0).all()


def test_alert_threshold_is_mean_plus_n_std() -> None:
    errors = pd.Series([1.0, 2.0, 3.0])
    assert alert_threshold(errors, 3.0) == pytest.approx(2.0 + 3.0 * 1.0)


def test_short_spikes_do_not_raise_sustained_alerts() -> None:
    index = pd.to_timedelta(np.arange(120), unit="min")
    indicator = pd.Series(0.0, index=index)
    indicator.iloc[10:20] = 10.0  # 10-min spike
    indicator.iloc[60:100] = 10.0  # 40-min exceedance
    alerts = sustained_alerts(indicator, threshold=5.0, min_duration="30min")
    assert not alerts.iloc[:60].any()
    assert alerts.iloc[90:100].all()


def test_input_drift_zero_for_same_distribution_and_large_for_shift() -> None:
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(size=2000))
    assert input_drift(reference, reference) == 0.0
    assert input_drift(reference, reference + 3.0) > 0.8
