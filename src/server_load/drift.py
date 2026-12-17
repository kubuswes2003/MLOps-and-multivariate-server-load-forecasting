"""Regime change and drift monitoring (Q11–Q13)."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

CPU_MAX = 100.0  # utilisation is bounded at 100 %


def inject_regime_change(
    df: pd.DataFrame, start: str, column: str, factor: float, upper: float = CPU_MAX
) -> pd.DataFrame:
    """Return a copy of df with a synthetic regime change from ``start`` onward (Q11).

    A workload surge multiplies the load by ``factor``; values are clipped at ``upper`` so a
    strong surge also produces saturation. Apply it before building lags, so that the model
    inputs and the target see the same change.

    Args:
        df: Regularly sampled DataFrame with a TimedeltaIndex.
        start: Change-point as offset from trace start, e.g. "7D".
        column: Variable affected, e.g. "cpu".
        factor: Multiplicative change, e.g. 1.5 for +50 % load.
        upper: Upper bound of the variable.

    Returns:
        Modified copy; the original df is left untouched.
    """
    changed = df.copy()
    after = changed.index >= pd.Timedelta(start)
    changed.loc[after, column] = (changed.loc[after, column] * factor).clip(upper=upper)
    return changed


def rolling_error(y_true: pd.Series, y_pred: pd.Series, window: str) -> pd.Series:
    """Rolling mean absolute error — the drift indicator (Q12).

    Args:
        y_true: Observed values (TimedeltaIndex).
        y_pred: Predicted values, same index.
        window: Rolling window, e.g. "1h" (time-based, so gaps are handled).

    Returns:
        Rolling MAE series; NaN during the first ``window`` (warm-up, window not yet full).
    """
    rolled = (y_true - y_pred).abs().rolling(window).mean()
    return rolled.where(rolled.index >= rolled.index[0] + pd.Timedelta(window))


def alert_threshold(validation_errors: pd.Series, n_sigma: float) -> float:
    """Alert threshold derived from validation errors only: mean + n_sigma · std.

    Args:
        validation_errors: Rolling error measured on the validation period.
        n_sigma: Number of standard deviations above the mean.

    Returns:
        Threshold value; an alert fires when the rolling error exceeds it.
    """
    return float(validation_errors.mean() + n_sigma * validation_errors.std())


def sustained_alerts(indicator: pd.Series, threshold: float, min_duration: str) -> pd.Series:
    """True where the indicator has stayed above the threshold for the whole ``min_duration``.

    Requiring a minimum duration filters out single noisy spikes (false alarms).

    Args:
        indicator: Monitored series (TimedeltaIndex), e.g. the rolling MAE.
        threshold: Alert level.
        min_duration: How long the exceedance must last, e.g. "30min".

    Returns:
        Boolean series, True where an alert is active.
    """
    above = (indicator > threshold).astype(float)
    # The rolling minimum is 1 only if every value in the last ``min_duration`` was above.
    return above.rolling(min_duration).min().fillna(0).astype(bool)


def input_drift(reference: pd.Series, current: pd.Series) -> float:
    """Kolmogorov–Smirnov distance between two samples of one input (0 = same distribution).

    Args:
        reference: Values seen during training.
        current: Recent values, e.g. the last 24 hours.

    Returns:
        KS statistic in [0, 1], or NaN if either sample is empty.
    """
    ref, cur = reference.dropna().to_numpy(), current.dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    return float(ks_2samp(ref, cur).statistic)
