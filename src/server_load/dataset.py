"""Model-ready dataset: features, target and chronological split, shared by every experiment."""

import logging

import pandas as pd

from server_load.config import ProjectConfig
from server_load.data import load_machine
from server_load.features import make_lag_features, make_target
from server_load.split import chronological_split

logger = logging.getLogger(__name__)

PART_NAMES = ("train", "val", "test")
_TARGET_COLUMN = "_target"

Part = tuple[pd.DataFrame, pd.Series]


def feature_names(config: ProjectConfig, lags: tuple[int, ...]) -> list[str]:
    """Model inputs: current values, their lags, then the calendar columns."""
    columns = list(config.lag_columns)
    lagged = [f"{col}_lag{k}" for col in columns for k in lags]
    return columns + lagged + list(config.calendar_columns)


def build_dataset(
    config: ProjectConfig, lags: tuple[int, ...] | None = None, df: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the machine, add lag features and the next-step target.

    Rows whose current CPU or target is missing are dropped (nothing to forecast from or to
    score against); other missing inputs are left for the model pipeline's imputer.

    Args:
        config: Project configuration.
        lags: Lags in resampled steps; defaults to ``config.lags``.
        df: Already loaded output of ``load_machine``, to avoid reloading in loops.

    Returns:
        (X, y) aligned on the same TimedeltaIndex.
    """
    lags = config.lags if lags is None else lags
    df = load_machine(config) if df is None else df
    features = make_lag_features(df, list(config.lag_columns), lags)[feature_names(config, lags)]
    target = make_target(df, config.target, config.horizon_steps)
    usable = target.notna() & features[config.target].notna()
    return features[usable], target[usable]


def _temporary_split(frame: pd.DataFrame, train_end: str, val_end: str) -> tuple[pd.DataFrame, ...]:
    """Same boundaries as ``chronological_split``; used until split.py is implemented (Q6)."""
    t_train, t_val = pd.Timedelta(train_end), pd.Timedelta(val_end)
    index = frame.index
    return (
        frame[index < t_train],
        frame[(index >= t_train) & (index < t_val)],
        frame[index >= t_val],
    )


def split_dataset(X: pd.DataFrame, y: pd.Series, config: ProjectConfig) -> dict[str, Part]:
    """Split features and target chronologically into train / val / test (Q6).

    Args:
        X: Feature matrix with a TimedeltaIndex.
        y: Target aligned with X.
        config: Project configuration (split boundaries).

    Returns:
        Mapping "train" / "val" / "test" to (X, y) pairs.
    """
    frame = X.assign(**{_TARGET_COLUMN: y})
    try:
        parts = chronological_split(frame, config.train_end, config.val_end)
    except NotImplementedError:
        logger.warning("split.py not implemented yet (Q6) - using the temporary split")
        parts = _temporary_split(frame, config.train_end, config.val_end)
    return {
        name: (part.drop(columns=_TARGET_COLUMN), part[_TARGET_COLUMN])
        for name, part in zip(PART_NAMES, parts)
    }
