"""Chronological train / validation / test split (Q6). Never shuffle."""

import pandas as pd


def chronological_split(
    df: pd.DataFrame, train_end: str, val_end: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by time: train < train_end <= val < val_end <= test.

    Args:
        df: DataFrame with a TimedeltaIndex (time since trace start).
        train_end: End of training period, e.g. "5D".
        val_end: End of validation period, e.g. "6D".

    Returns:
        (train, val, test) DataFrames, in chronological order, non-overlapping.

    Raises:
        ValueError: If train_end >= val_end.
    """
    t_train, t_val = pd.Timedelta(train_end), pd.Timedelta(val_end)
    if t_train >= t_val:
        raise ValueError(f"train_end ({train_end}) must be before val_end ({val_end})")
    index = df.index
    return (
        df[index < t_train],
        df[(index >= t_train) & (index < t_val)],
        df[index >= t_val],
    )
