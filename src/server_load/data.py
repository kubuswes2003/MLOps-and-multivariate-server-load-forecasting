"""Load, clean and resample one machine; derived columns (Q1-Q3, used by all questions)."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from server_load.config import ProjectConfig

logger = logging.getLogger(__name__)

# Column order follows cluster-trace-v2018/schema.txt. The original trace has no header
# row; extracts saved with pandas do (first field "machine_id", last "disk_io").
HEADER_MARKER = "machine_id"
RAW_COLUMNS = [
    "machine_id",
    "time_stamp",
    "cpu",
    "mem",
    "mem_gps",
    "mkpi",
    "net_in",
    "net_out",
    "disk",
]
FEATURE_COLUMNS = RAW_COLUMNS[2:]

# Columns documented as normalised to [0, 100]; -1 and 101 flag invalid readings.
BOUNDED_COLUMNS = ["cpu", "mem", "mem_gps", "net_in", "net_out", "disk"]
VALID_MIN, VALID_MAX = 0.0, 100.0

# net_in / net_out never decrease over the 8 days: they behave like cumulative counters,
# so the traffic during a step is their difference (Q2).
COUNTER_COLUMNS = ["net_in", "net_out"]
SECONDS_PER_HOUR = 3600
HOURS_PER_DAY = 24


def _has_header(path: Path) -> bool:
    """Return True if the CSV starts with a header row instead of data."""
    with path.open(encoding="utf-8") as f:
        return f.readline().startswith(HEADER_MARKER)


def read_machine_csv(path: Path) -> pd.DataFrame:
    """Read the raw per-machine CSV extracted from machine_usage.tar.gz.

    Args:
        path: CSV with the 9 raw columns, with or without a header row
            (header names are replaced by RAW_COLUMNS, e.g. disk_io -> disk).

    Returns:
        Raw DataFrame with named columns.

    Raises:
        FileNotFoundError: If the file is missing (run scripts/q1_extract_streaming.py first).
        ValueError: If the file is empty.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/q1_extract_streaming.py first (see README)."
        )
    df = pd.read_csv(path, header=0 if _has_header(path) else None, names=RAW_COLUMNS)
    if df.empty:
        raise ValueError(f"{path} is empty — wrong machine id or failed extraction?")
    logger.info("Read %d raw rows from %s", len(df), path)
    return df


def clean_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Mark invalid readings as NaN, sort by time and drop duplicate timestamps.

    Args:
        df: Raw DataFrame from read_machine_csv.

    Returns:
        Cleaned DataFrame indexed by a TimedeltaIndex (time since trace start).
    """
    out = df.drop(columns="machine_id").copy()
    for col in BOUNDED_COLUMNS:
        invalid = (out[col] < VALID_MIN) | (out[col] > VALID_MAX)
        if invalid.any():
            logger.info("%s: %d invalid values set to NaN", col, int(invalid.sum()))
        out.loc[invalid, col] = np.nan

    out = out.sort_values("time_stamp").drop_duplicates("time_stamp", keep="last")
    # The trace only gives seconds since its start, so a timedelta is the honest index.
    out.index = pd.to_timedelta(out.pop("time_stamp"), unit="s")
    out.index.name = "elapsed"
    return out


def resample_usage(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Average irregular samples onto a regular grid; gaps stay NaN on purpose (Q3).

    Args:
        df: Cleaned DataFrame with a TimedeltaIndex.
        rule: Pandas offset alias, e.g. "1min".

    Returns:
        Regularly sampled DataFrame.
    """
    return df.resample(rule).mean()


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-step traffic of the network counters and the position within the day.

    Both use only the current and previous rows, so they introduce no leakage.

    Args:
        df: Regularly sampled DataFrame with a TimedeltaIndex.

    Returns:
        Copy of df with ``net_in_diff``, ``net_out_diff``, ``hour``, ``hour_sin`` and
        ``hour_cos`` added. ``hour`` is counted from the trace start (true clock time is not
        published). The sin/cos pair places hours on a circle, so 23 h and 0 h are neighbours;
        models use the pair, ``hour`` is kept for plots.
    """
    out = df.copy()
    for col in COUNTER_COLUMNS:
        out[f"{col}_diff"] = out[col].diff()
    elapsed_hours = out.index.total_seconds() / SECONDS_PER_HOUR
    out["hour"] = elapsed_hours % HOURS_PER_DAY
    angle = 2 * np.pi * out["hour"] / HOURS_PER_DAY
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)
    return out


def load_machine(config: ProjectConfig) -> pd.DataFrame:
    """Full pipeline: read, clean, resample and add derived features.

    Args:
        config: Project configuration.

    Returns:
        Regularly sampled DataFrame with FEATURE_COLUMNS plus the derived columns of
        add_derived_features.
    """
    raw = read_machine_csv(config.machine_csv)
    resampled = resample_usage(clean_usage(raw), config.resample_rule)
    return add_derived_features(resampled)
