"""Tests for the data-loading pipeline."""

import numpy as np
import pandas as pd
import pytest

from server_load.data import (
    RAW_COLUMNS,
    add_derived_features,
    clean_usage,
    read_machine_csv,
    resample_usage,
)

RAW_ROW = "m_1,0,40,60,,,45.2,38.1,3\nm_1,10,45,61,,,45.2,38.1,4\n"


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Five raw rows, unsorted, with invalid disk values and a duplicate timestamp."""
    rows = [
        ["m_1", 20, 50, 60, 10, 3, 30, 30, 101],
        ["m_1", 0, 40, 60, 10, 3, 30, 30, -1],
        ["m_1", 10, 45, 60, 10, 3, 30, 30, 20],
        ["m_1", 10, 47, 60, 10, 3, 30, 30, 22],
        ["m_1", 70, 55, 60, 10, 3, 30, 30, 25],
    ]
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def test_clean_usage_marks_invalid_as_nan(raw_df: pd.DataFrame) -> None:
    cleaned = clean_usage(raw_df)
    assert np.isnan(cleaned.loc[pd.Timedelta(seconds=0), "disk"])
    assert np.isnan(cleaned.loc[pd.Timedelta(seconds=20), "disk"])


def test_clean_usage_sorts_and_deduplicates(raw_df: pd.DataFrame) -> None:
    cleaned = clean_usage(raw_df)
    assert cleaned.index.is_monotonic_increasing
    assert cleaned.index.is_unique
    assert cleaned.loc[pd.Timedelta(seconds=10), "cpu"] == 47  # last duplicate kept


def test_resample_keeps_gaps(raw_df: pd.DataFrame) -> None:
    resampled = resample_usage(clean_usage(raw_df), "30s")
    assert len(resampled) == 3  # bins at 0 s, 30 s, 60 s
    assert resampled["cpu"].isna().sum() == 1  # nothing between 30 s and 60 s


def test_read_machine_csv_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        read_machine_csv(tmp_path / "missing.csv")


@pytest.mark.parametrize(
    "header", ["", "machine_id,time_stamp,cpu,mem,mem_gps,mkpi,net_in,net_out,disk_io\n"]
)
def test_read_machine_csv_with_or_without_header(tmp_path, header: str) -> None:
    path = tmp_path / "m.csv"
    path.write_text(header + RAW_ROW, encoding="utf-8")
    df = read_machine_csv(path)
    assert list(df.columns) == RAW_COLUMNS  # disk_io renamed to disk
    assert len(df) == 2
    assert df["cpu"].tolist() == [40, 45]


def test_add_derived_features() -> None:
    index = pd.to_timedelta([0, 1, 2], unit="h")
    df = pd.DataFrame({"net_in": [10.0, 10.0, 12.5], "net_out": [5.0, 6.0, 6.0]}, index=index)
    out = add_derived_features(df)
    assert np.isnan(out["net_in_diff"].iloc[0])  # no previous step at the start
    assert out["net_in_diff"].tolist()[1:] == [0.0, 2.5]
    assert out["net_out_diff"].tolist()[1:] == [1.0, 0.0]
    assert out["hour"].tolist() == [0.0, 1.0, 2.0]
    assert out["hour_sin"].iloc[0] == pytest.approx(0.0)
    assert out["hour_cos"].iloc[0] == pytest.approx(1.0)  # midnight = top of the circle
    assert "net_in_diff" not in df.columns  # input left untouched
