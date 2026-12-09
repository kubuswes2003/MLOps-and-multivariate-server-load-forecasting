# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 09:31:24 2026

@author: CAROLINA
"""

# -*- coding: utf-8 -*-
"""
Helper for TP1: build lagged variables (a window of the last L steps)
to predict CPU at the next step. Windows that cross a time gap, or that
contain a missing value, are removed (never interpolated).
"""

import numpy as np
import pandas as pd

STEP = 10                                    # sampling interval (seconds)
VARS = ["cpu", "mem", "net_in", "net_out", "disk_io"]


def make_lagged(df, L, variables=VARS, step=STEP):
    """
    For each time t, use the window x_t, x_(t-1), ..., x_(t-L+1)
    (L steps, all variables) to predict cpu at t+1.

    Columns: <var>_lag0 (current step t), <var>_lag1 (t-1), ...
             hour_sin, hour_cos (time of day at t, relative to trace start)
             y_next (target), time_stamp (time t)
    """
    ts = df["time_stamp"]

    cols = {}
    for k in range(L):
        for v in variables:
            cols[f"{v}_lag{k}"] = df[v].shift(k)
    X = pd.DataFrame(cols)

    y = df["cpu"].shift(-1).rename("y_next")

    # window is regular if t+1 is exactly L steps after t-L+1
    span = ts.shift(-1) - ts.shift(L - 1)
    ok = (span == L * step) & y.notna() & X.notna().all(axis=1)

    out = X.loc[ok].astype("float32")
    hour = (ts[ok] % 86400) / 3600
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24).astype("float32")
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24).astype("float32")
    out["y_next"] = y[ok].astype("float32")
    out["time_stamp"] = ts[ok]
    return out