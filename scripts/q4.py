# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 09:31:20 2026

@author: CAROLINA
"""

# -*- coding: utf-8 -*-
"""
TP1 - Q4 (steps 1-2): build lagged variables for several window sizes
and check that they are correct.
Needs lagging.py in the same folder.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from lagging import make_lagged, VARS, STEP

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "machine_cleaned.csv")
(ROOT / "tables").mkdir(exist_ok=True)

# Window sizes L (number of past steps given to the model)
WINDOWS = [1, 3, 6, 30, 90]      # 10 s, 30 s, 1 min, 5 min, 15 min

# ---------------------------------------------------------------
# Step 1: build one dataset per window size, count what is kept
# ---------------------------------------------------------------
n_total = len(df) - 1            # last row has no "next" value
rows = []
datasets = {}
for L in WINDOWS:
    d = make_lagged(df, L)
    datasets[L] = d
    n_feat = sum("_lag" in c for c in d.columns) + 2   # +2 hour features
    rows.append({
        "L (steps)": L,
        "window (s)": L * STEP,
        "features": n_feat,
        "rows kept": len(d),
        "rows lost": n_total - len(d),
        "kept (%)": round(100 * len(d) / n_total, 2),
    })
summary = pd.DataFrame(rows)
print("--- Lagged datasets ---")
print(summary.to_string(index=False))
summary.to_csv(ROOT / "tables" / "q4_lag_windows.csv", index=False)

# ---------------------------------------------------------------
# Step 2: verify the construction on random rows (L = 6)
#   lag k of variable v at time t must equal the raw value k steps before,
#   and y_next must equal the raw CPU one step after.
# ---------------------------------------------------------------
L = 6
d = datasets[L]
ts_to_idx = pd.Series(df.index, index=df["time_stamp"])
rng = np.random.default_rng(0)
sample = rng.choice(len(d), size=300, replace=False)

errors = 0
for i in sample:
    row = d.iloc[i]
    idx = ts_to_idx[row["time_stamp"]]
    for k in range(L):
        for v in VARS:
            if not np.isclose(row[f"{v}_lag{k}"], df.loc[idx - k, v]):
                errors += 1
    if not np.isclose(row["y_next"], df.loc[idx + 1, "cpu"]):
        errors += 1
    # the whole window must be regular (10 s steps)
    window_ts = df.loc[idx - L + 1: idx + 1, "time_stamp"].diff().dropna()
    if not (window_ts == STEP).all():
        errors += 1

print("\n--- Check on 300 random rows (L = 6) ---")
print("Errors found:", errors, "(0 means the construction is correct)")

# Example of one row, to understand the columns
print("\nExample row (L = 3):")
print(datasets[3].iloc[1000].round(2).to_string())