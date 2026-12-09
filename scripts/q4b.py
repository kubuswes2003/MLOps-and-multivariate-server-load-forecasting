# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 09:34:22 2026

@author: CAROLINA
"""

# -*- coding: utf-8 -*-
"""
TP1 - Q4 (step 3): how does the lag window size L change the error?
Compares train and validation error of a linear model (Ridge) and a
flexible model (HistGradientBoosting) for several window sizes.

Temporary chronological split, only to study the trade-off (the final
split is designed in Q6). The test period is NOT used here:
    train      : days 0   -> 5
    validation : days 5   -> 6.5
    (test)     : days 6.5 -> 8   (untouched)
All windows are compared on the SAME rows (those valid for the largest L),
so differences come from L and not from different data.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
from lagging import make_lagged

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "machine_cleaned.csv")
(ROOT / "tables").mkdir(exist_ok=True)
(ROOT / "figures").mkdir(exist_ok=True)

WINDOWS = [1, 3, 6, 30, 90]
DAY = 86400
t0 = df["time_stamp"].min()
TRAIN_END = t0 + 5.0 * DAY
VAL_END = t0 + 6.5 * DAY


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


# Rows valid for the largest window = common rows for all windows
common_ts = set(make_lagged(df, max(WINDOWS))["time_stamp"])

results = []
persistence_val = None

for L in WINDOWS:
    d = make_lagged(df, L)
    d = d[d["time_stamp"].isin(common_ts)]
    feats = [c for c in d.columns if c not in ("y_next", "time_stamp")]

    train = d[d["time_stamp"] < TRAIN_END]
    val = d[(d["time_stamp"] >= TRAIN_END) & (d["time_stamp"] < VAL_END)]
    Xtr, ytr = train[feats], train["y_next"]
    Xva, yva = val[feats], val["y_next"]

    if persistence_val is None:       # same for every L (same rows)
        persistence_val = rmse(yva, val["cpu_lag0"])

    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "HistGB": HistGradientBoostingRegressor(max_iter=200, random_state=0),
    }
    for name, model in models.items():
        model.fit(Xtr, ytr)               # scaler also fitted on train only
        results.append({
            "model": name, "L": L, "features": len(feats),
            "train_rows": len(train), "val_rows": len(val),
            "train_RMSE": rmse(ytr, model.predict(Xtr)),
            "val_RMSE": rmse(yva, model.predict(Xva)),
        })
    print("done L =", L, flush=True)

res = pd.DataFrame(results)
res["gap (val-train)"] = res["val_RMSE"] - res["train_RMSE"]
res = res.round(3)
print("\nPersistence RMSE on validation:", round(persistence_val, 3))
print(res.to_string(index=False))
res.to_csv(ROOT / "tables" / "q4_bias_variance.csv", index=False)

# ---------------------------------------------------------------
# Figure: train and validation RMSE versus window size
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, name in zip(axes, ["Ridge", "HistGB"]):
    r = res[res["model"] == name]
    ax.plot(r["L"], r["train_RMSE"], marker="o", label="train")
    ax.plot(r["L"], r["val_RMSE"], marker="o", label="validation")
    ax.axhline(persistence_val, color="gray", ls="--", label="persistence (val)")
    ax.set_xscale("log")
    ax.set_xticks(WINDOWS)
    ax.set_xticklabels(WINDOWS)
    ax.set_xlabel("window size L (steps of 10 s)")
    ax.set_title(name)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("RMSE (CPU %)")
axes[0].legend()
fig.tight_layout()
fig.savefig(ROOT / "figures" / "q4_bias_variance.png", dpi=120)
print("\nSaved tables/q4_bias_variance.csv and figures/q4_bias_variance.png")
plt.show()