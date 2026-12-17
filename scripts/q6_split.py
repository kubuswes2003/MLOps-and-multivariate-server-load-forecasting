# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 10:07:59 2026

@author: CAROLINA
"""

# -*- coding: utf-8 -*-
"""
TP1 - Q6: chronological train / validation / test split.
    train      : day 0   -> 5.0
    validation : day 5.0 -> 6.0
    test       : day 6.0 -> end of data (whole days: each set holds complete daily cycles)
No shuffling: the three periods follow each other in time.
"""

from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "machine_cleaned.csv")

DAY = 86400 #seconds in a day
t0 = df["time_stamp"].min()
t_end = df["time_stamp"].max()
TRAIN_END = t0 + 5.0 * DAY
VAL_END = t0 + 6.0 * DAY

ts = df["time_stamp"]
df["split"] = np.where(ts < TRAIN_END, "train",
              np.where(ts < VAL_END, "validation", "test"))

rows = []
for name, (a, b) in {"train": (t0, TRAIN_END),
                     "validation": (TRAIN_END, VAL_END),
                     "test": (VAL_END, t_end)}.items():
    rows.append({
        "split": name,
        "from (s)": int(a), "to (s)": int(b),
        "from (day)": round((a - t0) / DAY, 2),
        "to (day)": round((b - t0) / DAY, 2),
        "rows": int((df["split"] == name).sum()),
    })
table = pd.DataFrame(rows)
table["% of rows"] = (100 * table["rows"] / table["rows"].sum()).round(1)
print(table.to_string(index=False))