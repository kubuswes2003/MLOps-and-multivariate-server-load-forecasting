# TP1 – MLOps and multivariate server-load forecasting

## 👥 Work division

| Phase | **Person A – Carolina** (data & monitoring) | **Person B – Jakub** (models) |
|---|---|---|
| **A–B** Data & EDA | Q1 descriptive stats, target/horizon/sampling · Q3 time-series plots | Q2 choose ≥5 variables + justify · Q4 lag features |
| **C** Baselines | Q6 chronological split (`split.py`) | Q5 persistence + Ridge, derive objective (`models.py`) |
| **D** Advanced models | Q8 learning curves | Q7 Random Forest / Gradient Boosting · Q9 comparison table (`metrics.py`) |
| **E** Robustness | Q11 regime change · Q12 drift indicator + alert (`drift.py`) | Q10 predicted-vs-true scatter · error analysis |
| **F** Report | **Together:** Q13 deployment policy, final report (≤ 5 pages), fresh-clone reproducibility check | |

## 🗂️ Which file answers which question

Scripts are named after the question they answer (`qN_...py`) and write
`tables/qN_*.csv` / `figures/qN_*.png`. Run them from the project root:
`python scripts/<name>.py`.

| Q | Script (`scripts/`) | Library code used (`src/server_load/`) | Output | Owner |
|---|---|---|---|---|
| data | `q1_extract.py` (picks the machine with most rows), `q1_extract_streaming.py` (same, without unpacking) | – | `data/m_3330.csv` | C |
| Q1 | `q1_audit.py`, `q1_stats.py` | `data.py` | `tables/q1_descriptive_stats.csv`, `figures/q1_*.png` | C |
| Q2 | `q2_correlations.py` | `config.py` (input list) | `tables/q2_correlations.csv` | J + C |
| Q3 | `q3_timeseries.py` | – | `figures/q3_all_variables.png` | C |
| Q4 | `q4_lags.py` | `features.py`, `dataset.py` | `tables/q4_lags.csv` | J |
| Q5 | `q5_q7_q9_q10_models.py` | `models.py` (`persistence_forecast`, `build_ridge`) | – | J |
| Q6 | `q6_split.py` | `split.py`, `dataset.py` | split table (printed) | C |
| Q7 | `q5_q7_q9_q10_models.py` | `models.py` (`build_gradient_boosting`) | – | J |
| Q8 | `q8_learning_curves.py` | `models.py`, `dataset.py` | `tables/q8_learning_curves.csv`, `figures/q8_learning_curves.png` | C |
| Q9 | `q5_q7_q9_q10_models.py` | `metrics.py` | `tables/q9_results.csv` | J |
| Q10 | `q5_q7_q9_q10_models.py` | – | `figures/q10_scatter.png`, `figures/q10_pred_vs_true_time.png` | J |
| Q11–Q12 | `q11_q12_drift.py` | `drift.py`, `dataset.py` | `tables/q11_regime_change.csv`, `tables/q12_monitoring.csv`, `figures/q12_drift_monitoring.png` | C |
| Q13 | – (report text, numbers from `q11_q12_drift.py`) | `config.py` (alert rule) | – | both |

Files in `src/server_load/` are named by **role**, not by question, because several questions
share them (e.g. `models.py` serves Q5, Q7, Q8 and Q11). Each file's first line says which
questions it belongs to.

**Shared contract:** `load_machine(CONFIG)` returns a DataFrame indexed by time
(1-min steps) with columns `cpu, mem, mem_gps, mkpi, net_in, net_out, disk` plus derived
`net_in_diff, net_out_diff, hour, hour_sin, hour_cos`. `build_dataset(CONFIG)` and
`split_dataset(...)` in `dataset.py` turn it into model inputs (32 features) and the
train / val / test split. Every new script starts from these; don't change them without
telling the other.

**Data facts (machine `m_3330`)** – sampled every 10 s, 8 days, 94 % of steps present.
`mem_gps` / `mkpi` only exist from day 6 → not used as inputs. `net_in` / `net_out` only
ever increase (cumulative counters) → use `net_in_diff` / `net_out_diff`.

### ▶️ Start here – Carolina (Person A, Windows)

1. Do the [Setup](#setup-once-per-teammate) (Windows commands).
2. The data is already in the repo (`data\m_3330.csv`) — just `git pull`.
3. Q1, Q3, Q6 (`split.py`), Q8 and Q11–Q12 are done (`q6_split.py`, `q8_learning_curves.py`,
   `q11_q12_drift.py`). Every script starts from
   ```python
   from server_load.config import CONFIG
   from server_load.dataset import build_dataset, split_dataset
   X, y = build_dataset(CONFIG)
   split = split_dataset(X, y, CONFIG)   # {"train": (X, y), "val": (X, y), "test": (X, y)}
   ```

### ▶️ Start here – Jakub (Person B, macOS)

1. Do the [Setup](#setup-once-per-teammate). The data is already in the repo (`data/m_3330.csv`).
2. Q2, Q4, Q5, Q7, Q9, Q10 are done (`q4_lags.py`, `q5_q7_q9_q10_models.py`).

### 📦 Data – what is on GitHub and what isn't

- **Not on GitHub:** the 1.7 GB archive `machine_usage.tar.gz` (GitHub rejects files > 100 MB,
  and git keeps every committed file forever).
- **On GitHub:** only `data/m_3330.csv` (2.5 MB, the raw rows of our one machine), so we both
  use identical data. It can be rebuilt from the archive with the scripts below.
- Cleaning is done in code by `load_machine()`, so nobody edits data files by hand.

**Git routine:** `git pull` → work → `git add .` → `git commit -m "..."` → `git push`.
Nothing else from `data/` is committed (it's ignored automatically).

---

Predict the next-step CPU usage of one Alibaba data-centre machine from its
multivariate operational measurements, then monitor what happens when the data
distribution changes (drift).

Data: [Alibaba cluster-trace-v2018](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018),
file `machine_usage.csv` (~4000 machines, 8 days).

## Project structure

```
├── data/m_3330.csv        # the one machine we study (only data file in git)
├── src/server_load/       # shared library, imported by every script
│   ├── config.py          # every experiment setting (machine, lags, split, model, alert rule, seed)
│   ├── data.py            # read + clean + resample + derived columns (Q1–Q3)
│   ├── features.py        # lag features, target            (Q4)
│   ├── dataset.py         # model inputs + train/val/test   (Q4–Q12)
│   ├── split.py           # chronological split             (Q6)
│   ├── models.py          # persistence, Ridge, boosting    (Q5, Q7, Q8)
│   ├── metrics.py         # MAE, RMSE, R², normalised error (Q9)
│   └── drift.py           # regime change, drift alert      (Q11–Q12)
├── scripts/qN_*.py        # one script per question (table above)
├── tests/                 # pytest
├── tables/, figures/      # outputs used in the report (qN_ prefix)
└── report/report.tex      # final report, one section per question (max 5 pages)
```

## Setup (once per teammate)

**macOS / Linux**

```bash
git clone https://github.com/kubuswes2003/MLOps-and-multivariate-server-load-forecasting.git
cd MLOps-and-multivariate-server-load-forecasting
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

**Windows (cmd)** — type one line at a time; use `cd /d` to switch drives (e.g. to `E:`)

```bat
cd /d "E:\Universidad\PS M2 SAAS"
git clone https://github.com/kubuswes2003/MLOps-and-multivariate-server-load-forecasting.git
cd MLOps-and-multivariate-server-load-forecasting
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

The pip upgrade is required: old pip versions fail on `pip install -e .`
Check it works: `python -c "from server_load.config import CONFIG; print(CONFIG.machine_csv)"`.

First time only, set your git identity:
`git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"`.

## Rebuild the data from the official source (optional)

`data/m_3330.csv` is already in the repo; these steps only show how it was produced.

1. Download `machine_usage.tar.gz` (1.7 GB) into `data/`:

   ```bash
   curl -L -o data/machine_usage.tar.gz http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/machine_usage.tar.gz
   ```

   SHA-256 (optional check): `3e6ee87fd204bb85b9e234c5c75a5096580fdabc8f085b224033080090753a7a`

2. Extract one machine (streams the archive, nothing big is unpacked):

   ```bash
   python scripts/q1_extract_streaming.py --machine-id m_3330
   ```

   This writes `data/m_3330.csv`. The machine id must match `machine_id` in
   `src/server_load/config.py`. (`m_3330` is the machine with the most recorded rows;
   `scripts/q1_extract.py` finds it from the unpacked `machine_usage.csv`.)

## Reproduce

```bash
pytest
python scripts/q1_audit.py               # also writes data/machine_cleaned.csv for q1/q3/q6
python scripts/q1_stats.py
python scripts/q2_correlations.py
python scripts/q3_timeseries.py
python scripts/q4_lags.py
python scripts/q6_split.py
python scripts/q5_q7_q9_q10_models.py
python scripts/q8_learning_curves.py
python scripts/q11_q12_drift.py
```

All settings live in `src/server_load/config.py`; random seed = 42.

## Teamwork rules

- `git pull` before working, small commits, `git push` when you stop.
- One script per question in `scripts/`; shared logic goes in `src/` — tell the other
  before changing a shared function's signature.
- Fit scalers/imputers/models on **training data only**; never select a model on the test set.

Course: Artificial Intelligence – Master, Université d'Évry (TP1).
