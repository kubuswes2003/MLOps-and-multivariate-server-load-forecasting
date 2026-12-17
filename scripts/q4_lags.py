#!/usr/bin/env python3
"""Choice of the lag window (Q4): CPU autocorrelation and validation error per lag set.

1. Autocorrelation corr(y_t, y_{t-tau}) up to 3 days, with its zero crossings and extrema
   (the characteristic lags of the daily cycle) -> figures/q4_autocorrelation.png.
2. Train and validation RMSE for several lag sets: short regular lags, lags at the
   autocorrelation zero crossings / extrema, and every minute up to 200 -> tables/q4_lags.csv.

Every lag set uses the same rows and the same chronological split; the test period is not used.

Example:
    python scripts/q4_lags.py
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from server_load.config import CONFIG, FIGURES_DIR, PROJECT_ROOT
from server_load.data import load_machine
from server_load.dataset import build_dataset, split_dataset
from server_load.metrics import regression_report
from server_load.models import build_gradient_boosting, build_ridge

logger = logging.getLogger(__name__)

RESULTS_CSV = PROJECT_ROOT / "tables" / "q4_lags.csv"
ACF_PNG = FIGURES_DIR / "q4_autocorrelation.png"

MAX_LAG_MINUTES = 3 * 24 * 60
SMOOTHING_MINUTES = 31  # removes minute-level wiggles before locating extrema
EXTREMUM_HALF_WINDOW = 30
MIN_GAP_BETWEEN_EXTREMA = 120
MINUTES_PER_HOUR = 60
# Above this many features boosting is slow and adds nothing to the comparison.
MAX_FEATURES_FOR_BOOSTING = 100
SHORT_LAGS = (1, 5, 15, 30, 60)
DENSE_LAGS = tuple(range(1, 201))
# alpha barely matters here (see Q5); boosting settings are the ones selected in Q7.
RIDGE_ALPHA = 1.0
GB_PARAMS = {"learning_rate": 0.03, "max_depth": 3, "max_iter": 300}
FIGURE_DPI = 150


def autocorrelation(series: pd.Series, max_lag: int) -> np.ndarray:
    """corr(y_t, y_{t-k}) for k = 0..max_lag, using only pairs where both values exist."""
    return np.array([series.corr(series.shift(k)) for k in range(max_lag + 1)])


def zero_crossings(acf: np.ndarray) -> list[int]:
    """Lags where the autocorrelation changes sign (first lag of each change)."""
    signs = np.sign(acf)
    crossings = [k for k in range(1, len(acf)) if signs[k] != signs[k - 1]]
    # Noise near zero can produce a few crossings within minutes; keep the first of each burst.
    return [k for i, k in enumerate(crossings) if i == 0 or k - crossings[i - 1] > MINUTES_PER_HOUR]


def extrema(acf: np.ndarray) -> list[int]:
    """Lags of the local maxima and minima of the smoothed autocorrelation (lag 0 excluded)."""
    smooth = pd.Series(acf).rolling(SMOOTHING_MINUTES, center=True, min_periods=1).mean().values
    found: list[int] = []
    w = EXTREMUM_HALF_WINDOW
    for k in range(w, len(acf) - w):
        window = smooth[k - w : k + w + 1]
        if smooth[k] in (window.max(), window.min()) and not np.isclose(window.max(), window.min()):
            if not found or k - found[-1] > MIN_GAP_BETWEEN_EXTREMA:
                found.append(k)
    return found[1:] if found and found[0] < MINUTES_PER_HOUR else found


def plot_autocorrelation(acf: np.ndarray, crossings: list[int], peaks: list[int]) -> None:
    """Save the autocorrelation with its zero crossings and extrema marked."""
    hours = np.arange(len(acf)) / MINUTES_PER_HOUR
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(hours, acf, lw=1, label="corr(cpu$_t$, cpu$_{t-\\tau}$)")
    ax.axhline(0, color="k", lw=0.6)
    ax.scatter(np.array(crossings) / MINUTES_PER_HOUR, acf[crossings], color="tab:red", zorder=3,
               label="zero crossings")
    ax.scatter(np.array(peaks) / MINUTES_PER_HOUR, acf[peaks], color="tab:green", marker="s",
               zorder=3, label="extrema")
    ax.set(xlabel="lag $\\tau$ (hours)", ylabel="autocorrelation", xticks=range(0, 73, 6))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.savefig(ACF_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def evaluate_lags(df: pd.DataFrame, lags: tuple[int, ...]) -> dict[str, float]:
    """Train Ridge (and boosting if small enough) with one lag set; return train / val RMSE."""
    X, y = build_dataset(CONFIG, lags=lags, df=df)
    split = split_dataset(X, y, CONFIG)
    (X_tr, y_tr), (X_va, y_va) = split["train"], split["val"]
    row: dict[str, float] = {"features": X.shape[1]}
    models = {"Ridge": build_ridge(RIDGE_ALPHA)}
    if X.shape[1] <= MAX_FEATURES_FOR_BOOSTING:
        models["HistGB"] = build_gradient_boosting(CONFIG.random_seed, **GB_PARAMS)
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        row[f"{name} train RMSE"] = regression_report(y_tr, model.predict(X_tr))["RMSE"]
        row[f"{name} val RMSE"] = regression_report(y_va, model.predict(X_va))["RMSE"]
    return row


def lag_sets(crossings: list[int], peaks: list[int]) -> dict[str, tuple[int, ...]]:
    """Candidate lag sets: none, short regular lags, autocorrelation-based lags, dense lags."""
    to_hours = lambda lags: ", ".join(f"{k / MINUTES_PER_HOUR:.0f}h" for k in lags)
    return {
        "none": (),
        "1": (1,),
        "1, 5, 15": (1, 5, 15),
        "1, 5, 15, 30, 60": SHORT_LAGS,
        f"short + zero crossings ({to_hours(crossings)})": SHORT_LAGS + tuple(crossings),
        f"short + extrema ({to_hours(peaks)})": SHORT_LAGS + tuple(peaks),
        "short + 24h": SHORT_LAGS + (24 * MINUTES_PER_HOUR,),
        "every minute 1-200": DENSE_LAGS,
    }


def main() -> None:
    """Autocorrelation figure, then the lag-set comparison table."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = load_machine(CONFIG)

    acf = autocorrelation(df[CONFIG.target], MAX_LAG_MINUTES)
    crossings, peaks = zero_crossings(acf), extrema(acf)
    logger.info("Zero crossings (h): %s", [round(k / MINUTES_PER_HOUR, 1) for k in crossings])
    logger.info("Extrema (h): %s, values %s",
                [round(k / MINUTES_PER_HOUR, 1) for k in peaks], np.round(acf[peaks], 2).tolist())
    plot_autocorrelation(acf, crossings, peaks)

    sets = lag_sets(crossings, peaks)
    results = pd.DataFrame({name: evaluate_lags(df, lags) for name, lags in sets.items()}).T
    results["features"] = results["features"].astype(int)
    RESULTS_CSV.parent.mkdir(exist_ok=True)
    results.round(3).to_csv(RESULTS_CSV, index_label="lags (min)")
    with pd.option_context("display.width", 220, "display.max_columns", None):
        logger.info("Lag sets (validation = day 5-6):\n%s", results.round(3))
    logger.info("Saved %s and %s", RESULTS_CSV.name, ACF_PNG.name)


if __name__ == "__main__":
    main()
