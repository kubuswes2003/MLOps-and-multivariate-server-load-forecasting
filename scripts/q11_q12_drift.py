#!/usr/bin/env python3
"""Q11-Q12: synthetic regime change in the test period and a rolling-error drift indicator.

Q11: from ``regime_change_start`` (day 7) the CPU load is multiplied by
``regime_change_factor`` (workload surge, clipped at 100 %). The final Ridge model, trained once
on the training period, is scored before and after the change, next to the unchanged data.
Q12: the drift indicator is the rolling MAE over ``monitor_window``; its alert threshold
(mean + 3 std) comes from the validation period only. An alert counts when it lasts at least
``alert_min_duration``. Two more monitored quantities for the Q13 policy are computed: the
model / persistence error ratio and the input drift (Kolmogorov-Smirnov distance of CPU).

Example:
    python scripts/q11_q12_drift.py
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from server_load.config import CONFIG, FIGURES_DIR, PROJECT_ROOT
from server_load.data import load_machine
from server_load.dataset import build_dataset, split_dataset
from server_load.drift import (
    alert_threshold,
    inject_regime_change,
    input_drift,
    rolling_error,
    sustained_alerts,
)
from server_load.metrics import regression_report
from server_load.models import build_ridge

logger = logging.getLogger(__name__)

TABLES_DIR = PROJECT_ROOT / "tables"
REGIME_CSV = TABLES_DIR / "q11_regime_change.csv"
MONITOR_CSV = TABLES_DIR / "q12_monitoring.csv"
FIGURE_PNG = FIGURES_DIR / "q12_drift_monitoring.png"
RATIO_WINDOW = "6h"  # model / persistence comparison needs a longer window to be stable
DAY = pd.Timedelta("1D")
SECONDS_PER_DAY = 86_400
FIGURE_DPI = 150


def count_episodes(alerts: pd.Series) -> int:
    """Number of separate alert episodes (False -> True transitions)."""
    return int((alerts & ~alerts.shift(fill_value=False)).sum())


def score_periods(y: pd.Series, pred: pd.Series, change: pd.Timedelta) -> dict[str, float]:
    """MAE and RMSE before and after the change point."""
    row = {}
    for name, mask in (("pre", y.index < change), ("post", y.index >= change)):
        report = regression_report(y[mask], pred[mask])
        row.update({f"MAE {name}": report["MAE"], f"RMSE {name}": report["RMSE"]})
    return row


def daily_input_drift(reference: pd.Series, cpu: pd.Series) -> dict[str, float]:
    """KS distance between the training CPU and each day from day 5 on."""
    first, last = int(pd.Timedelta(CONFIG.train_end) / DAY), int(np.ceil(cpu.index.max() / DAY))
    return {
        f"day {d}-{d + 1}": input_drift(reference, cpu[(cpu.index >= d * DAY) & (cpu.index < (d + 1) * DAY)])
        for d in range(first, last)
    }


def plot_monitoring(
    cpu: dict[str, pd.Series],
    errors: dict[str, pd.Series],
    alerts: pd.Series,
    threshold: float,
    change: pd.Timedelta,
) -> None:
    """CPU before/after the surge (top) and the rolling-error indicator with alerts (bottom)."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    colors = {"no change": "tab:gray", "surge": "tab:red"}
    for name, series in cpu.items():
        top.plot(series.index.total_seconds() / SECONDS_PER_DAY, series, lw=0.5,
                 color=colors[name], label=f"CPU, {name}")
    for name, series in errors.items():
        bottom.plot(series.index.total_seconds() / SECONDS_PER_DAY, series, lw=1,
                    color=colors[name], label=f"rolling MAE ({CONFIG.monitor_window}), {name}")
    days = alerts.index.total_seconds() / SECONDS_PER_DAY
    bottom.fill_between(days, 0, 1, where=alerts.to_numpy(), color="tab:orange", alpha=0.3,
                        transform=bottom.get_xaxis_transform(), label="alert active")
    bottom.axhline(threshold, color="k", ls="--", lw=1, label=f"threshold = {threshold:.2f}")
    for ax in (top, bottom):
        ax.axvline(change / DAY, color="k", ls=":", lw=1)
        ax.legend(fontsize=7, loc="upper left")
    top.set(ylabel="CPU (%)", title="Test period: synthetic workload surge from day 7")
    bottom.set(xlabel="Days since start", ylabel="MAE (CPU points)")
    fig.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Fit the final model once, then evaluate and monitor it with and without the surge."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    change = pd.Timedelta(CONFIG.regime_change_start)
    df = load_machine(CONFIG)
    split = split_dataset(*build_dataset(CONFIG, df=df), CONFIG)
    model = build_ridge(CONFIG.ridge_alpha).fit(*split["train"])

    X_val, y_val = split["val"]
    val_error = rolling_error(y_val, pd.Series(model.predict(X_val), index=y_val.index),
                              CONFIG.monitor_window)
    threshold = alert_threshold(val_error, CONFIG.alert_n_sigma)
    logger.info("Validation rolling MAE: mean %.2f, std %.2f -> threshold %.2f",
                val_error.mean(), val_error.std(), threshold)

    scenarios = {
        "no change": df,
        "surge": inject_regime_change(df, CONFIG.regime_change_start, CONFIG.target,
                                      CONFIG.regime_change_factor),
    }
    train_cpu = df.loc[df.index < pd.Timedelta(CONFIG.train_end), CONFIG.target]
    regime_rows, monitor_rows, cpu, errors = [], [], {}, {}
    for name, data in scenarios.items():
        X_test, y_test = split_dataset(*build_dataset(CONFIG, df=data), CONFIG)["test"]
        ridge = pd.Series(model.predict(X_test), index=y_test.index)
        persistence = X_test[CONFIG.target]
        for model_name, pred in (("Ridge", ridge), ("Persistence", persistence)):
            regime_rows.append({"data": name, "model": model_name,
                                **score_periods(y_test, pred, change)})

        error = rolling_error(y_test, ridge, CONFIG.monitor_window)
        alerts = sustained_alerts(error, threshold, CONFIG.alert_min_duration)
        ratio = (rolling_error(y_test, ridge, RATIO_WINDOW)
                 / rolling_error(y_test, persistence, RATIO_WINDOW))
        after = alerts[alerts.index >= change]
        first_alert = after.idxmax() if after.any() else None
        monitor_rows.append({
            "data": name,
            "alert episodes before change": count_episodes(alerts[alerts.index < change]),
            "alert episodes after change": count_episodes(after),
            "first alert after change (min)": (first_alert - change) / pd.Timedelta("1min")
            if first_alert is not None else np.nan,
            "share of time in alert after change": float(after.mean()),
            f"Ridge/persistence MAE ratio ({RATIO_WINDOW}) pre": float(ratio[ratio.index < change].mean()),
            f"Ridge/persistence MAE ratio ({RATIO_WINDOW}) post": float(ratio[ratio.index >= change].mean()),
            **{f"KS CPU {k}": v for k, v in daily_input_drift(train_cpu, data[CONFIG.target]).items()},
        })
        cpu[name] = y_test
        errors[name] = error
        if name == "surge":
            surge_alerts = alerts

    TABLES_DIR.mkdir(exist_ok=True)
    regime = pd.DataFrame(regime_rows).round(3)
    monitor = pd.DataFrame(monitor_rows).set_index("data").T.round(3)
    regime.to_csv(REGIME_CSV, index=False)
    monitor.to_csv(MONITOR_CSV)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        logger.info("Q11 pre/post error (saved to %s):\n%s", REGIME_CSV.name, regime.to_string(index=False))
        logger.info("Q12 monitoring (saved to %s):\n%s", MONITOR_CSV.name, monitor)

    plot_monitoring(cpu, errors, surge_alerts, threshold, change)
    logger.info("Figure saved: %s", FIGURE_PNG.name)


if __name__ == "__main__":
    main()
