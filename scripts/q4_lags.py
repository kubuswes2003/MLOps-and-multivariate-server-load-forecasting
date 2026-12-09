#!/usr/bin/env python3
"""Effect of the lag window on train and validation error (Q4, bias-variance trade-off).

Every lag set is evaluated on the same rows and the same chronological split; only the lags
change. The test period is not used.

Example:
    python scripts/q4_lags.py
"""

import logging

import pandas as pd

from server_load.config import CONFIG, PROJECT_ROOT
from server_load.data import load_machine
from server_load.dataset import build_dataset, split_dataset
from server_load.metrics import regression_report
from server_load.models import build_gradient_boosting, build_ridge, persistence_forecast

logger = logging.getLogger(__name__)

RESULTS_CSV = PROJECT_ROOT / "tables" / "q4_lags.csv"

LAG_SETS: dict[str, tuple[int, ...]] = {
    "none": (),
    "1": (1,),
    "1, 5": (1, 5),
    "1, 5, 15": (1, 5, 15),
    "1, 5, 15, 30, 60": (1, 5, 15, 30, 60),
    "1-15 (every min)": tuple(range(1, 16)),
    "1-60 (every min)": tuple(range(1, 61)),
}
# alpha barely matters here (see Q5); boosting settings are the ones selected in Q7.
RIDGE_ALPHA = 1.0
GB_PARAMS = {"learning_rate": 0.03, "max_depth": 3, "max_iter": 300}


def rmse(model, X: pd.DataFrame, y: pd.Series) -> float:
    """RMSE of an already fitted model."""
    return regression_report(y, model.predict(X))["RMSE"]


def evaluate_lags(df: pd.DataFrame, lags: tuple[int, ...]) -> dict[str, float]:
    """Train Ridge and boosting with one lag set; return train and validation RMSE."""
    X, y = build_dataset(CONFIG, lags=lags, df=df)
    split = split_dataset(X, y, CONFIG)
    (X_tr, y_tr), (X_va, y_va) = split["train"], split["val"]
    row: dict[str, float] = {"features": X.shape[1]}
    models = {
        "Ridge": build_ridge(RIDGE_ALPHA),
        "HistGB": build_gradient_boosting(CONFIG.random_seed, **GB_PARAMS),
    }
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        row[f"{name} train RMSE"] = rmse(model, X_tr, y_tr)
        row[f"{name} val RMSE"] = rmse(model, X_va, y_va)
    return row


def main() -> None:
    """Compare all lag sets and save the table."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = load_machine(CONFIG)
    results = pd.DataFrame({name: evaluate_lags(df, lags) for name, lags in LAG_SETS.items()}).T
    results["features"] = results["features"].astype(int)

    X, y = build_dataset(CONFIG, df=df)
    X_va, y_va = split_dataset(X, y, CONFIG)["val"]
    baseline = regression_report(y_va, persistence_forecast(X_va[CONFIG.target]))["RMSE"]

    RESULTS_CSV.parent.mkdir(exist_ok=True)
    results.round(3).to_csv(RESULTS_CSV, index_label="lags (min)")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        logger.info("Persistence val RMSE = %.3f\n%s", baseline, results.round(3))
    logger.info("Saved %s", RESULTS_CSV.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
