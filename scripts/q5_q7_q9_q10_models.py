#!/usr/bin/env python3
"""Tune and compare the forecasting models; save the Q9 table and the Q10 figures.

Hyperparameters are chosen on the validation period only; the test period is used once, at the
end. Every setting comes from ``server_load.config.CONFIG``.

Example:
    python scripts/q5_q7_q9_q10_models.py
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from server_load.config import CONFIG, FIGURES_DIR, PROJECT_ROOT
from server_load.dataset import Part, build_dataset, split_dataset
from server_load.metrics import regression_report
from server_load.models import build_gradient_boosting, build_ridge, persistence_forecast

logger = logging.getLogger(__name__)

TABLES_DIR = PROJECT_ROOT / "tables"
RESULTS_CSV = TABLES_DIR / "q9_results.csv"
SCATTER_PNG = FIGURES_DIR / "q10_scatter.png"
TIMELINE_PNG = FIGURES_DIR / "q10_pred_vs_true_time.png"

RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
GB_LEARNING_RATES = (0.03, 0.1)
GB_MAX_DEPTHS = (3, 6)
GB_MAX_ITER = 300
# The models minimise squared error, so RMSE is the matching selection criterion.
SELECTION_METRIC = "RMSE"
PERSISTENCE = "Persistence"
SECONDS_PER_DAY = 86_400
FIGURE_DPI = 150


def validation_score(model: Pipeline, train: Part, val: Part) -> float:
    """Fit on train and return the selection metric on validation."""
    model.fit(*train)
    return regression_report(val[1], model.predict(val[0]))[SELECTION_METRIC]


def tune_ridge(train: Part, val: Part) -> float:
    """Return the Ridge alpha with the lowest validation score (Q5)."""
    scores = {alpha: validation_score(build_ridge(alpha), train, val) for alpha in RIDGE_ALPHAS}
    for alpha, score in scores.items():
        logger.info("Ridge alpha=%-7g val %s=%.3f", alpha, SELECTION_METRIC, score)
    return min(scores, key=scores.get)


def tune_boosting(train: Part, val: Part, random_seed: int) -> dict[str, float]:
    """Return the HistGradientBoosting settings with the lowest validation score (Q7)."""
    grid = [
        {"learning_rate": lr, "max_depth": depth, "max_iter": GB_MAX_ITER}
        for lr in GB_LEARNING_RATES
        for depth in GB_MAX_DEPTHS
    ]
    scores = [
        validation_score(build_gradient_boosting(random_seed, **params), train, val)
        for params in grid
    ]
    for params, score in zip(grid, scores):
        logger.info("HistGB %s val %s=%.3f", params, SELECTION_METRIC, score)
    return grid[int(np.argmin(scores))]


def evaluate(
    models: dict[str, Pipeline | None], split: dict[str, Part]
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Fit every model on train and score it on validation and test (Q9).

    Args:
        models: Name -> unfitted pipeline; ``None`` means the persistence baseline.
        split: Output of ``split_dataset``.

    Returns:
        (results table, test predictions per model).
    """
    rows, test_predictions = {}, {}
    for name, model in models.items():
        if model is not None:
            model.fit(*split["train"])
        row = {}
        for part in ("val", "test"):
            X_part, y_part = split[part]
            if model is None:
                pred = persistence_forecast(X_part[CONFIG.target])
            else:
                pred = pd.Series(model.predict(X_part), index=y_part.index)
            row.update({f"{k} {part}": v for k, v in regression_report(y_part, pred).items()})
        test_predictions[name] = pred
        rows[name] = row
    return pd.DataFrame(rows).T, test_predictions


def plot_scatter(y_true: pd.Series, y_pred: pd.Series, model_name: str) -> None:
    """Save predicted-vs-true scatter with the identity line (Q10)."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=3, alpha=0.3)
    limits = [y_true.min(), y_true.max()]
    ax.plot(limits, limits, "k--", lw=1, label="perfect forecast")
    ax.set(xlabel="True CPU (%)", ylabel="Predicted CPU (%)", title=f"{model_name} - test set")
    ax.legend()
    fig.savefig(SCATTER_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_timeline(y_true: pd.Series, y_pred: pd.Series, model_name: str) -> None:
    """Save true and predicted CPU over the test period (Q10)."""
    days = y_true.index.total_seconds() / SECONDS_PER_DAY
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(days, y_true, lw=0.6, label="true")
    ax.plot(days, y_pred.reindex(y_true.index), lw=0.6, label=model_name)
    ax.set(xlabel="Days since start", ylabel="CPU (%)", title="Test period")
    ax.legend()
    fig.savefig(TIMELINE_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run tuning, comparison and plots end to end."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    X, y = build_dataset(CONFIG)
    logger.info("%d features: %s", X.shape[1], ", ".join(X.columns))
    split = split_dataset(X, y, CONFIG)
    logger.info("Rows train / val / test: %s", " / ".join(str(len(p[1])) for p in split.values()))

    best_alpha = tune_ridge(split["train"], split["val"])
    best_gb = tune_boosting(split["train"], split["val"], CONFIG.random_seed)
    models = {
        PERSISTENCE: None,
        f"Ridge (alpha={best_alpha:g})": build_ridge(best_alpha),
        "HistGB": build_gradient_boosting(CONFIG.random_seed, **best_gb),
    }
    results, test_predictions = evaluate(models, split)

    TABLES_DIR.mkdir(exist_ok=True)
    results.round(3).to_csv(RESULTS_CSV)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        logger.info("Results (saved to %s):\n%s", RESULTS_CSV.name, results.round(3))

    # Persistence is the reference, not a candidate: plot the best learned model.
    best = results.drop(PERSISTENCE)[f"{SELECTION_METRIC} val"].idxmin()
    logger.info("Best learned model on validation %s: %s", SELECTION_METRIC, best)
    y_test = split["test"][1]
    plot_scatter(y_test, test_predictions[best], best)
    plot_timeline(y_test, test_predictions[best], best)
    logger.info("Figures saved: %s, %s", SCATTER_PNG.name, TIMELINE_PNG.name)


if __name__ == "__main__":
    main()
