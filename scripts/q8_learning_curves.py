#!/usr/bin/env python3
"""Q8: learning curves of the iterative model (gradient boosting, one tree per iteration).

The boosting model is trained for many iterations without early stopping; after every
iteration we measure the RMSE on the training and on the validation period. Two settings are
shown: the one selected in Q7 (slow, shallow trees) and a fast, deep one that overfits.

Example:
    python scripts/q8_learning_curves.py
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from server_load.config import CONFIG, FIGURES_DIR, PROJECT_ROOT
from server_load.dataset import Part, build_dataset, split_dataset
from server_load.models import build_gradient_boosting

logger = logging.getLogger(__name__)

FIGURE_PNG = FIGURES_DIR / "q8_learning_curves.png"
TABLE_CSV = PROJECT_ROOT / "tables" / "q8_learning_curves.csv"
MAX_ITER = 1000
# Selected setting from Q7, and the overfitting setting of the Q7 grid.
SETTINGS = {
    "selected (lr 0.03, depth 3)": {"learning_rate": 0.03, "max_depth": 3},
    "deep (lr 0.1, depth 6)": {"learning_rate": 0.1, "max_depth": 6},
}
FIGURE_DPI = 150


def staged_rmse(model, part: Part) -> np.ndarray:
    """RMSE after each boosting iteration on one part of the data."""
    X, y = part
    return np.array([np.sqrt(np.mean((y - pred) ** 2)) for pred in model.staged_predict(X)])


def learning_curve(params: dict[str, float], train: Part, val: Part) -> pd.DataFrame:
    """Train one boosting model and return train / validation RMSE per iteration."""
    pipeline = build_gradient_boosting(
        CONFIG.random_seed, max_iter=MAX_ITER, early_stopping=False, **params
    )
    pipeline.fit(*train)
    model = pipeline.named_steps["gbm"]
    return pd.DataFrame(
        {"train": staged_rmse(model, train), "val": staged_rmse(model, val)},
        index=pd.RangeIndex(1, MAX_ITER + 1, name="iteration"),
    )


def main() -> None:
    """Compute, summarise and plot the learning curves."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    split = split_dataset(*build_dataset(CONFIG), CONFIG)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    rows = []
    for (name, params), color in zip(SETTINGS.items(), ("tab:blue", "tab:red")):
        curve = learning_curve(params, split["train"], split["val"])
        best = int(curve["val"].idxmin())
        for it in (10, best, 300, MAX_ITER):
            rows.append({"setting": name, "iteration": it, **curve.loc[it].round(3).to_dict()})
        logger.info("%s: best validation RMSE %.3f at iteration %d", name, curve["val"].min(), best)
        ax.plot(curve.index, curve["train"], color=color, ls="--", lw=1, label=f"{name} - train")
        ax.plot(curve.index, curve["val"], color=color, lw=1.4, label=f"{name} - validation")
        ax.axvline(best, color=color, ls=":", lw=0.8)

    table = pd.DataFrame(rows)
    TABLE_CSV.parent.mkdir(exist_ok=True)
    table.to_csv(TABLE_CSV, index=False)
    logger.info("Learning-curve summary (saved to %s):\n%s", TABLE_CSV.name, table.to_string(index=False))

    ax.set(xscale="log", ylim=(0, 10), xlabel="Boosting iteration (number of trees, log scale)",
           ylabel="RMSE (CPU points)", title="Gradient boosting learning curves")
    ax.legend(fontsize=7, loc="lower left")
    fig.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure saved: %s", FIGURE_PNG.name)


if __name__ == "__main__":
    main()
