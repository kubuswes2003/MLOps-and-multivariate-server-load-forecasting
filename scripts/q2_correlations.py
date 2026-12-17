#!/usr/bin/env python3
"""Q2: correlation of each model input at time t with CPU at t+1 (1-min data, whole trace).

These are the values of the rho column in the report's Q2 table.

Example:
    python scripts/q2_correlations.py
"""

import logging

import pandas as pd

from server_load.config import CONFIG, PROJECT_ROOT
from server_load.data import load_machine

logger = logging.getLogger(__name__)

TABLE_CSV = PROJECT_ROOT / "tables" / "q2_correlations.csv"


def main() -> None:
    """Compute and save corr(input_t, cpu_{t+1}) for every model input."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = load_machine(CONFIG)
    cpu_next = df[CONFIG.target].shift(-CONFIG.horizon_steps)
    inputs = [*CONFIG.lag_columns, *CONFIG.calendar_columns]
    table = pd.Series(
        {col: df[col].corr(cpu_next) for col in inputs}, name="corr_with_cpu_next"
    ).round(3)
    TABLE_CSV.parent.mkdir(exist_ok=True)
    table.to_csv(TABLE_CSV, index_label="variable")
    logger.info("Correlation with CPU one minute later (saved to %s):\n%s", TABLE_CSV.name, table)


if __name__ == "__main__":
    main()
