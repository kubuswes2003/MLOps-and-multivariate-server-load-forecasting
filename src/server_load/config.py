"""Single source of truth for every experiment setting (all questions; reproducibility)."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"


@dataclass(frozen=True)
class ProjectConfig:
    """Experiment configuration shared by both teammates.

    Change values here, never inline in notebooks, so every figure in the
    report can be regenerated from one place.
    """

    # Machine with the most recorded rows in the trace (chosen in scripts/q1_extract.py).
    machine_id: str = "m_3330"
    resample_rule: str = "1min"  # pandas offset alias; raw trace is every 10 s (Q1)
    target: str = "cpu"
    horizon_steps: int = 1  # one-step-ahead forecast (Q1)
    lags: tuple[int, ...] = (1, 5, 15, 30, 60)  # minutes; chosen on validation in q4_lags.py (Q4)
    # Model inputs (Q2). mem_gps / mkpi are excluded: they only exist from day 6 on.
    # net_in / net_out are cumulative counters, so their per-step change is used.
    lag_columns: tuple[str, ...] = ("cpu", "mem", "disk", "net_in_diff", "net_out_diff")
    calendar_columns: tuple[str, ...] = ("hour_sin", "hour_cos")
    # Chronological split boundaries, as offsets from the trace start (Q6).
    train_end: str = "5D"
    val_end: str = "6.5D"  # Carolina, Q6: validation days 5.0-6.5, test 6.5-8
    random_seed: int = 42
    data_dir: Path = field(default=DATA_DIR)

    @property
    def machine_csv(self) -> Path:
        """Path of the per-machine CSV (committed in data/, rebuildable from the archive)."""
        return self.data_dir / f"{self.machine_id}.csv"


CONFIG = ProjectConfig()
