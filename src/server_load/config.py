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
    # Whole days, so every set holds complete daily cycles (Q6): train 0-5, val 5-6, test 6-8.
    val_end: str = "6D"
    # Final model: Ridge with the alpha selected on validation in q5_q7_q9_q10_models.py (Q5),
    # monitored after a synthetic workload surge (Q11-Q12).
    ridge_alpha: float = 0.01
    regime_change_start: str = "7D"  # middle of the test period
    regime_change_factor: float = 1.5  # CPU load x1.5, clipped at 100 %
    monitor_window: str = "1h"  # rolling-error window (Q12)
    alert_n_sigma: float = 3.0  # threshold = mean + 3 std of the validation rolling error
    alert_min_duration: str = "30min"  # an alert must last this long before acting (Q13)
    random_seed: int = 42
    data_dir: Path = field(default=DATA_DIR)

    @property
    def machine_csv(self) -> Path:
        """Path of the per-machine CSV (committed in data/, rebuildable from the archive)."""
        return self.data_dir / f"{self.machine_id}.csv"


CONFIG = ProjectConfig()
