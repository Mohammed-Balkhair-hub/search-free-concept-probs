"""Signal gate (Section 5.1): the fitted probe's real-label AUROC on the threshold split."""

from __future__ import annotations

import numpy as np
from omegaconf import DictConfig

from probepipe.gates.decisions import SIGNAL, GateResult, decide
from probepipe.metrics import auroc


def signal_gate(scores_thr, y_thr, cfg: DictConfig, n_fit_rows: int | None = None) -> GateResult:
    """AUROC of the threshold-split scores against the real labels; reject below `reject_below`."""
    scores = np.asarray(scores_thr, dtype=np.float64)
    statistic = float(auroc(np.asarray(y_thr), scores))
    cutoff, decision = decide(SIGNAL, statistic, 0, cfg)
    return GateResult(SIGNAL, statistic, cutoff, decision, n_fit_rows, int(len(scores)))
