"""Gate decisions from a statistic and a cut-off point (Sections 5.1–5.4).

`decide` is the only place a decision is made: the gates call it with
`sweep_point = 0` and the sweep calls it with 1 … k, so a stored statistic
always reproduces its decision. The sweep_point numbering is in
`docs/SCHEMAS.md` (2.4.6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from omegaconf import DictConfig

SIGNAL = "signal"
SURFACE = "surface"
RANDOM_LABEL = "random_label"
PASS = "pass"
WARN = "warn"
REJECT = "reject"
CHANCE_AUROC = 0.5


@dataclass(frozen=True)
class GateResult:
    """What a gate saw and decided, at the canonical cut-off."""

    gate: str
    statistic: float
    cutoff: float
    decision: str
    n_fit_rows: int | None
    n_thr_rows: int
    shuffled_aurocs: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        require_finite(self.statistic, self.gate)


def require_finite(statistic: float, gate: str) -> float:
    """A gate statistic must be a finite number; NaN or infinity raises ValueError."""
    value = float(statistic)
    if not math.isfinite(value):
        raise ValueError(f"{gate}: statistic {statistic!r} is not finite")
    return value


def n_sweep_points(gate: str, cfg: DictConfig) -> int:
    """How many sweep points (1 … k) a gate has."""
    gates = cfg.gates
    if gate == SIGNAL:
        return len(gates.signal.sweep)
    if gate == SURFACE:
        return len(gates.surface.sweep_reject) + len(gates.surface.sweep_warn)
    if gate == RANDOM_LABEL:
        return len(gates.random_label.sweep_delta)
    raise ValueError(f"unknown gate {gate}")


def surface_cutoffs(sweep_point: int, cfg: DictConfig) -> tuple[float, float]:
    """(warn, reject) cut-offs of the surface gate at a sweep point."""
    surface = cfg.gates.surface
    warn, reject = float(surface.warn_at), float(surface.reject_at)
    n_reject = len(surface.sweep_reject)
    if sweep_point == 0:
        return warn, reject
    if 1 <= sweep_point <= n_reject:
        return warn, float(surface.sweep_reject[sweep_point - 1])
    if n_reject < sweep_point <= n_sweep_points(SURFACE, cfg):
        return float(surface.sweep_warn[sweep_point - n_reject - 1]), reject
    raise ValueError(f"surface has no sweep point {sweep_point}")


def random_label_cutoff(sweep_point: int, cfg: DictConfig) -> float:
    """0.5 + δ, with δ canonical at point 0 and from `sweep_delta` at 1 … k."""
    spec = cfg.gates.random_label
    if sweep_point == 0:
        delta = float(spec.delta)
    elif 1 <= sweep_point <= len(spec.sweep_delta):
        delta = float(spec.sweep_delta[sweep_point - 1])
    else:
        raise ValueError(f"random_label has no sweep point {sweep_point}")
    return CHANCE_AUROC + delta


def signal_cutoff(sweep_point: int, cfg: DictConfig) -> float:
    """`reject_below` at point 0, `sweep[k - 1]` at point k."""
    spec = cfg.gates.signal
    if sweep_point == 0:
        return float(spec.reject_below)
    if 1 <= sweep_point <= len(spec.sweep):
        return float(spec.sweep[sweep_point - 1])
    raise ValueError(f"signal has no sweep point {sweep_point}")


def decide(gate: str, statistic: float, sweep_point: int, cfg: DictConfig) -> tuple[float, str]:
    """(cutoff column value, decision) for a statistic at a sweep point.

    signal: reject if statistic < cut-off, else pass.
    surface: pass if < warn; warn if warn ≤ statistic < reject; reject if ≥ reject.
    random_label: pass if median ≤ 0.5 + δ, reject if above.
    """
    value = require_finite(statistic, gate)
    if gate == SIGNAL:
        cutoff = signal_cutoff(sweep_point, cfg)
        return cutoff, REJECT if value < cutoff else PASS
    if gate == SURFACE:
        warn, reject = surface_cutoffs(sweep_point, cfg)
        if value >= reject:
            return reject, REJECT
        return reject, WARN if value >= warn else PASS
    if gate == RANDOM_LABEL:
        cutoff = random_label_cutoff(sweep_point, cfg)
        return cutoff, PASS if value <= cutoff else REJECT
    raise ValueError(f"unknown gate {gate}")
