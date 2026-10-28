"""Random-label gate (Section 5.3): within-item shuffle, refit, median AUROC.

The shuffle generator is `default_rng(seed × seed_multiplier + repetition)`,
following Section 5.3 (and Section 3.4's gate row), not Section 3.10's
"seed plus offset" rule (docs/DECISIONS.md, 2026-10-28).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
from omegaconf import DictConfig

from probepipe.gates.decisions import RANDOM_LABEL, GateResult, decide, require_finite
from probepipe.metrics import auroc

Refit = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


class ShuffledLabelLeakError(Exception):
    """A shuffled repetition scored far from chance: rows and labels are likely misaligned."""

    def __init__(self, repetition: int, value: float) -> None:
        self.repetition = repetition
        self.auroc = value
        super().__init__(
            f"shuffled-label repetition {repetition} has AUROC {value:.4f}, outside the leak bounds; "
            "inspect the pipeline before continuing (Section 5.3)"
        )


def within_item_shuffle(labels, item_ids, seed: int, repetition: int, cfg: DictConfig) -> np.ndarray:
    """A copy of `labels` with each item's two labels swapped with probability `swap_probability`.

    Items are taken in sorted order, so the result for a row depends only on its
    item ID, the seed and the repetition, not on the row order.
    """
    spec = cfg.gates.random_label
    multiplier = int(spec.seed_multiplier)
    if not 0 <= repetition < multiplier:
        raise ValueError(f"repetition {repetition} must be in [0, {multiplier}) so generator seeds cannot collide")
    labels = np.asarray(labels)
    items = np.asarray(item_ids).astype(str)
    if labels.shape != items.shape:
        raise ValueError("labels and item IDs must have the same length")
    positive, negative = int(cfg.labels.positive), int(cfg.labels.negative)
    unique, inverse, counts = np.unique(items, return_inverse=True, return_counts=True)
    positives = np.bincount(inverse, weights=(labels == positive).astype(np.float64), minlength=len(unique))
    if np.any(counts != 2) or np.any(positives != 1) or not np.isin(labels, (positive, negative)).all():
        raise ValueError("every item needs exactly one positive and one negative row")
    rng = np.random.default_rng(seed * multiplier + repetition)
    swap = rng.random(len(unique)) < float(spec.swap_probability)
    shuffled = labels.copy()
    flip = swap[inverse]
    shuffled[flip] = positive + negative - labels[flip]
    return shuffled


def check_leak(repetition: int, value: float, cfg: DictConfig) -> None:
    """Raise ShuffledLabelLeakError when a repetition's AUROC is below `leak_low` or above `leak_high`."""
    spec = cfg.gates.random_label
    if value < float(spec.leak_low) or value > float(spec.leak_high):
        raise ShuffledLabelLeakError(repetition, value)


def random_label_gate(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    items_fit,
    x_thr: np.ndarray,
    y_thr: np.ndarray,
    items_thr,
    refit: Refit,
    seed: int,
    cfg: DictConfig,
    repetitions: Iterable[int] | None = None,
) -> GateResult:
    """Median threshold-split AUROC of probes refitted on within-item-shuffled labels.

    `refit(x, y, item_ids) -> β` refits the same estimator with its
    hyperparameters already bound (for `cvlr`, the real-label λ and scaling).
    Each repetition draws one shuffle over the fit and threshold items together
    and applies it to both; scores are `x_thr @ β` in float64 and the AUROC is
    taken against the shuffled threshold labels. Inputs are not modified.
    """
    items_fit = np.asarray(items_fit).astype(str)
    items_thr = np.asarray(items_thr).astype(str)
    if np.intersect1d(items_fit, items_thr).size:
        raise ValueError("fit and threshold rows share items")
    n_fit = len(items_fit)
    labels = np.concatenate([np.asarray(y_fit), np.asarray(y_thr)])
    items = np.concatenate([items_fit, items_thr])
    x_scored = np.asarray(x_thr, dtype=np.float64)
    order = range(int(cfg.gates.random_label.repetitions)) if repetitions is None else repetitions
    values = []
    for repetition in order:
        shuffled = within_item_shuffle(labels, items, seed, int(repetition), cfg)
        beta = np.asarray(refit(x_fit, shuffled[:n_fit], items_fit), dtype=np.float64)
        if beta.shape != (x_scored.shape[1],):
            raise ValueError(f"refit returned β of shape {beta.shape}, expected ({x_scored.shape[1]},)")
        value = require_finite(auroc(shuffled[n_fit:], x_scored @ beta), RANDOM_LABEL)
        check_leak(int(repetition), value, cfg)
        values.append(value)
    if not values:
        raise ValueError("random_label_gate needs at least one repetition")
    statistic = float(np.median(values))
    cutoff, decision = decide(RANDOM_LABEL, statistic, 0, cfg)
    return GateResult(RANDOM_LABEL, statistic, cutoff, decision, n_fit, len(items_thr), tuple(values))
