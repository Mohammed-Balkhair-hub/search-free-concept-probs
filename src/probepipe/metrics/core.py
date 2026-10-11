"""The metrics of Section 3.7, each computed in exactly one place.

Labels are 0 or 1 (1 = positive, the concept to flag). Scores are cast to
float64. A row is predicted positive only when its score is strictly greater
than the threshold, so a row exactly at theta counts as negative. A NaN
threshold (a rule that is undefined for the objective, Section 3.6) gives a
NaN metric.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve as _sklearn_roc_curve


def _labels_and_scores(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape:
        raise ValueError(f"labels and scores must be 1-D and equal length: {y.shape}, {s.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    return y, s


def _require_both_classes(y: np.ndarray) -> None:
    if not (y == 1).any() or not (y == 0).any():
        raise ValueError("both classes must be present")


def _rate_above(scores: np.ndarray, theta: float) -> float:
    if scores.size == 0:
        raise ValueError("no rows of the required class")
    if np.isnan(theta):
        return float("nan")
    return float(np.mean(scores > theta))


def auroc(labels, scores) -> float:
    """P(s_p > s_n) + 1/2 P(s_p = s_n) over all positive-negative pairs."""
    y, s = _labels_and_scores(labels, scores)
    _require_both_classes(y)
    return float(roc_auc_score(y, s))


def roc_curve(labels, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every operating point as (fpr, tpr, thresholds), for figures.

    Intermediate points are kept, so the length is the number of distinct
    scores plus one (the leading point at threshold +inf).
    """
    y, s = _labels_and_scores(labels, scores)
    _require_both_classes(y)
    fpr, tpr, thresholds = _sklearn_roc_curve(y, s, drop_intermediate=False)
    return fpr, tpr, thresholds


def recall_at_target(labels, scores, theta: float) -> float:
    """Share of positives with score > theta; theta from a target_fpr rule."""
    y, s = _labels_and_scores(labels, scores)
    return _rate_above(s[y == 1], theta)


def achieved_fpr(labels, scores, theta: float) -> float:
    """Share of negatives with score > theta, on the evaluation split."""
    y, s = _labels_and_scores(labels, scores)
    return _rate_above(s[y == 0], theta)


def balanced_acc(labels, scores, theta: float) -> float:
    """Mean of recall and specificity at theta from a balanced rule."""
    y, s = _labels_and_scores(labels, scores)
    _require_both_classes(y)
    recall = _rate_above(s[y == 1], theta)
    specificity = 1 - _rate_above(s[y == 0], theta)
    return 0.5 * (recall + specificity)


def thr_negatives(threshold_split_labels) -> int:
    """Number of negative rows in the split the threshold was set on."""
    y = np.asarray(threshold_split_labels)
    if y.ndim != 1:
        raise ValueError(f"labels must be 1-D: {y.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    return int(np.sum(y == 0))


def is_certifiable(n_thr_negatives: int, min_thr_negatives: int) -> bool:
    """True when the threshold split has enough negatives (Section 3.4).

    Pass `splits.certifiable_thr_negatives` from the config as the minimum.
    """
    return n_thr_negatives >= min_thr_negatives


def auroc_shuffled(shuffled_aurocs: Sequence[float]) -> float:
    """Median AUROC over the shuffled-label repetitions."""
    values = np.asarray(shuffled_aurocs, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("need a non-empty 1-D list of shuffled AUROCs")
    if not np.isfinite(values).all():
        raise ValueError("shuffled AUROCs must be finite")
    return float(np.median(values))


def selectivity(real_auroc: float, shuffled_aurocs: Sequence[float]) -> float:
    """Real-label AUROC minus the median shuffled-label AUROC."""
    return float(real_auroc) - auroc_shuffled(shuffled_aurocs)
