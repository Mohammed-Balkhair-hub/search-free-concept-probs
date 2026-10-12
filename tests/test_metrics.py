"""Metric functions of Section 3.7 (Task T07)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from probepipe.config.loader import load_config
from probepipe.metrics import (
    achieved_fpr,
    auroc,
    auroc_shuffled,
    balanced_acc,
    is_certifiable,
    recall_at_target,
    roc_curve,
    selectivity,
    thr_negatives,
)

ATOL = load_config().metrics.test_atol_float64

# Six rows, one positive-negative tie at 0.6.
LABELS = [1, 1, 1, 0, 0, 0]
SCORES = [0.9, 0.6, 0.4, 0.6, 0.3, 0.1]


def test_auroc_matches_hand_count_with_one_tie() -> None:
    # Pairs (p, n), 9 in total:
    #   p = 0.9 beats 0.6, 0.3, 0.1          -> 3
    #   p = 0.6 ties 0.6, beats 0.3, 0.1     -> 0.5 + 2 = 2.5
    #   p = 0.4 loses to 0.6, beats 0.3, 0.1 -> 2
    # AUROC = 7.5 / 9 = 5 / 6
    assert auroc(LABELS, SCORES) == pytest.approx(5 / 6, abs=ATOL)


def test_auroc_extremes() -> None:
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == pytest.approx(1.0, abs=ATOL)
    assert auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5, abs=ATOL)


def test_auroc_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        auroc([1, 1, 1], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        auroc([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        auroc([0, 1], [0.1, float("nan")])
    with pytest.raises(ValueError):
        auroc([0, 1, 1], [0.1, 0.2])


def test_auroc_matches_pair_count_on_random_ties() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 500)
    scores = np.round(rng.normal(size=500), 1)
    pos = scores[labels == 1][:, None]
    neg = scores[labels == 0][None, :]
    expected = (pos > neg).mean() + 0.5 * (pos == neg).mean()
    assert auroc(labels, scores) == pytest.approx(expected, abs=ATOL)
    fpr, _, _ = roc_curve(labels, scores)
    assert len(fpr) == len(np.unique(scores)) + 1


def test_roc_curve_keeps_every_operating_point() -> None:
    fpr, tpr, thresholds = roc_curve(LABELS, SCORES)
    n_distinct = len(set(SCORES))
    assert n_distinct == 5
    assert len(fpr) == len(tpr) == len(thresholds) == n_distinct + 1
    assert np.isinf(thresholds[0])
    assert (fpr[0], tpr[0]) == (0.0, 0.0)
    assert (fpr[-1], tpr[-1]) == (1.0, 1.0)


def test_value_at_theta_counts_as_negative() -> None:
    labels = [0, 0, 0, 0, 1, 1]
    scores = [0.2, 0.5, 0.7, 0.9, 0.5, 0.8]
    theta = 0.5
    # Negatives above 0.5: 0.7 and 0.9; the negative at 0.5 is not counted.
    assert achieved_fpr(labels, scores, theta) == pytest.approx(2 / 4, abs=ATOL)
    # Positives above 0.5: only 0.8; the positive at 0.5 is predicted negative.
    assert recall_at_target(labels, scores, theta) == pytest.approx(1 / 2, abs=ATOL)


def test_balanced_acc() -> None:
    labels = [0, 0, 0, 0, 1, 1]
    scores = [0.2, 0.5, 0.7, 0.9, 0.5, 0.8]
    # recall 1/2, specificity 2/4
    assert balanced_acc(labels, scores, 0.5) == pytest.approx(0.5, abs=ATOL)
    assert balanced_acc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], 0.25) == pytest.approx(1.0, abs=ATOL)


def test_nan_threshold_gives_nan() -> None:
    nan = float("nan")
    assert math.isnan(recall_at_target(LABELS, SCORES, nan))
    assert math.isnan(achieved_fpr(LABELS, SCORES, nan))
    assert math.isnan(balanced_acc(LABELS, SCORES, nan))


def test_thr_negatives_and_certifiable() -> None:
    cfg = load_config()
    minimum = cfg.splits.certifiable_thr_negatives
    labels = [0] * minimum + [1] * minimum
    assert thr_negatives(labels) == minimum
    assert is_certifiable(thr_negatives(labels), minimum)
    assert not is_certifiable(thr_negatives(labels[1:]), minimum)
    with pytest.raises(ValueError):
        thr_negatives([[0, 1], [0, 0]])


def test_shuffled_median_and_selectivity() -> None:
    shuffled = [0.52, 0.47, 0.55, 0.49, 0.50]
    assert auroc_shuffled(shuffled) == pytest.approx(0.50, abs=ATOL)
    assert selectivity(0.91, shuffled) == pytest.approx(0.41, abs=ATOL)
    with pytest.raises(ValueError):
        auroc_shuffled([])
