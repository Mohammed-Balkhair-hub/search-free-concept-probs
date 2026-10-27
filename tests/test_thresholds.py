"""Task T06: the threshold rules of Section 3.6 under both objectives.

Tests (a) to (e) are the acceptance tests of the task card; the rest pin the
fallbacks, the rule order and the input checks. All data are synthetic.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest
from scipy.stats import norm

from probepipe.config.loader import load_config
from probepipe.metrics import achieved_fpr, balanced_acc
from probepipe.thresholds import (
    BALANCED,
    TARGET_FPR,
    ThresholdError,
    all_thresholds,
    rule_order,
    set_threshold,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _two_gaussians(rng, n_per_class: int, separation: float):
    """Positives from N(+separation/2, 1), negatives from N(−separation/2, 1)."""
    scores = np.concatenate(
        [rng.normal(separation / 2, 1, n_per_class), rng.normal(-separation / 2, 1, n_per_class)]
    )
    labels = np.array([1] * n_per_class + [0] * n_per_class)
    return scores, labels


def test_a_target_fpr_rules_hit_the_target_on_a_fresh_sample(cfg) -> None:
    rng = np.random.default_rng(0)
    scores, labels = _two_gaussians(rng, 10_000, 4.0)
    fresh_scores, fresh_labels = _two_gaussians(rng, 10_000, 4.0)
    target = float(cfg.thresholds.target_fpr)
    for rule in ("gauss", "pct"):
        theta = set_threshold(rule, TARGET_FPR, scores, labels, cfg)
        fpr = achieved_fpr(fresh_labels, fresh_scores, theta)
        assert abs(fpr - target) <= 0.005, (rule, fpr)


def test_b_balanced_rules_agree_in_balanced_accuracy(cfg) -> None:
    scores, labels = _two_gaussians(np.random.default_rng(1), 10_000, 2.0)
    theta = all_thresholds(scores, labels, BALANCED, cfg)
    accuracies = [balanced_acc(labels, scores, value) for value in theta]
    assert np.all(np.isfinite(theta))
    assert max(accuracies) - min(accuracies) <= 0.01, dict(zip(rule_order(cfg), accuracies))


def test_c_pct_with_150_negatives_cuts_between_the_3rd_and_4th_highest(cfg) -> None:
    # Negatives 0, 1, ..., 149. numpy's linear quantile at 0.98 sits at sorted
    # position 149 × 0.98 = 146.02, so θ = 146 + 0.02 × (147 − 146) = 146.02:
    # between the 4th-highest (146) and the 3rd-highest (147) negative. With
    # the strict s > θ rule, exactly the top 3 negatives (147, 148, 149) are
    # flagged, a false-positive rate of 3 / 150 = 0.02.
    negatives = np.arange(150, dtype=np.float64)
    scores = np.concatenate([negatives, [500.0, 600.0]])
    labels = np.array([0] * 150 + [1, 1])
    theta = set_threshold("pct", TARGET_FPR, scores, labels, cfg)
    assert theta == pytest.approx(146.02, abs=1e-9)
    assert achieved_fpr(labels, scores, theta) == pytest.approx(0.02)


def test_d_pct_target_is_invariant_to_a_monotone_transform(cfg) -> None:
    scores, labels = _two_gaussians(np.random.default_rng(2), 500, 1.5)
    theta = set_threshold("pct", TARGET_FPR, scores, labels, cfg)
    theta_exp = set_threshold("pct", TARGET_FPR, np.exp(scores), labels, cfg)
    assert np.array_equal(scores > theta, np.exp(scores) > theta_exp)


def test_e_platt_and_iso_are_nan_under_target_fpr(cfg) -> None:
    scores, labels = _two_gaussians(np.random.default_rng(3), 200, 2.0)
    for rule in ("platt", "iso"):
        assert math.isnan(set_threshold(rule, TARGET_FPR, scores, labels, cfg))
    theta = all_thresholds(scores, labels, TARGET_FPR, cfg)
    order = rule_order(cfg)
    assert np.isnan(theta[order.index("platt")]) and np.isnan(theta[order.index("iso")])
    assert np.isfinite(theta[order.index("gauss")]) and np.isfinite(theta[order.index("pct")])


def test_all_thresholds_follows_the_fixed_rule_order(cfg) -> None:
    scores, labels = _two_gaussians(np.random.default_rng(4), 300, 2.0)
    assert rule_order(cfg) == ["gauss", "pct", "platt", "iso"]
    for objective in (TARGET_FPR, BALANCED):
        theta = all_thresholds(scores, labels, objective, cfg)
        assert theta.shape == (4,) and theta.dtype == np.float64
        expected = [set_threshold(rule, objective, scores, labels, cfg) for rule in rule_order(cfg)]
        np.testing.assert_array_equal(theta, expected)


def test_gauss_target_matches_the_closed_form(cfg) -> None:
    scores, labels = _two_gaussians(np.random.default_rng(5), 400, 2.0)
    negatives = scores[labels == 0]
    alpha = float(cfg.thresholds.target_fpr)
    expected = negatives.mean() + negatives.std() * norm.ppf(1 - alpha)
    assert set_threshold("gauss", TARGET_FPR, scores, labels, cfg) == pytest.approx(expected)


def test_gauss_balanced_finds_the_equal_density_point(cfg) -> None:
    rng = np.random.default_rng(6)
    scores = np.concatenate([rng.normal(3, 2, 2000), rng.normal(0, 1, 2000)])
    labels = np.array([1] * 2000 + [0] * 2000)
    theta = set_threshold("gauss", BALANCED, scores, labels, cfg)
    pos, neg = scores[labels == 1], scores[labels == 0]
    assert neg.mean() < theta < pos.mean()
    assert norm.logpdf(theta, pos.mean(), pos.std()) == pytest.approx(
        norm.logpdf(theta, neg.mean(), neg.std())
    )


def test_gauss_balanced_with_equal_spreads_is_the_midpoint(cfg) -> None:
    scores = np.array([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert set_threshold("gauss", BALANCED, scores, labels, cfg) == pytest.approx(3.0)


def test_gauss_balanced_falls_back_to_the_midpoint(cfg, caplog) -> None:
    # Narrow positives (mean 0.5, sd 0.82) sit inside wide negatives (mean 0,
    # sd 8.2), so the positive density is higher at both class means and the
    # densities do not cross between them.
    scores = np.array([-10.0, 0.0, 10.0, -0.5, 0.5, 1.5])
    labels = np.array([0, 0, 0, 1, 1, 1])
    with caplog.at_level(logging.WARNING, logger="probepipe.thresholds.rules"):
        theta = set_threshold("gauss", BALANCED, scores, labels, cfg)
    assert theta == pytest.approx(0.5 * (scores[labels == 1].mean() + scores[labels == 0].mean()))
    assert "midpoint" in caplog.text


def test_pct_balanced_is_the_midpoint_of_the_medians(cfg) -> None:
    scores = np.array([0.0, 1.0, 10.0, 4.0, 5.0, 100.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert set_threshold("pct", BALANCED, scores, labels, cfg) == pytest.approx(3.0)


def test_platt_balanced_does_not_depend_on_the_score_scale(cfg) -> None:
    scores, labels = _two_gaussians(np.random.default_rng(7), 500, 1.0)
    theta = set_threshold("platt", BALANCED, scores, labels, cfg)
    scaled = set_threshold("platt", BALANCED, 1000 * scores + 7, labels, cfg)
    assert scaled == pytest.approx(1000 * theta + 7, rel=1e-4)


def test_platt_balanced_on_equal_overlapping_classes_is_near_zero(cfg) -> None:
    scores, labels = _two_gaussians(np.random.default_rng(8), 10_000, 1.0)
    theta = set_threshold("platt", BALANCED, scores, labels, cfg)
    assert abs(theta) < 0.05


def test_iso_balanced_is_the_smallest_score_reaching_one_half(cfg) -> None:
    scores = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    labels = np.array([0, 0, 1, 0, 1, 1])
    # The isotonic fit pools (2, 3) to 0.5, so 2 is the smallest score at 0.5.
    assert set_threshold("iso", BALANCED, scores, labels, cfg) == pytest.approx(2.0)


def test_iso_balanced_falls_back_to_the_maximum_score(cfg, caplog) -> None:
    scores = np.array([0.0, 1.0, 2.0, 3.0])
    labels = np.array([1, 0, 0, 0])
    with caplog.at_level(logging.WARNING, logger="probepipe.thresholds.rules"):
        theta = set_threshold("iso", BALANCED, scores, labels, cfg)
    assert theta == 3.0
    assert "maximum score" in caplog.text


def test_constant_scores_never_raise(cfg) -> None:
    scores = np.zeros(6)
    labels = np.array([0, 0, 0, 1, 1, 1])
    theta = all_thresholds(scores, labels, BALANCED, cfg)
    order = rule_order(cfg)
    assert theta[order.index("gauss")] == 0.0 and theta[order.index("pct")] == 0.0
    assert np.isnan(theta[order.index("platt")])


@pytest.mark.parametrize(
    ("rule", "objective", "scores", "labels"),
    [
        ("median", TARGET_FPR, [0.0, 1.0], [0, 1]),
        ("pct", "accuracy", [0.0, 1.0], [0, 1]),
        ("pct", TARGET_FPR, [0.0, 1.0], [0, 2]),
        ("pct", TARGET_FPR, [0.0, np.nan], [0, 1]),
        ("pct", TARGET_FPR, [0.0, 1.0], [0]),
        ("pct", TARGET_FPR, [0.0, 1.0], [1, 1]),
        ("pct", BALANCED, [0.0, 1.0], [0, 0]),
    ],
)
def test_malformed_inputs_raise(cfg, rule, objective, scores, labels) -> None:
    with pytest.raises(ThresholdError):
        set_threshold(rule, objective, np.asarray(scores), np.asarray(labels), cfg)


def test_target_fpr_needs_only_negatives(cfg) -> None:
    scores = np.arange(200, dtype=np.float64)
    labels = np.zeros(200, dtype=np.int64)
    assert np.isfinite(set_threshold("pct", TARGET_FPR, scores, labels, cfg))
