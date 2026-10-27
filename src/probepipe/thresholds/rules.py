"""The threshold rules of S3 (Section 3.6, Task T06).

Each rule takes only a score vector and its labels and returns one threshold
θ; a row is predicted positive when s > θ (Section 3.7). Two objectives exist:
`target_fpr` cuts at a false-positive rate α = `thresholds.target_fpr` on the
negatives, `balanced` cuts between the classes. `platt` and `iso` define only
a balanced cut (a monotone calibration leaves a quantile unchanged), so under
`target_fpr` they return NaN and never raise.

    from probepipe.thresholds import all_thresholds
    theta = all_thresholds(scores, labels, "target_fpr", cfg)  # (R,) in rule order

Fallbacks are fixed rules, never searched, and each logs a warning:
`gauss` balanced uses the midpoint of the class means when the two fitted
densities do not cross between the means; `iso` uses the maximum score when
no fitted probability reaches `thresholds.iso_probability`; `platt` returns
NaN when the scores are constant or the fitted slope is zero.
"""

from __future__ import annotations

import logging

import numpy as np
from omegaconf import DictConfig
from scipy.optimize import brentq
from scipy.special import logit
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

log = logging.getLogger(__name__)

TARGET_FPR = "target_fpr"
BALANCED = "balanced"


class ThresholdError(Exception):
    """Raised when a rule's inputs are malformed or its name is unknown."""


def rule_order(cfg: DictConfig) -> list[str]:
    """The fixed rule order of the probe file's `theta` vector."""
    return [str(rule) for rule in cfg.thresholds.rule_order]


def set_threshold(rule: str, objective: str, scores, labels, cfg: DictConfig) -> float:
    """θ for one rule under one objective; NaN where the pair is undefined."""
    if rule not in rule_order(cfg):
        raise ThresholdError(f"{rule} is not in thresholds.rule_order")
    if objective not in {str(item) for item in cfg.thresholds.objectives}:
        raise ThresholdError(f"{objective} is not in thresholds.objectives")
    s, positive = _check(scores, labels, objective, cfg)
    return float(_RULES[rule][objective](s, positive, cfg))


def all_thresholds(scores, labels, objective: str, cfg: DictConfig) -> np.ndarray:
    """θ for every rule, float64 `(R,)` in `thresholds.rule_order` (Section 2.4.4)."""
    return np.array(
        [set_threshold(rule, objective, scores, labels, cfg) for rule in rule_order(cfg)],
        dtype=np.float64,
    )


def _check(scores, labels, objective: str, cfg: DictConfig) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels)
    if s.ndim != 1 or y.shape != s.shape:
        raise ThresholdError(f"scores and labels must be 1-D and equal length: {s.shape}, {y.shape}")
    if not np.isfinite(s).all():
        raise ThresholdError("scores must be finite")
    allowed = {int(cfg.labels.positive), int(cfg.labels.negative)}
    if not set(np.unique(y).tolist()) <= allowed:
        raise ThresholdError(f"labels must be in {sorted(allowed)}")
    positive = y == int(cfg.labels.positive)
    if not (~positive).any():
        raise ThresholdError("no negative rows")
    if objective == BALANCED and not positive.any():
        raise ThresholdError("the balanced objective needs positive rows")
    return s, positive


def _undefined(s: np.ndarray, positive: np.ndarray, cfg: DictConfig) -> float:
    return float("nan")


def _gauss_target(s: np.ndarray, positive: np.ndarray, cfg: DictConfig) -> float:
    """θ = μ_neg + σ_neg · Φ⁻¹(1 − α)."""
    negatives = s[~positive]
    alpha = float(cfg.thresholds.target_fpr)
    sigma = float(np.std(negatives, ddof=int(cfg.thresholds.gauss_std_ddof)))
    return float(np.mean(negatives) + sigma * norm.ppf(1 - alpha))


def _gauss_balanced(s: np.ndarray, positive: np.ndarray, cfg: DictConfig) -> float:
    """Equal-density point of the two class Gaussians between the means; midpoint fallback."""
    ddof = int(cfg.thresholds.gauss_std_ddof)
    mu_pos, mu_neg = float(np.mean(s[positive])), float(np.mean(s[~positive]))
    sd_pos, sd_neg = float(np.std(s[positive], ddof=ddof)), float(np.std(s[~positive], ddof=ddof))
    midpoint = 0.5 * (mu_pos + mu_neg)
    low, high = min(mu_pos, mu_neg), max(mu_pos, mu_neg)
    if low == high or sd_pos == 0 or sd_neg == 0:
        log.warning("gauss balanced: equal means or a zero spread; using the midpoint of the means")
        return midpoint

    def difference(x: float) -> float:
        return float(norm.logpdf(x, mu_pos, sd_pos) - norm.logpdf(x, mu_neg, sd_neg))

    if difference(low) * difference(high) > 0:
        log.warning("gauss balanced: the densities do not cross between the means; using the midpoint")
        return midpoint
    return float(brentq(difference, low, high))


def _pct_target(s: np.ndarray, positive: np.ndarray, cfg: DictConfig) -> float:
    """θ = the empirical (1 − α) quantile of the negative scores."""
    alpha = float(cfg.thresholds.target_fpr)
    method = str(cfg.thresholds.quantile_method)
    return float(np.quantile(s[~positive], 1 - alpha, method=method))


def _pct_balanced(s: np.ndarray, positive: np.ndarray, cfg: DictConfig) -> float:
    """θ = the midpoint of the class medians."""
    return 0.5 * float(np.median(s[positive]) + np.median(s[~positive]))


def _platt_balanced(s: np.ndarray, positive: np.ndarray, cfg: DictConfig) -> float:
    """θ = the score where a 1-D logistic fit of label on s reaches `platt_probability`.

    The fit is on standardised scores and θ is mapped back, so the cut does
    not depend on the scale of β (scores range over orders of magnitude
    across estimators); with `platt_C` = 1e6 the fit is effectively
    unregularised, so this changes nothing else.
    """
    centre, spread = float(np.mean(s)), float(np.std(s))
    if spread == 0:
        log.warning("platt balanced: all scores are equal; θ is NaN")
        return float("nan")
    z = ((s - centre) / spread).reshape(-1, 1)
    model = LogisticRegression(C=float(cfg.thresholds.platt_C)).fit(z, positive.astype(np.int64))
    slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
    if slope == 0:
        log.warning("platt balanced: the fitted slope is zero; θ is NaN")
        return float("nan")
    cut = (float(logit(float(cfg.thresholds.platt_probability))) - intercept) / slope
    return centre + spread * cut


def _iso_balanced(s: np.ndarray, positive: np.ndarray, cfg: DictConfig) -> float:
    """θ = the smallest score whose isotonic probability is ≥ `iso_probability`; else max(s)."""
    model = IsotonicRegression(out_of_bounds=str(cfg.thresholds.iso_out_of_bounds))
    fitted = model.fit_transform(s, positive.astype(np.float64))
    reached = s[fitted >= float(cfg.thresholds.iso_probability)]
    if reached.size == 0:
        log.warning("iso balanced: no fitted probability reaches the cut; using the maximum score")
        return float(np.max(s))
    return float(np.min(reached))


_RULES = {
    "gauss": {TARGET_FPR: _gauss_target, BALANCED: _gauss_balanced},
    "pct": {TARGET_FPR: _pct_target, BALANCED: _pct_balanced},
    "platt": {TARGET_FPR: _undefined, BALANCED: _platt_balanced},
    "iso": {TARGET_FPR: _undefined, BALANCED: _iso_balanced},
}
