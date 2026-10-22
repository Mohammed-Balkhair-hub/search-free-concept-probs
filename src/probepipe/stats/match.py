"""The E3 match / trails / inconclusive rule (Section 3.8)."""

from __future__ import annotations

import math

from omegaconf import DictConfig

from probepipe.config.loader import load_config

MATCH = "match"
TRAILS = "trails"
INCONCLUSIVE = "inconclusive"


def classify_match(mean_diff: float, p_holm: float, cfg: DictConfig | None = None) -> str:
    """Classify a closed-form estimator against `cvlr` at one n.

    `mean_diff` is the concept-mean AUROC of the closed-form estimator minus
    that of `cvlr`; `p_holm` is the Holm-corrected Wilcoxon p-value.

    * match: |mean_diff| <= margin and p_holm >= alpha
    * trails: mean_diff < -margin and p_holm < alpha
    * inconclusive: anything else
    """
    cfg = load_config() if cfg is None else cfg
    if math.isnan(mean_diff) or math.isnan(p_holm):
        raise ValueError("mean_diff and p_holm must not be NaN")
    margin = cfg.statistics.match_margin
    alpha = cfg.statistics.alpha
    if abs(mean_diff) <= margin and p_holm >= alpha:
        return MATCH
    if mean_diff < -margin and p_holm < alpha:
        return TRAILS
    return INCONCLUSIVE
