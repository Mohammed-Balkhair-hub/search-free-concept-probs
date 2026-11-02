"""Task T15: the threshold-module check that acceptance test (a) asks for when a rule misses.

    python scripts/check_e2_gauss.py

T15 (a) says that when the median achieved FPR of θ set on thr misses
0.02 ± 0.01, "the threshold module is checked before any interpretation". This
does it for `gauss` under `target_fpr`:

1. Formula: on synthetic scores, the module's θ equals Section 3.6's
   μ_neg + σ_neg · Φ⁻¹(1 − α) exactly, and on truly Gaussian negatives it
   achieves α on fresh negatives (so the module is calibrated when its
   assumption holds).
2. Data: for every E1 probe at the swept layer and the first seed, the skewness
   and excess kurtosis of its thr negative scores, and the FPR its `gauss` θ
   gives on those same thr rows. A miss already present on the rows θ was set
   on comes from the Gaussian assumption, not from the evaluation.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from probepipe.config.loader import load_config, repo_root
from probepipe.experiments.e2 import E2Plan, e2_probe_files, layer_rules, setting_of
from probepipe.metrics import achieved_fpr
from probepipe.pipeline import PipelineInputs, load_probe
from probepipe.pipeline.layers import read_swept_layer
from probepipe.pipeline.runner import select_parts
from probepipe.thresholds import TARGET_FPR, all_thresholds, rule_order

RULE = "gauss"
SYNTHETIC_TRIALS = 200
SYNTHETIC_ROWS = 400
FRESH_NEGATIVES = 100_000
POSITIVE_SHIFT = 3.0
NEGATIVE_SD = 2.0


def synthetic_check(cfg) -> tuple[float, float]:
    """(max |module θ − formula θ|, mean achieved FPR on fresh Gaussian negatives)."""
    alpha = float(cfg.thresholds.target_fpr)
    index = rule_order(cfg).index(RULE)
    rng = np.random.default_rng(int(cfg.seeds.experiments[0]))
    errors, fprs = [], []
    labels = np.r_[np.ones(SYNTHETIC_ROWS, dtype=int), np.zeros(SYNTHETIC_ROWS, dtype=int)]
    for _ in range(SYNTHETIC_TRIALS):
        scores = np.r_[rng.normal(POSITIVE_SHIFT, 1, SYNTHETIC_ROWS), rng.normal(0, NEGATIVE_SD, SYNTHETIC_ROWS)]
        theta = all_thresholds(scores, labels, TARGET_FPR, cfg)[index]
        negatives = scores[labels == 0]
        formula = negatives.mean() + negatives.std(ddof=int(cfg.thresholds.gauss_std_ddof)) * norm.ppf(1 - alpha)
        errors.append(abs(theta - formula))
        fprs.append(float((rng.normal(0, NEGATIVE_SD, FRESH_NEGATIVES) > theta).mean()))
    return float(max(errors)), float(np.mean(fprs))


def data_check(cfg, root: Path) -> pd.DataFrame:
    """Per E1 probe (swept layer, first seed): shape of the thr negative scores and the in-sample gauss FPR."""
    plan = E2Plan.from_config(cfg)
    log = logging.getLogger(__name__)
    inputs = PipelineInputs(cfg, root, plan.model, plan.dataset, plan.source.cache, True, log)
    swept = read_swept_layer(root / str(cfg.pipeline.layer_choice_file), plan.model)
    rules = layer_rules(plan, inputs.n_blocks, swept, cfg)
    index = rule_order(cfg).index(RULE)
    thr = str(cfg.splits.names.thr)
    records = []
    for path in e2_probe_files(root, plan.source_run, cfg):
        probe = load_probe(path)
        setting = setting_of(probe, plan, rules)
        if setting.layer != swept or setting.seed != plan.source.seeds[0]:
            continue
        part = select_parts(inputs, setting, cfg, log, with_test=False)[thr]
        scores = probe.score(part.x)
        negatives = scores[part.y == int(cfg.labels.negative)]
        theta = all_thresholds(scores, part.y, TARGET_FPR, cfg)[index]
        records.append(
            {
                "estimator": setting.estimator,
                "concept": setting.concept,
                "skew": float(skew(negatives)),
                "excess_kurtosis": float(kurtosis(negatives)),
                "fpr_on_thr": float(achieved_fpr(part.y, scores, theta)),
            }
        )
    return pd.DataFrame.from_records(records)


def main() -> None:
    root = repo_root()
    cfg = load_config(root=root)
    error, fpr = synthetic_check(cfg)
    print(f"1. formula: max |module θ - Section 3.6 θ| = {error:.3e}")
    print(f"   Gaussian negatives: mean achieved FPR {fpr:.4f} (target {float(cfg.thresholds.target_fpr)})")
    table = data_check(cfg, root)
    plan = E2Plan.from_config(cfg)
    summary = table.groupby("estimator")[["skew", "excess_kurtosis", "fpr_on_thr"]].median()
    print(f"2. thr negative scores, swept layer, seed {plan.source.seeds[0]}, median over {table['concept'].nunique()} concepts:")
    print(summary.loc[list(plan.source.estimators)].round(4).to_string())


if __name__ == "__main__":
    main()
