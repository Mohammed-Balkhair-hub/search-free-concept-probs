"""Task T15: `scripts/analyse_E2.py` on a synthetic E2 metrics table (CPU, CI).

The table has a built-in trap: θ set on fit inflates the achieved FPR for `lw`
and `oas` and not for `mm`, and θ set on thr is on target. The analysis must
find that, and flag acceptance tests (a), (b) and (c) when they are broken.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import itertools
import math

import numpy as np
import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.experiments.e2 import E2Plan

CFG = load_config()
CONCEPTS = [f"concept-{index:02d}" for index in range(12)]
SEEDS = (11, 22, 33)
ESTIMATORS = ("mm", "lw", "oas", "cvlr")
LAYERS = {"copied": 16, "swept": 18}
INFLATION = {"mm": 0.0, "lw": 0.35, "oas": 0.2, "cvlr": 0.03}
RULES = ("gauss", "pct", "platt", "iso")


def _script():
    path = repo_root() / "scripts" / "analyse_E2.py"
    spec = importlib.util.spec_from_file_location("t15_analyse_E2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = _script()


def synthetic(rng: np.random.Generator) -> pd.DataFrame:
    records = []
    for (rule_name, layer), concept, seed, estimator in itertools.product(
        LAYERS.items(), CONCEPTS, SEEDS, ESTIMATORS
    ):
        base = {"concept": concept, "seed": seed, "estimator": estimator, "layer": layer,
                "layer_rule": rule_name, "eval_split": "test", "experiment": "E2"}

        def add(rule, split, objective, metric, value):
            records.append({**base, "threshold_rule": rule, "threshold_split": split,
                            "objective": objective, "metric": metric, "value": value})

        records.append({**base, "threshold_rule": "none", "threshold_split": "none", "objective": "none",
                        "metric": "auroc", "value": 0.9 + rng.normal(0, 0.01)})
        for rule in RULES:
            add(rule, "thr", "balanced", "balanced_acc", 0.9 + (0.002 if rule == "iso" else 0) + rng.normal(0, 0.003))
            add(rule, "thr", "balanced", "thr_negatives", 200.0)
            defined = rule in ("gauss", "pct")
            thr_fpr = 0.02 + rng.normal(0, 0.003) if defined else math.nan
            add(rule, "thr", "target_fpr", "achieved_fpr", thr_fpr)
            add(rule, "thr", "target_fpr", "recall_at_target", 0.8 if defined else math.nan)
            add(rule, "thr", "target_fpr", "thr_negatives", 200.0)
            if defined:
                add(rule, "fit", "target_fpr", "achieved_fpr", thr_fpr + INFLATION[estimator] + abs(rng.normal(0, 0.003)))
                add(rule, "fit", "target_fpr", "recall_at_target", 0.9)
                add(rule, "fit", "target_fpr", "thr_negatives", 500.0)
    return pd.DataFrame.from_records(records)


def context(**changes):
    plan = dataclasses.replace(E2Plan.from_config(CFG), **changes)
    return MODULE.Context(CFG, plan)


N_PROBES = len(CONCEPTS) * len(SEEDS) * len(ESTIMATORS) * len(LAYERS)


def test_clean_table_passes_and_finds_the_trap() -> None:
    metrics = synthetic(np.random.default_rng(0))
    ctx = context(expected_probes=N_PROBES)
    parts, problems = MODULE.analyse(metrics, ctx)
    assert problems == []
    assert parts["n_probes"] == N_PROBES
    fpr = parts["fpr"].set_index(["estimator", "rule"])
    assert abs(fpr.loc[("lw", "pct"), "median_thr"] - 0.02) < 0.005
    assert fpr.loc[("lw", "pct"), "median_fit"] > 0.3
    assert fpr.loc[("lw", "pct"), "inflation_ratio"] > 10
    trap = parts["trap"]["pct"].set_index("comparison")
    assert trap.loc["lw: fit - thr", "reject"] and trap.loc["oas: fit - thr", "reject"]
    strength = parts["strength"]["pct"].set_index("comparison")
    assert strength.loc["lw - cvlr", "mean_diff"] > 0.3
    assert strength.loc["mm - cvlr", "mean_diff"] < 0
    cert = parts["certification"].set_index(["estimator", "rule"])
    assert cert.loc[("lw", "pct"), "concepts_missing"] == 0
    assert parts["balanced_max"] < 0.01


def test_a_primary_rule_off_target_fails() -> None:
    metrics = synthetic(np.random.default_rng(1))
    off = (metrics["threshold_rule"] == "pct") & (metrics["threshold_split"] == "thr") & (metrics["metric"] == "achieved_fpr")
    metrics.loc[off & (metrics["estimator"] == "cvlr"), "value"] += 0.03
    _, problems = MODULE.analyse(metrics, context(expected_probes=N_PROBES))
    assert any(text.startswith("(a) cvlr/pct") for text in problems)


def test_a_secondary_rule_miss_is_reported_not_failed() -> None:
    metrics = synthetic(np.random.default_rng(2))
    off = (metrics["threshold_rule"] == "gauss") & (metrics["threshold_split"] == "thr") & (metrics["metric"] == "achieved_fpr")
    metrics.loc[off & (metrics["estimator"] == "lw"), "value"] += 0.03
    parts, problems = MODULE.analyse(metrics, context(expected_probes=N_PROBES))
    assert problems == []
    assert any(text.startswith("(a) lw/gauss") for text in parts["target_misses"])


def test_b_missing_probes_fail() -> None:
    metrics = synthetic(np.random.default_rng(3))
    _, problems = MODULE.analyse(metrics, context(expected_probes=N_PROBES + 1))
    assert any(text.startswith("(b)") for text in problems)


def test_c_unexpected_nan_fails() -> None:
    metrics = synthetic(np.random.default_rng(4))
    row = metrics.index[(metrics["metric"] == "balanced_acc")][0]
    metrics.loc[row, "value"] = math.nan
    _, problems = MODULE.analyse(metrics, context(expected_probes=N_PROBES))
    assert any(text.startswith("(c)") for text in problems)
