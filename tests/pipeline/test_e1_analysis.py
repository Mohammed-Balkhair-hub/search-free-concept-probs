"""Task T14: `scripts/analyse_E1.py` on a synthetic E1 metrics table.

Acceptance tests (a) every real-label setting has its metrics, (b) a shuffled
AUROC outside [0.35, 0.65] is flagged, (c) η² sums to 1, (d) the analysis
reads only result files: it runs here on a metrics and a gate table alone.
"""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pandas as pd
import pytest

from probepipe.config.loader import load_config, repo_root
from probepipe.gates.decisions import PASS, REJECT
from probepipe.pipeline import Plan
from probepipe.stats import eta_squared

CFG = load_config()
PLAN = Plan.from_config(CFG, "E1")
LAYERS = {"copied": 16, "swept": 18}
STRENGTH = {"mm": 0.0, "lw": 0.10, "oas": 0.11, "cvlr": 0.12}
SWEPT_GAIN = 0.02


def _script():
    path = repo_root() / "scripts" / "analyse_E1.py"
    spec = importlib.util.spec_from_file_location("t14_analyse_E1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_metrics(rng: np.random.Generator) -> pd.DataFrame:
    """Real-label rows for every metric of the target-FPR objective plus 5 shuffled AUROCs per setting."""
    names = [str(name) for name in CFG.metrics.names if str(name) != "balanced_acc"]
    records = []
    for concept in PLAN.concepts:
        difficulty = rng.normal(0, 0.03)
        for rule in PLAN.layer_rules:
            for estimator in PLAN.estimators:
                for seed in PLAN.seeds:
                    auroc = 0.8 + STRENGTH[estimator] + SWEPT_GAIN * (rule == "swept") + difficulty
                    auroc = min(auroc + rng.normal(0, 0.005), 1.0)
                    shuffled = 0.5 + rng.normal(0, 0.02, size=PLAN.repetitions)
                    common = {"experiment": "E1", "concept": concept, "layer": LAYERS[rule], "layer_rule": rule,
                              "estimator": estimator, "seed": seed}
                    for split in ("thr", "test"):
                        for metric in names:
                            value = auroc if metric == "auroc" else 0.5
                            if metric == "auroc_shuffled":
                                value = float(np.median(shuffled))
                            if metric == "selectivity":
                                value = auroc - float(np.median(shuffled))
                            if metric == "lambda_used" and estimator == "mm":
                                value = math.nan
                            records.append({**common, "label_mode": "real", "eval_split": split, "metric": metric,
                                            "value": value, "repetition": -1})
                    for repetition, value in enumerate(shuffled):
                        records.append({**common, "label_mode": "shuffled", "eval_split": "thr", "metric": "auroc",
                                        "value": float(value), "repetition": repetition})
    return pd.DataFrame.from_records(records)


def synthetic_gates(rejected: str) -> pd.DataFrame:
    rows = [{"concept": concept, "gate": "signal", "decision": REJECT if concept == rejected else PASS,
             "sweep_point": 0, "layer": 16, "estimator": "mm", "seed": 11, "statistic": 0.6, "cutoff": 0.7}
            for concept in PLAN.concepts]
    return pd.DataFrame.from_records(rows)


@pytest.fixture(scope="module")
def module():
    return _script()


@pytest.fixture(scope="module")
def metrics() -> pd.DataFrame:
    return synthetic_metrics(np.random.default_rng(0))


def test_plan_is_the_t14_design() -> None:
    assert (len(PLAN.concepts), PLAN.layer_rules, PLAN.estimators) == (40, ("copied", "swept"), ("mm", "lw", "oas", "cvlr"))
    assert len(PLAN.settings(CFG, 28, swept_layer=18)) == 960
    assert PLAN.repetitions == 5 and PLAN.n_target == 1000


def test_a_b_checks(module, metrics) -> None:
    assert module.check_settings(metrics, PLAN, CFG) == []
    assert module.check_leaks(metrics, CFG)[0] == []
    missing = metrics.drop(metrics.index[(metrics["metric"] == "recall_at_target")][:1])
    assert any("lack metrics" in problem for problem in module.check_settings(missing, PLAN, CFG))
    leaked = metrics.copy()
    leaked.loc[leaked.index[leaked["label_mode"] == "shuffled"][0], "value"] = 0.7
    assert any(problem.startswith("(b)") for problem in module.check_leaks(leaked, CFG)[0])


def test_c_analysis_from_result_tables(module, metrics, tmp_path) -> None:
    cells = module.cell_table(metrics, PLAN, CFG)
    assert len(cells) == len(PLAN.layer_rules) * len(PLAN.estimators)
    gap = module.gap(cells, PLAN)
    assert gap["gap"] == pytest.approx(STRENGTH["cvlr"] + SWEPT_GAIN, abs=0.005)
    assert gap["estimator_fraction"] + gap["layer_fraction"] == pytest.approx(1, abs=0.05)
    est_family, layer_family = module.comparisons(metrics, PLAN, CFG)
    assert (len(est_family), len(layer_family)) == (6, 4)
    assert layer_family["reject"].all()
    gate_path = tmp_path / "gate.parquet"
    synthetic_gates(PLAN.concepts[0]).to_parquet(gate_path, index=False)
    gates = module.gate_summary(gate_path, CFG)
    assert gates["rejected_concepts"] == [PLAN.concepts[0]]
    eta = eta_squared(metrics, "auroc", where={"eval_split": "test", "label_mode": "real"})
    assert sum(eta.values()) == pytest.approx(1, abs=module.ETA_TOLERANCE)
    leak = module.check_leaks(metrics, CFG)[1]
    module.write_tables(tmp_path / "t.md", "r", cells, eta, gap, est_family, layer_family, gates, leak, CFG)
    module.write_tex(tmp_path / "t.tex", cells, PLAN, CFG)
    module.plot(tmp_path / "f.pdf", cells, PLAN, "r")
    text = (tmp_path / "t.md").read_text(encoding="utf-8")
    assert "Concepts rejected by any gate: 1" in text
    assert (tmp_path / "t.tex").read_text(encoding="utf-8").count(r"\\") >= len(PLAN.estimators)
    assert (tmp_path / "f.png").is_file()
