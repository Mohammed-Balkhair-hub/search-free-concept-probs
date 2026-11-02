"""Task T17: `scripts/analyse_E3.py` on synthetic E3 metrics.

Acceptance tests (a), (c), (d) flag a missing setting and a wrong `copylr` λ;
the match rule classifies a built-in gap; one-concept datasets get no test.
(b) needs the split manifests and is tested on the synthetic repository in
`tests/pipeline/test_e3_plans.py`.
"""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from probepipe.config.loader import load_config, repo_root
from probepipe.pipeline import Plan
from probepipe.stats import MATCH, TRAILS

CFG = load_config()
PLANS = {dataset: Plan.from_config(CFG, f"E3_{dataset}") for dataset in ("mwe", "tqa", "halud")}
LAM = 30.0
# oas trails cvlr by 0.05 at the two smallest n and matches from n = 250 on.
GAP = {50: 0.05, 100: 0.05}


def _script():
    path = repo_root() / "scripts" / "analyse_E3.py"
    spec = importlib.util.spec_from_file_location("t17_analyse_E3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic(dataset: str, rng: np.random.Generator) -> pd.DataFrame:
    plan = PLANS[dataset]
    records = []
    for setting in plan.settings(CFG, 1, swept_layer=1):
        difficulty = (plan.concepts.index(setting.concept) % 7) / 100
        base = 0.85 + difficulty + 0.02 * np.log10(setting.n_target)
        auroc = base - (GAP.get(setting.n_target, 0.0) if setting.estimator == "oas" else 0.0)
        auroc += rng.normal(0, 0.002)
        lam = LAM if setting.estimator == "copylr" else 1.0
        common = {"experiment": "E3", "dataset": dataset, "concept": setting.concept, "estimator": setting.estimator,
                  "n_target": setting.n_target, "n_train": setting.n_target, "seed": setting.seed,
                  "label_mode": "real", "lambda": lam}
        for split, metric, value in (
            ("test", "auroc", auroc), ("test", "recall_at_target", 0.8), ("test", "achieved_fpr", 0.02),
            ("thr", "fit_seconds", 2.0 if setting.estimator == "cvlr" else 0.5), ("thr", "lambda_used", lam),
            ("thr", "n_train_rows", float(setting.n_target)),
        ):
            records.append({**common, "eval_split": split, "metric": metric, "value": value})
    return pd.DataFrame.from_records(records).assign(run_id=f"r-{dataset}")


@pytest.fixture(scope="module")
def module():
    return _script()


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(0)
    return {dataset: synthetic(dataset, rng) for dataset in PLANS}


def test_c_counts(module, frames) -> None:
    assert module.check_counts(frames, PLANS, CFG) == []
    short = dict(frames, tqa=frames["tqa"][frames["tqa"]["n_target"] != 50])
    assert any(problem.startswith("(c) tqa") for problem in module.check_counts(short, PLANS, CFG))


def test_a_d_copied_lambda(module, frames, tmp_path) -> None:
    path = tmp_path / str(CFG.directions.copylr.lambda_file)
    path.parent.mkdir(parents=True)
    lambdas = [float(value) for value in CFG.directions.cvlr.lambdas]
    source = CFG.directions.copylr
    record = {"lambda": LAM, "scaling": "raw", "dataset": str(source.lambda_source_dataset),
              "model": str(source.lambda_source_model), "layer": 18, "seed": int(source.lambda_source_seed),
              "n_target": int(source.lambda_source_n_train), "n_train": 1000, "cv_auroc": 0.9,
              "mean_auroc_by_lambda": {repr(lam): 0.9 if lam == LAM else 0.8 for lam in lambdas}, "run_id": "r"}
    assert module.check_lambda(frames, tmp_path, CFG)[0][0].startswith("(a)")  # file not written yet
    path.write_text(json.dumps(record), encoding="utf-8")
    assert module.check_lambda(frames, tmp_path, CFG) == ([], LAM)
    wrong = frames["mwe"].copy()
    wrong.loc[wrong["estimator"] == "copylr", "lambda"] = 3.0
    problems, _ = module.check_lambda(dict(frames, mwe=wrong), tmp_path, CFG)
    assert any(problem.startswith("(d) mwe") for problem in problems)


def test_match_rule_and_single_concepts(module, frames, tmp_path) -> None:
    table, tests = module.match_table(frames["mwe"], PLANS["mwe"], "oas", CFG)
    classes = dict(zip(table["n_target"], table["class"]))
    assert classes[50] == TRAILS and classes[100] == TRAILS and classes[1000] == MATCH
    assert len(tests) == len(PLANS["mwe"].n_grid)
    single = module.single_concept_table(frames["tqa"], PLANS["tqa"], "oas", "cvlr", CFG)
    assert (single["class"] == module.NOT_TESTED).all() and single["n"].tolist()[-1] == 818
    cost, cost_family = module.copied_cost(frames["mwe"], PLANS["mwe"], CFG)
    assert cost["mean_cost"].abs().max() < 0.01 and len(cost_family) == len(PLANS["mwe"].n_grid)
    curve = module.curves(frames, PLANS, CFG)
    assert set(curve["dataset"]) == set(PLANS) and (curve["low"] <= curve["high"]).all()
    module.plot(tmp_path / "f.pdf", curve, PLANS)
    assert (tmp_path / "f.png").is_file()
    point = module.operating_point(frames, CFG)
    assert set(point["estimator"]) >= {"oas", "cvlr"}
