"""Task T17: the E3 plans (`n_grid`) and nested training sets (acceptance test (b)).

The plans of `configs/base.yaml` give the setting counts of acceptance test (c).
On the synthetic repository of `pipeline_data.py`, the fit rows at each n are
the first n/2 items by `fit_rank`, so every smaller training set is a subset of
every larger one, and a plan with `n_grid` writes one block of metrics per n.
"""

from __future__ import annotations

import dataclasses
import logging

import pandas as pd
import pytest
from pipeline_data import CACHE, CONCEPTS, DATASET, MODEL, build_root

from probepipe.config.loader import load_config
from probepipe.pipeline import PipelineInputs, Plan, PlanError, RunPaths, run_plan
from probepipe.pipeline.runner import select_parts

CFG = load_config()
E3 = CFG.experiment_plans.E3
COMMIT = "abc1234"


def test_e3_plans_match_the_card() -> None:
    grid = tuple(int(n) for n in E3.n_grid)
    counts = {}
    for dataset in ("mwe", "tqa", "halud"):
        plan = Plan.from_config(CFG, f"E3_{dataset}")
        assert plan.experiment == "E3" and plan.layer_rules == ("swept",) and plan.seeds == (11, 22, 33)
        assert plan.estimators == tuple(str(name) for name in E3.estimators)
        counts[dataset] = len(plan.settings(CFG, int(CFG.models[plan.model].blocks), swept_layer=18))
        expected = grid[:-1] + (int(E3.tqa_full_fit_rows),) if dataset == "tqa" else grid
        assert plan.n_grid == expected
    n_grid, n_seeds, n_estimators = len(grid), len(Plan.from_config(CFG, "E3_mwe").seeds), len(E3.estimators)
    assert counts["mwe"] == 40 * n_grid * n_estimators * n_seeds
    assert counts["tqa"] == n_grid * n_estimators * n_seeds
    assert counts["halud"] == n_grid * (n_estimators - 1) * n_seeds  # copylr is not run on halud


def test_plan_refuses_a_bad_grid() -> None:
    plan = Plan.from_config(CFG, "E3_tqa")
    for grid in ((50, 51), (100, 100)):
        with pytest.raises(PlanError):
            dataclasses.replace(plan, n_grid=grid).check(CFG)
    with pytest.raises(PlanError, match="not both"):
        dataclasses.replace(plan, n_target=100).check(CFG)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("e3")
    build_root(path, CFG)
    return path


@pytest.fixture(scope="module")
def inputs(root) -> PipelineInputs:
    return PipelineInputs(CFG, root, MODEL, DATASET, CACHE, check_registry=False)


def synthetic_plan(grid=(20, 40, 100)) -> Plan:
    plan = Plan.from_config(CFG, "E3_mwe")
    return dataclasses.replace(
        plan, model=MODEL, cache=CACHE, concepts=CONCEPTS[:1], estimators=("mm", "copylr"),
        seeds=(11,), n_grid=grid, copylr_lambda=1.0,
    )


def test_b_training_sets_are_nested(inputs) -> None:
    plan = synthetic_plan()
    log = logging.getLogger("t17-test")
    fit_items = {}
    for setting in plan.settings(CFG, inputs.n_blocks, swept_layer=10):
        if setting.estimator == "mm":
            part = select_parts(inputs, setting, CFG, log)[str(CFG.splits.names.fit)]
            fit_items[setting.n_target] = set(part.items)
            assert len(part.y) == setting.n_target and len(fit_items[setting.n_target]) == setting.n_target // 2
    ordered = [fit_items[n] for n in sorted(fit_items)]
    assert all(small < large for small, large in zip(ordered, ordered[1:]))


def test_run_writes_one_block_per_n(root, inputs) -> None:
    plan = synthetic_plan()
    settings = plan.settings(CFG, inputs.n_blocks, swept_layer=10)
    run_id = "20261103-000000-T17-tinyllama-mwe-s11"
    run_plan(inputs, plan, settings, CFG, run_id=run_id, git_commit=COMMIT, root=root, progress=False)
    metrics = pd.read_parquet(RunPaths.of(root, run_id, CFG).metrics)
    real = metrics[(metrics["label_mode"] == "real") & (metrics["metric"] == "n_train_rows")]
    assert sorted(real["n_target"].unique()) == list(plan.n_grid)
    assert (real["n_train"] == real["n_target"]).all()
    copylr = metrics[metrics["estimator"] == "copylr"]
    assert (copylr["lambda"] == 1.0).all()
