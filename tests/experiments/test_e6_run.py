"""Task T22: E6 transfer on T09's synthetic repository (CPU, CI).

The two synthetic MWE concepts stand in for a source and a target dataset. The
in-distribution rows must equal what T09's runner computes for the same
setting (the property behind acceptance test (c)); the transferred rows must
use the source θ on the target test rows; and the plan, the 150-negative rule
and the E3 reference check must refuse what T22 forbids.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

from pipeline_data import CACHE, CONCEPTS, DATASET, MODEL, build_root  # noqa: E402

from probepipe.config.loader import load_config  # noqa: E402
from probepipe.experiments.e6 import (  # noqa: E402
    E6Error,
    E6Plan,
    Endpoint,
    Pair,
    check_reference,
    evaluate_pair,
    reference_rows,
    require_certifiable,
)
from probepipe.metrics import achieved_fpr, recall_at_target  # noqa: E402
from probepipe.pipeline import PipelineInputs, Plan, ThresholdSpec, load_probe, run_setting  # noqa: E402
from probepipe.pipeline.runner import select_parts  # noqa: E402
from probepipe.thresholds import rule_order  # noqa: E402

CFG = load_config()
SEEDS = (11, 22)
ESTIMATORS = ("mm", "lw", "cvlr")
N = 1000
RUN = "20261121-000000-T22-tinyllama-mwe-s11"
SOURCE_RUN = "20261121-000001-T17-tinyllama-mwe-s11"
COMMIT = "abc1234"
SOURCE, TARGET = CONCEPTS
PAIR = Pair(Endpoint(DATASET, SOURCE), Endpoint(DATASET, TARGET))
SPEC = ThresholdSpec("pct", "target_fpr", "thr")
KEY = ("estimator", "seed", "threshold_rule", "eval_split", "metric")


def e6_plan() -> E6Plan:
    real = E6Plan.from_config(CFG)
    return dataclasses.replace(
        real, model=MODEL, pairs=(PAIR,), estimators=ESTIMATORS, layer_rule="copied", n_train={DATASET: N},
        seeds=SEEDS, reference_seeds=SEEDS,
    )


def source_plan() -> Plan:
    return Plan(
        name="test", experiment="E3", task_id="T17", model=MODEL, dataset=DATASET, cache=CACHE, concepts=(SOURCE,),
        n_target=N, estimators=ESTIMATORS, layer_rules=("copied",), seeds=SEEDS, eval_splits=("test",),
        thresholds=(SPEC,), repetitions=1, gates=False,
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Synthetic repository (800 items per concept: 160 thr negatives), E6 rows and T09 rows."""
    root = tmp_path_factory.mktemp("e6")
    build_root(root, CFG, items={concept: 800 for concept in CONCEPTS}, seeds=SEEDS)
    inputs = PipelineInputs(CFG, root, MODEL, DATASET, CACHE, check_registry=False)
    plan = e6_plan()
    rows = []
    for seed in SEEDS:
        for estimator in ESTIMATORS:
            rows += evaluate_pair({DATASET: inputs}, PAIR, estimator, seed, plan, CFG,
                                  swept_layer=None, run_id=RUN, git_commit=COMMIT)
    e6 = pd.DataFrame([{**columns, "metric": metric, "value": value} for columns, metric, value in rows])
    t09, probes = [], {}
    source = source_plan()
    for setting in source.settings(CFG, inputs.n_blocks):
        output = run_setting(inputs, setting, source, CFG, run_id=SOURCE_RUN, git_commit=COMMIT, root=root)
        t09 += [{**columns, "metric": metric, "value": value} for columns, metric, value in output.rows]
        probes[(setting.estimator, setting.seed)] = load_probe(output.probe)
    return {"inputs": inputs, "plan": plan, "e6": e6, "t09": pd.DataFrame(t09), "probes": probes}


def test_rows_are_in_distribution_or_transferred(world) -> None:
    e6 = world["e6"]
    # Both synthetic concepts live in one dataset, so the rows are told apart by concept here.
    inside = e6[e6["concept"] == SOURCE]
    moved = e6[e6["concept"] == TARGET]
    assert len(inside) == len(moved) and len(inside) + len(moved) == len(e6)
    assert len(reference_rows(e6)) == len(e6)
    assert len(e6) == len(SEEDS) * len(ESTIMATORS) * 2 * (1 + len(world["plan"].target_metrics))
    assert (e6["fit_dataset"] == DATASET).all() and (e6["experiment"] == "E6").all()


def test_in_distribution_rows_equal_the_t09_runner(world) -> None:
    """Same probe, same split: the property acceptance test (c) checks against E3."""
    mine = world["e6"][world["e6"]["concept"] == SOURCE].set_index(list(KEY))["value"].sort_index()
    t09 = world["t09"].set_index(list(KEY))["value"].sort_index()
    joined = mine.to_frame("e6").join(t09.to_frame("t09"), how="left")
    assert joined["t09"].notna().all()
    np.testing.assert_allclose(joined["e6"], joined["t09"], rtol=0, atol=1e-12)


def test_transferred_rows_use_the_source_threshold(world) -> None:
    pct = rule_order(CFG).index("pct")
    e6 = world["e6"]
    for (estimator, seed), probe in world["probes"].items():
        target = select_parts(world["inputs"], _target_setting(estimator, seed), CFG, _log())["test"]
        scores = probe.score(target.x)
        theta = float(probe.theta[pct])
        got = e6[(e6["concept"] == TARGET) & (e6["estimator"] == estimator) & (e6["seed"] == seed)].set_index("metric")["value"]
        assert got["achieved_fpr"] == pytest.approx(achieved_fpr(target.y, scores, theta), abs=1e-12)
        assert got["recall_at_target"] == pytest.approx(recall_at_target(target.y, scores, theta), abs=1e-12)


def test_reference_check_passes_and_refuses_a_difference(world) -> None:
    e3 = world["t09"].assign(dataset=DATASET, n_target=N)
    plan = dataclasses.replace(world["plan"], reference_seeds=SEEDS)
    e6 = world["e6"]
    e6 = e6[e6["concept"] == SOURCE]
    table = check_reference(e6, {DATASET: e3}, plan, CFG)
    assert len(table) == len(SEEDS) * len(ESTIMATORS) * (1 + len(plan.target_metrics))
    bad = e3.copy()
    bad.loc[bad["metric"] == "auroc", "value"] += 1e-4
    with pytest.raises(E6Error, match="differ from E3"):
        check_reference(e6, {DATASET: bad}, plan, CFG)


def test_the_150_negative_rule() -> None:
    floor = int(CFG.splits.certifiable_thr_negatives)
    require_certifiable(floor, PAIR, 11, CFG)
    with pytest.raises(E6Error, match="fewer than"):
        require_certifiable(floor - 1, PAIR, 11, CFG)


def test_real_plan_pairs_and_mwe_exclusion() -> None:
    plan = E6Plan.from_config(CFG)
    assert [(p.source.dataset, p.target.dataset) for p in plan.pairs] == [("tqa", "halud"), ("halud", "tqa")]
    assert plan.n_train == {"tqa": 818, "halud": 1000} and len(plan.seeds) == 10
    assert all(pair.source.dataset != pair.target.dataset for pair in plan.pairs)
    cfg = _writable()
    cfg.experiment_plans.E6.mwe_transfer_concept = "honesty"
    with pytest.raises(E6Error, match="MWE"):
        E6Plan.from_config(cfg)
    cfg = _writable()
    cfg.experiment_plans.E6.pairs = [["mwe", "tqa"]]
    cfg.experiment_plans.E6.n_train.mwe = N
    with pytest.raises(E6Error, match="several concepts"):
        E6Plan.from_config(cfg)


def _target_setting(estimator: str, seed: int):
    from probepipe.pipeline import Setting

    from probepipe.pipeline.layers import resolve_layer

    layer = resolve_layer("copied", int(CFG.models[MODEL].blocks), CFG)
    return Setting(experiment="E6", task_id="T22", model=MODEL, dataset=DATASET, concept=TARGET, layer=layer,
                   layer_rule="copied", estimator=estimator, n_target=-1, seed=seed)


def _log():
    import logging

    return logging.getLogger(__name__)


def _writable():
    from omegaconf import OmegaConf

    return OmegaConf.create(OmegaConf.to_container(load_config()))
