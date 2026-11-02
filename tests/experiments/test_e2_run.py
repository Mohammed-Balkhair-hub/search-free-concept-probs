"""Task T15: E2 rescoring of probe files, on T09's synthetic repository (CPU, CI).

T09's runner fits the probes of a small plan and writes their files; E2 then
reloads those files without refitting. Every E2 value that T09 also computed
(same rule, objective, θ split, test metric) must be identical, and a probe
whose stored θ, run or row count does not match must be refused.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

from pipeline_data import CACHE, CONCEPTS, DATASET, MODEL, build_root  # noqa: E402

from probepipe.config.loader import load_config  # noqa: E402
from probepipe.experiments.e2 import (  # noqa: E402
    E2Error,
    E2Plan,
    e2_probe_files,
    evaluate_probe,
    layer_rules,
    setting_of,
)
from probepipe.pipeline import PipelineInputs, Plan, ThresholdSpec, load_probe, run_setting  # noqa: E402

CFG = load_config()
SOURCE_RUN = "20261102-000000-T14-tinyllama-mwe-s11"
E2_RUN = "20261102-000001-T15-tinyllama-mwe-s11"
COMMIT = "abc1234"
SEEDS = (11, 22)
ESTIMATORS = ("mm", "lw", "cvlr")
T09_THRESHOLDS = tuple(ThresholdSpec.parse(text, CFG) for text in CFG.experiment_plans.T09_dev.thresholds)
KEY = ("concept", "estimator", "seed", "threshold_rule", "threshold_split", "objective", "eval_split")


def source_plan() -> Plan:
    return Plan(
        name="test", experiment="E1", task_id="T14", model=MODEL, dataset=DATASET, cache=CACHE,
        concepts=CONCEPTS, n_target=1000, estimators=ESTIMATORS, layer_rules=("copied",), seeds=SEEDS,
        eval_splits=("thr", "test"), thresholds=T09_THRESHOLDS, repetitions=1, gates=False,
    )


def e2_plan(source: Plan, n_probes: int) -> E2Plan:
    real = E2Plan.from_config(CFG)
    return dataclasses.replace(
        real, model=MODEL, dataset=DATASET, source=source, source_run=SOURCE_RUN, expected_probes=n_probes
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The synthetic repository, its inputs, the T09 rows and the probe files they wrote."""
    root = tmp_path_factory.mktemp("e2")
    build_root(root, CFG, seeds=SEEDS)
    inputs = PipelineInputs(CFG, root, MODEL, DATASET, CACHE, check_registry=False)
    source = source_plan()
    t09 = {}
    for setting in source.settings(CFG, inputs.n_blocks):
        output = run_setting(inputs, setting, source, CFG, run_id=SOURCE_RUN, git_commit=COMMIT, root=root)
        for row, metric, value in output.rows:
            t09[(*(row[key] for key in KEY), metric)] = value
    plan = e2_plan(source, len(source.settings(CFG, inputs.n_blocks)))
    rules = layer_rules(plan, inputs.n_blocks, None, CFG)
    probes = [load_probe(path) for path in e2_probe_files(root, SOURCE_RUN, CFG)]
    return {"root": root, "inputs": inputs, "plan": plan, "rules": rules, "t09": t09, "probes": probes}


def rows_of(world, probe) -> list[tuple[dict, str, float]]:
    setting = setting_of(probe, world["plan"], world["rules"])
    return evaluate_probe(world["inputs"], probe, setting, world["plan"], CFG, run_id=E2_RUN, git_commit=COMMIT)


def test_real_config_plan() -> None:
    plan = E2Plan.from_config(CFG)
    assert plan.source.name == "E1" and plan.expected_probes == 960
    assert plan.eval_splits == ("test",)
    assert len(plan.specs) == 10
    fit = [spec for spec in plan.specs if spec.split == "fit"]
    assert {spec.rule for spec in fit} == {"gauss", "pct"} and {spec.objective for spec in fit} == {"target_fpr"}


def test_every_probe_is_reloaded(world) -> None:
    assert len(world["probes"]) == world["plan"].expected_probes == len(CONCEPTS) * len(SEEDS) * len(ESTIMATORS)


def test_e2_reproduces_t09_exactly(world) -> None:
    """Every E2 value that T09 also computed is identical: same rows, same β, same θ, no refit."""
    compared = 0
    for probe in world["probes"]:
        for row, metric, value in rows_of(world, probe):
            key = (*(row[k] for k in KEY), metric)
            if key in world["t09"]:
                expected = world["t09"][key]
                assert value == expected or (math.isnan(value) and math.isnan(expected)), key
                compared += 1
    # per probe: test auroc + 4 balanced × 2 + (gauss, pct) × (thr, fit) × 3 target metrics
    assert compared == len(world["probes"]) * (1 + 4 * 2 + 2 * 2 * 3)


def test_rows_and_nan_pattern(world) -> None:
    for probe in world["probes"]:
        rows = rows_of(world, probe)
        assert len(rows) == 27
        for row, metric, value in rows:
            assert row["experiment"] == "E2" and row["task_id"] == "T15" and row["eval_split"] == "test"
            undefined = row["threshold_rule"] in ("platt", "iso") and row["objective"] == "target_fpr"
            if undefined and metric in ("achieved_fpr", "recall_at_target"):
                assert math.isnan(value)
            else:
                assert not math.isnan(value), (row["threshold_rule"], row["objective"], metric)


def test_changed_theta_is_refused(world) -> None:
    probe = world["probes"][0]
    tampered = dataclasses.replace(probe, theta=probe.theta + 1)
    with pytest.raises(E2Error, match="θ recomputed"):
        rows_of(world, tampered)


def test_probe_of_another_run_is_refused(world) -> None:
    probe = world["probes"][0]
    other = dataclasses.replace(probe, metadata={**probe.metadata, "run_id": "another-run"})
    with pytest.raises(E2Error, match="run_id"):
        rows_of(world, other)


def test_changed_row_count_is_refused(world) -> None:
    probe = world["probes"][0]
    other = dataclasses.replace(probe, metadata={**probe.metadata, "n_train_rows": "998"})
    with pytest.raises(E2Error, match="fit rows"):
        rows_of(world, other)


def test_two_layer_rules_on_one_layer_are_refused(world) -> None:
    plan = world["plan"]
    both = dataclasses.replace(plan, source=dataclasses.replace(plan.source, layer_rules=("copied", "swept")))
    copied = world["rules"]
    layer = next(iter(copied))
    with pytest.raises(E2Error, match="both give layer"):
        layer_rules(both, world["inputs"].n_blocks, layer, CFG)
