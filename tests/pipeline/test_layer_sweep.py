"""Task T11: the S1 layer sweep, `layer_choice.json` and its independent re-derivation.

Acceptance tests (a) test split never read, (b) the file validates with a
layer in 1 … L, (c) the sweep is restartable, (d) `scripts/check_layer_choice.py`
re-derives the same choice. The sweep runs on the synthetic cache of
`pipeline_data.py`; the choice tests use synthetic metrics rows.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pipeline_data import CACHE, CONCEPTS, DATASET, MODEL, build_root

from probepipe.config.loader import load_config, repo_root
from probepipe.pipeline import (
    LayerError,
    PipelineInputs,
    Plan,
    PlanError,
    RunPaths,
    run_plan,
    run_setting,
    select_swept_layer,
    write_layer_choice,
)
from probepipe.pipeline.runner import select_parts
from probepipe.schemas import SchemaError, validate_layer_choice

CFG = load_config()
COMMIT = "abc1234"
HELD_OUT = sorted(str(entry.name) for entry in CFG.concepts.entries if str(entry.role) == "held_out")
SEEDS = (11, 22, 33)
QWEN = "qwen1.5b"
QWEN_BLOCKS = int(CFG.models[QWEN].blocks)


def _script(name: str):
    path = repo_root() / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"t11_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sweep_plan(**changes) -> Plan:
    plan = Plan(
        name="s1",
        experiment="S1",
        task_id="T11",
        model=MODEL,
        dataset=DATASET,
        cache=CACHE,
        concepts=CONCEPTS,
        n_target=int(CFG.pipeline.unset_index),
        estimators=("mm", "lw", "oas"),
        layer_rules=("sweep",),
        seeds=(11,),
        eval_splits=("thr",),
        gates=False,
        write_probes=False,
    )
    return dataclasses.replace(plan, **changes)


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("sweep")
    build_root(path, CFG)
    return path


@pytest.fixture(scope="module")
def inputs(root) -> PipelineInputs:
    return PipelineInputs(CFG, root, MODEL, DATASET, CACHE, check_registry=False)


def test_t11_plans_from_config() -> None:
    for model in ("qwen1.5b", "qwen0.5b"):
        plan = Plan.from_config(CFG, f"S1_{model}")
        blocks = int(CFG.models[model].blocks)
        assert (plan.experiment, plan.model, plan.eval_splits) == ("S1", model, ("thr",))
        assert not plan.gates and not plan.write_probes
        assert sorted(plan.concepts) == HELD_OUT
        assert len(plan.settings(CFG, blocks)) == blocks * len(HELD_OUT) * len(SEEDS) * 3


def test_a_s1_never_reads_the_test_split(root, inputs) -> None:
    with pytest.raises(PlanError, match="test"):
        sweep_plan(layer_rules=("copied",), eval_splits=("thr", "test")).check(CFG)
    plan = sweep_plan()
    setting = plan.settings(CFG, inputs.n_blocks)[0]
    assert set(select_parts(inputs, setting, CFG, _log(), with_test=False)) == {"fit", "thr"}
    unchecked = dataclasses.replace(plan, eval_splits=("thr", "test"))
    with pytest.raises(PlanError, match="test"):
        run_setting(inputs, setting, unchecked, CFG, run_id="a", git_commit=COMMIT, root=root)
    output = run_setting(inputs, setting, plan, CFG, run_id="a", git_commit=COMMIT, root=root)
    assert {row["eval_split"] for row, _, _ in output.rows} == {"thr"}
    assert output.probe is None and output.gates.empty


def test_c_sweep_is_restartable(root, inputs) -> None:
    plan = sweep_plan(concepts=CONCEPTS[:1])
    settings = plan.settings(CFG, inputs.n_blocks)
    run_id = "20261029-000000-T11-tinyllama-mwe-s11"
    first = run_plan(inputs, plan, settings[:4], CFG, run_id=run_id, git_commit=COMMIT, root=root, progress=False)
    again = run_plan(inputs, plan, settings, CFG, run_id=run_id, git_commit=COMMIT, root=root, progress=False)
    assert (first.ran, again.skipped, again.ran) == (4, 4, len(settings) - 4)
    metrics = pd.read_parquet(RunPaths.of(root, run_id, CFG).metrics)
    assert len(metrics) == len(settings) * 4  # auroc, lambda_used, fit_seconds, n_train_rows on thr
    choice = select_swept_layer(metrics, MODEL, CFG)
    assert 1 <= choice.layer <= inputs.n_blocks


def sweep_metrics(rng: np.random.Generator, peak: int) -> pd.DataFrame:
    """S1 AUROC rows for qwen1.5b: a smooth curve peaking at `peak`, plus noise per concept and seed."""
    records = []
    for layer in range(1, QWEN_BLOCKS + 1):
        base = 0.9 - 0.01 * abs(layer - peak)
        for estimator, shift in (("mm", -0.05), ("lw", 0.0), ("oas", -0.002)):
            for concept in HELD_OUT:
                for seed in SEEDS:
                    records.append(
                        {"experiment": "S1", "model": QWEN, "layer_rule": "sweep", "metric": "auroc",
                         "label_mode": "real", "eval_split": "thr", "layer": layer, "estimator": estimator,
                         "concept": concept, "seed": seed, "value": base + shift + rng.normal(0, 0.003)}
                    )
    return pd.DataFrame.from_records(records)


def test_b_d_choice_file_validates_and_is_rederived(tmp_path) -> None:
    check = _script("check_layer_choice")
    run_id = "20261029-000000-T11-qwen1.5b-mwe-s11"
    for peak, seed in ((17, 0), (9, 1), (24, 2)):
        rows = sweep_metrics(np.random.default_rng(seed), peak)
        choice = select_swept_layer(rows, QWEN, CFG)
        again = check.rederive(rows, CFG)
        assert (again["layer"], again["variant"], again["near_tie"]) == (
            choice.layer, choice.closed_form_variant, choice.near_tie
        )
        metrics = RunPaths.of(tmp_path, run_id, CFG).metrics
        metrics.parent.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(metrics, index=False)
        path = write_layer_choice(
            tmp_path / "layer_choice.json", {QWEN: choice.to_json(HELD_OUT, run_id, list(SEEDS), QWEN_BLOCKS)}
        )
        validate_layer_choice(path, CFG)
        entry = json.loads(path.read_text(encoding="utf-8"))[QWEN]
        assert 1 <= entry["layer"] <= QWEN_BLOCKS
        assert check.check_model(QWEN, entry, tmp_path, CFG) == []
    entry["layer"] = entry["layer"] - 1
    assert any("re-derived" in problem for problem in check.check_model(QWEN, entry, tmp_path, CFG))


def test_validator_rejects_bad_entries(tmp_path) -> None:
    rows = sweep_metrics(np.random.default_rng(3), 14)
    good = select_swept_layer(rows, QWEN, CFG).to_json(HELD_OUT, "r", list(SEEDS), QWEN_BLOCKS)
    path = tmp_path / "layer_choice.json"
    bad_cases = (
        {"layer": 0},
        {"layer": QWEN_BLOCKS + 1},
        {"closed_form_variant": "mm"},
        {"n_blocks": 24},
        {"held_out_concepts": HELD_OUT[:-1]},
        {"mean_auroc_by_layer": {"1": good["mean_auroc_by_layer"]["1"]}},
    )
    for change in bad_cases:
        path.write_text(json.dumps({QWEN: {**good, **change}}), encoding="utf-8")
        with pytest.raises(SchemaError):
            validate_layer_choice(path, CFG)


def test_incomplete_sweep_is_refused_and_merge_keeps_other_models(tmp_path) -> None:
    rows = sweep_metrics(np.random.default_rng(4), 14)
    with pytest.raises(LayerError, match="incomplete"):
        select_swept_layer(rows.iloc[1:], QWEN, CFG)
    path = tmp_path / "layer_choice.json"
    write_layer_choice(path, {"qwen0.5b": {"layer": 12}})
    write_layer_choice(path, {QWEN: {"layer": 17}}, merge=True)
    assert json.loads(path.read_text(encoding="utf-8")) == {"qwen0.5b": {"layer": 12}, QWEN: {"layer": 17}}


def _log() -> logging.Logger:
    return logging.getLogger("t11-test")
