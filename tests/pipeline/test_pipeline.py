"""Task T09: the pipeline runner, probe files and the restartable driver.

Acceptance tests (a)–(d) run on a synthetic cache in the Section 2.3 layout
(`pipeline_data.py`); (e) needs the TinyLlama development cache and is skipped
without it.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from pipeline_data import CACHE, CONCEPTS, DATASET, MODEL, build_root

from probepipe.config.loader import load_config, repo_root
from probepipe.extract.cache import cache_paths
from probepipe.gates import ShuffledLabelLeakError
from probepipe.metrics import auroc
from probepipe.pipeline import (
    InputError,
    PipelineInputs,
    Plan,
    RunPaths,
    Setting,
    ThresholdSpec,
    load_probe,
    metric_layout,
    probe_path,
    probe_stem,
    run_plan,
    run_setting,
    select_swept_layer,
)
from probepipe.pipeline.layers import resolve_layer
from probepipe.pipeline.runner import select_parts
from probepipe.schemas import validate_gate, validate_metrics
from probepipe.thresholds import all_thresholds

CFG = load_config()
RUN_ID = "20261028-000000-T09-tinyllama-mwe-s11"
COMMIT = "abc1234"
ESTIMATORS = ("mm", "lw", "oas", "cvlr", "copylr")
THRESHOLDS = tuple(ThresholdSpec.parse(text, CFG) for text in CFG.experiment_plans.T09_dev.thresholds)
# Timing is measured, not computed, so it is the one metric that differs between two runs.
TIMING = "fit_seconds"


def small_plan(**changes) -> Plan:
    plan = Plan(
        name="test",
        experiment="E1",
        task_id="T09",
        model=MODEL,
        dataset=DATASET,
        cache=CACHE,
        concepts=CONCEPTS,
        n_target=1000,
        estimators=ESTIMATORS,
        layer_rules=("copied",),
        seeds=(11,),
        eval_splits=("thr", "test"),
        thresholds=THRESHOLDS,
        repetitions=int(CFG.gates.random_label.repetitions),
        copylr_lambda=1.0,
    )
    return dataclasses.replace(plan, **changes)


def setting(estimator: str = "lw", concept: str = CONCEPTS[0], **changes) -> Setting:
    values = dict(
        experiment="E1", task_id="T09", model=MODEL, dataset=DATASET, concept=concept,
        layer=resolve_layer("copied", int(CFG.models[MODEL].blocks), CFG), layer_rule="copied",
        estimator=estimator, n_target=1000, seed=11,
    )
    values.update(changes)
    return Setting(**values)


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("pipeline")
    build_root(path, CFG)
    return path


@pytest.fixture(scope="module")
def inputs(root) -> PipelineInputs:
    return PipelineInputs(CFG, root, MODEL, DATASET, CACHE, check_registry=False)


@pytest.fixture(scope="module")
def full_run(root, inputs):
    """One run of the small plan, all five estimators, both concepts."""
    plan = small_plan()
    settings = plan.settings(CFG, inputs.n_blocks)
    summary = run_plan(inputs, plan, settings, CFG, run_id=RUN_ID, git_commit=COMMIT, root=root, progress=False)
    return plan, settings, summary, RunPaths.of(root, RUN_ID, CFG)


def without_timing(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows sorted by identity, timing values masked."""
    frame = frame.copy()
    frame.loc[frame["metric"] == TIMING, "value"] = np.nan
    identity = [column for column in frame.columns if column != "value"]
    return frame.sort_values(identity, kind="mergesort").reset_index(drop=True)


def test_a_end_to_end_files_validate(full_run) -> None:
    plan, settings, summary, paths = full_run
    validate_metrics(paths.metrics)
    validate_gate(paths.gate)
    metrics = pd.read_parquet(paths.metrics)
    assert summary.ran == len(settings) == len(CONCEPTS) * len(ESTIMATORS)
    assert len(metrics) == len(settings) * len(metric_layout(plan, CFG))
    real = metrics[metrics["label_mode"] == "real"]
    assert set(real["metric"]) == {str(name) for name in CFG.metrics.names}
    # NaN only where Section 3.6 / 3.5 define it: λ for mm.
    missing = metrics[metrics["value"].isna()]
    assert set(missing["metric"]) <= {"lambda_used"} and set(missing["estimator"]) <= {"mm"}
    shuffled = metrics[metrics["label_mode"] == "shuffled"]
    assert sorted(shuffled["repetition"].unique()) == list(range(plan.repetitions))
    assert shuffled["value"].between(float(CFG.gates.random_label.leak_low), float(CFG.gates.random_label.leak_high)).all()
    gates = pd.read_parquet(paths.gate)
    canonical = gates[gates["sweep_point"] == 0]
    expected = {"signal": len(settings), "random_label": len(settings), "surface": len(CONCEPTS)}
    assert canonical.groupby("gate").size().to_dict() == expected
    assert (canonical[canonical["gate"] != "surface"]["decision"] == "pass").all()


def test_b_same_setting_twice_gives_identical_values(root, inputs) -> None:
    plan = small_plan()
    for estimator in ("lw", "cvlr"):
        first = run_setting(inputs, setting(estimator), plan, CFG, run_id="b1", git_commit=COMMIT, root=root)
        second = run_setting(inputs, setting(estimator), plan, CFG, run_id="b1", git_commit=COMMIT, root=root)
        assert [(row, metric) for row, metric, _ in first.rows] == [(row, metric) for row, metric, _ in second.rows]
        for (_, metric, a), (_, _, b) in zip(first.rows, second.rows):
            if metric != TIMING:
                assert a == b or (np.isnan(a) and np.isnan(b)), metric
        assert np.array_equal(first.direction.beta, second.direction.beta)
        pd.testing.assert_frame_equal(first.gates, second.gates)


def test_c_probe_reloads_and_reproduces_test_auroc(full_run, root, inputs) -> None:
    plan, settings, _, paths = full_run
    metrics = pd.read_parquet(paths.metrics)
    for s in settings:
        path = probe_path(root, RUN_ID, probe_stem(s.concept, s.estimator, s.layer, s.n_target, s.seed, CFG), CFG)
        probe = load_probe(path)
        test = select_parts(inputs, s, CFG, _log())["test"]
        thr = select_parts(inputs, s, CFG, _log())["thr"]
        stored = metrics[
            (metrics["concept"] == s.concept) & (metrics["estimator"] == s.estimator) & (metrics["metric"] == "auroc")
            & (metrics["eval_split"] == "test") & (metrics["label_mode"] == "real")
        ]["value"]
        assert len(stored) == 1
        assert abs(auroc(test.y, probe.score(test.x)) - float(stored.iloc[0])) <= float(CFG.metrics.test_atol_float64)
        recomputed = all_thresholds(probe.score(thr.x), thr.y, "target_fpr", CFG).astype(np.float32)
        np.testing.assert_array_equal(probe.theta, recomputed)
        assert probe.metadata["n_target"] == str(s.n_target)
        assert probe.metadata["theta_split"] == "thr"
        if s.estimator == "cvlr":
            assert path.with_name(path.stem + str(CFG.probe.cv_grid_suffix)).is_file()
        if s.estimator in ("cvlr", "copylr"):
            assert path.with_name(path.stem + str(CFG.probe.model_suffix)).is_file()
            assert probe.scale_mean is not None


def test_d_restart_after_deleting_half_the_rows(full_run, root, inputs) -> None:
    plan, settings, _, paths = full_run
    before_metrics = pd.read_parquet(paths.metrics)
    before_gates = pd.read_parquet(paths.gate)
    damaged = before_metrics.iloc[::2]
    damaged.to_parquet(paths.metrics, index=False)
    before_gates.iloc[: len(before_gates) // 2].to_parquet(paths.gate, index=False)
    summary = run_plan(inputs, plan, settings, CFG, run_id=RUN_ID, git_commit=COMMIT, root=root, progress=False)
    assert summary.ran == len(settings) and summary.removed_metric_rows == len(damaged)
    after_metrics = pd.read_parquet(paths.metrics)
    validate_metrics(paths.metrics)
    validate_gate(paths.gate)
    pd.testing.assert_frame_equal(without_timing(before_metrics), without_timing(after_metrics))
    key = [column for column in before_gates.columns]
    pd.testing.assert_frame_equal(
        before_gates.sort_values(key).reset_index(drop=True),
        pd.read_parquet(paths.gate).sort_values(key).reset_index(drop=True),
    )
    again = run_plan(inputs, plan, settings, CFG, run_id=RUN_ID, git_commit=COMMIT, root=root, progress=False)
    assert again.ran == 0 and again.skipped == len(settings)


def test_crash_between_gate_and_metrics_writes_leaves_no_duplicates(root, inputs) -> None:
    plan = small_plan(concepts=CONCEPTS[:1], estimators=("mm",))
    settings = plan.settings(CFG, inputs.n_blocks)
    run_id = "crash"
    run_plan(inputs, plan, settings, CFG, run_id=run_id, git_commit=COMMIT, root=root, progress=False)
    paths = RunPaths.of(root, run_id, CFG)
    gates = pd.read_parquet(paths.gate)
    paths.metrics.unlink()
    run_plan(inputs, plan, settings, CFG, run_id=run_id, git_commit=COMMIT, root=root, progress=False)
    assert len(pd.read_parquet(paths.gate)) == len(gates)


def test_shuffled_label_mode_reproduces_the_gate_repetition(root, inputs) -> None:
    plan = small_plan()
    for estimator in ("lw", "cvlr"):
        real = run_setting(inputs, setting(estimator), plan, CFG, run_id="s", git_commit=COMMIT, root=root)
        gate_values = real.gate_results["random_label"].shuffled_aurocs
        for repetition in (0, 2):
            alone = run_setting(
                inputs, setting(estimator, label_mode="shuffled", repetition=repetition), plan, CFG,
                run_id="s", git_commit=COMMIT, root=root,
            )
            ((row, metric, value),) = alone.rows
            assert (metric, row["repetition"], row["eval_split"]) == ("auroc", repetition, "thr")
            assert value == pytest.approx(gate_values[repetition], abs=float(CFG.metrics.test_atol_float64))


def test_cvlr_gate_refit_reuses_the_chosen_lambda_and_scaling(root, inputs, monkeypatch) -> None:
    from probepipe.baselines import logistic

    seen = []
    original = logistic._fit_logistic

    def spy(x, labels, lam, scaling, settings):
        seen.append((lam, scaling))
        return original(x, labels, lam, scaling, settings)

    monkeypatch.setattr(logistic, "_fit_logistic", spy)
    out = run_setting(inputs, setting("cvlr"), small_plan(), CFG, run_id="cv", git_commit=COMMIT, root=root)
    chosen = (out.direction.lam, str(out.direction.details["scaling"]))
    # The CV grid runs in joblib workers, which the spy does not see; in this
    # process come the real-label refit and one fixed fit per shuffled repetition.
    fits = 1 + small_plan().repetitions
    assert len(seen) >= fits
    assert seen[-fits:] == [chosen] * fits


def test_short_concept_trains_on_all_its_fit_rows(tmp_path) -> None:
    build_root(tmp_path, CFG, items={CONCEPTS[0]: 500, CONCEPTS[1]: 300})
    local = PipelineInputs(CFG, tmp_path, MODEL, DATASET, CACHE, check_registry=False)
    plan = small_plan(gates=False, write_probes=False)
    short = run_setting(local, setting("mm", CONCEPTS[1]), plan, CFG, run_id="n", git_commit=COMMIT, root=tmp_path)
    fit_items = 150
    row = short.rows[0][0]
    assert (row["n_train"], row["n_target"]) == (2 * fit_items, 1000)
    small = select_parts(local, setting("mm", CONCEPTS[0], n_target=100), CFG, _log())["fit"]
    large = select_parts(local, setting("mm", CONCEPTS[0], n_target=400), CFG, _log())["fit"]
    assert len(small.y) == 100 and len(large.y) == 400
    assert set(small.items) <= set(large.items)


def test_leak_detector_stops_the_batch(root, inputs) -> None:
    tight = OmegaConf.to_container(CFG, resolve=True)
    tight["gates"]["random_label"]["leak_low"] = 0.4999
    tight["gates"]["random_label"]["leak_high"] = 0.5001
    cfg = OmegaConf.create(tight)
    plan = small_plan(concepts=CONCEPTS[:1], estimators=("mm",))
    with pytest.raises(ShuffledLabelLeakError):
        run_plan(inputs, plan, plan.settings(cfg, inputs.n_blocks), cfg, run_id="leak", git_commit=COMMIT, root=root, progress=False)
    assert not RunPaths.of(root, "leak", cfg).metrics.exists()


def test_inputs_reject_a_wrong_revision_and_a_reordered_cache(tmp_path) -> None:
    build_root(tmp_path, CFG, revision="0" * 40)
    with pytest.raises(InputError, match="model_revision"):
        PipelineInputs(CFG, tmp_path, MODEL, DATASET, CACHE, check_registry=False)
    other = tmp_path / "reordered"
    rows = build_root(other, CFG)
    reversed_rows = rows.iloc[::-1].reset_index(drop=True)
    from pipeline_data import activations, write_cache

    cache, _ = cache_paths(CFG, other, MODEL, CACHE)
    write_cache(cache, reversed_rows, activations(reversed_rows, int(CFG.models[MODEL].blocks), seed=3), CFG)
    with pytest.raises(InputError, match="row order"):
        PipelineInputs(CFG, other, MODEL, DATASET, CACHE, check_registry=False)


def test_plans_from_config() -> None:
    dev = Plan.from_config(CFG, "T09_dev")
    assert dev.concepts == tuple(str(name) for name in CFG.extract.dev_concepts)
    assert len(dev.settings(CFG, int(CFG.models[MODEL].blocks), swept_layer=9)) == 2 * 2 * 5 * 3
    assert dev.sweep is not None and dev.sweep.eval_splits == ("thr",)
    assert len(dev.sweep.settings(CFG, int(CFG.models[MODEL].blocks))) == 22 * 6 * 3 * 3
    e1 = Plan.from_config(CFG, "E1")
    assert len(e1.concepts) == int(CFG.concepts.n_results)
    assert e1.thresholds == (ThresholdSpec("pct", "target_fpr", "thr"),)
    assert len(e1.settings(CFG, int(CFG.models["qwen1.5b"].blocks), swept_layer=14)) == 960
    halud = dataclasses.replace(e1, dataset="halud", concepts=("halud",), estimators=("lw", "copylr"))
    assert {s.estimator for s in halud.settings(CFG, 28, swept_layer=14)} == {"lw"}


def test_select_swept_layer_rule() -> None:
    def frame(values: dict[tuple[int, str], float]) -> pd.DataFrame:
        records = [
            {"model": MODEL, "layer_rule": "sweep", "metric": "auroc", "label_mode": "real", "eval_split": "thr",
             "layer": layer, "estimator": estimator, "value": value}
            for (layer, estimator), value in values.items()
        ]
        return pd.DataFrame.from_records(records)

    clear = frame({(1, "lw"): 0.7, (1, "oas"): 0.7, (2, "lw"): 0.9, (2, "oas"): 0.8, (3, "lw"): 0.7, (3, "oas"): 0.9})
    choice = select_swept_layer(clear, MODEL, CFG)
    assert (choice.layer, choice.closed_form_variant, choice.near_tie) == (2, "lw", False)
    near = frame({(4, "lw"): 0.900, (4, "oas"): 0.900, (5, "lw"): 0.903, (5, "oas"): 0.903})
    choice = select_swept_layer(near, MODEL, CFG)
    assert (choice.layer, choice.near_tie) == (4, True)
    tied = frame({(1, "lw"): 0.8, (1, "oas"): 0.8})
    assert select_swept_layer(tied, MODEL, CFG).closed_form_variant == "lw"


DEV_CACHE = repo_root() / str(CFG.extract.cache_dirname) / MODEL / "mwe_dev.h5"


@pytest.mark.skipif(not DEV_CACHE.is_file(), reason="needs the TinyLlama development cache (T03)")
def test_e_fit_split_threshold_inflates_achieved_fpr_for_cvlr() -> None:
    root = repo_root()
    dev = PipelineInputs(CFG, root, MODEL, DATASET, "mwe_dev", check_registry=False)
    plan = small_plan(cache="mwe_dev", concepts=tuple(str(c) for c in CFG.extract.dev_concepts), gates=False, write_probes=False)
    inflated = {}
    for concept in plan.concepts:
        out = run_setting(dev, setting("cvlr", concept), plan, CFG, run_id="e", git_commit=COMMIT, root=root)
        fpr = {
            row["threshold_split"]: value
            for row, metric, value in out.rows
            if metric == "achieved_fpr" and row["eval_split"] == "test" and row["threshold_rule"] == "pct"
        }
        inflated[concept] = fpr
    print(inflated)
    assert any(values["fit"] > values["thr"] for values in inflated.values())


def _log():
    import logging

    return logging.getLogger("test.pipeline")
