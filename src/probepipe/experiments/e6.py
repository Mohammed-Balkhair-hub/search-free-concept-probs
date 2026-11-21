"""E6: cross-dataset transfer of a probe and its threshold (Task T22).

    plan = E6Plan.from_config(cfg)
    rows = evaluate_pair(inputs, pair, estimator, seed, plan, cfg, swept_layer=..., run_id=..., git_commit=...)

For one (source → target pair, estimator, seed): β is fitted on the source fit
split (the first n/2 items by `fit_rank`, n from `experiment_plans.E6.n_train`),
θ is set by `pct` under `target_fpr` on the source `thr` split, and the same
probe is evaluated on two test splits of the same seed:

- the **source** test split, the in-distribution reference
  (`dataset` = `fit_dataset` = source);
- the **target** test split, the transferred probe
  (`dataset` = target, `fit_dataset` = source).

Each evaluation writes the threshold-free `auroc` and, under the plan's
threshold, `recall_at_target`, `achieved_fpr` and `thr_negatives` (the negatives
of the source `thr` split θ was set on). The fit uses the same code path as the
T09 runner (`select_parts`, `fit_direction`, the stored float32 β), so the
in-distribution rows reproduce E3's rows of the same n and seed exactly
(T22 acceptance test (c), `check_reference`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from probepipe.directions import get_estimator
from probepipe.metrics import achieved_fpr, auroc, recall_at_target, thr_negatives
from probepipe.pipeline import PipelineInputs, Setting, ThresholdSpec
from probepipe.pipeline.layers import resolve_layer
from probepipe.pipeline.probe import score, stored_beta
from probepipe.pipeline.runner import fit_direction, select_parts
from probepipe.thresholds import all_thresholds, rule_order

PLAN = "E6"
NONE = "none"
AUROC = "auroc"
_REFERENCE_METRICS = (AUROC, "recall_at_target", "achieved_fpr", "thr_negatives")


class E6Error(Exception):
    """Raised when the E6 plan, a source split or the E3 reference check fails."""


@dataclass(frozen=True)
class Endpoint:
    """One side of a transfer pair: a dataset and the concept used from it."""

    dataset: str
    concept: str


@dataclass(frozen=True)
class Pair:
    source: Endpoint
    target: Endpoint


@dataclass(frozen=True)
class E6Plan:
    """What `experiment_plans.E6` asks for."""

    experiment: str
    task_id: str
    model: str
    pairs: tuple[Pair, ...]
    estimators: tuple[str, ...]
    layer_rule: str
    n_train: Mapping[str, int]
    seeds: tuple[int, ...]
    spec: ThresholdSpec
    eval_split: str
    target_metrics: tuple[str, ...]
    reference_runs: Mapping[str, str]
    reference_seeds: tuple[int, ...]
    reference_tolerance: float

    @classmethod
    def from_config(cls, cfg: DictConfig) -> E6Plan:
        spec = cfg.experiment_plans[PLAN]
        if spec.mwe_transfer_concept is not None:
            raise E6Error("an MWE transfer concept is set, but no MWE pair is defined (T22 step 1)")
        pairs = []
        for source, target in spec.pairs:
            if str(source) == str(target):
                raise E6Error(f"pair {source} → {target} is not a transfer")
            if str(source) not in spec.n_train:
                raise E6Error(f"no n_train for source {source}")
            pairs.append(Pair(_endpoint(cfg, str(source)), _endpoint(cfg, str(target))))
        threshold = ThresholdSpec(str(spec.threshold_rule), str(spec.objective), str(spec.threshold_split))
        threshold.check(cfg)
        if threshold.split != str(cfg.splits.names.thr):
            raise E6Error("E6 sets θ on the source thr split (T22 step 2)")
        if str(spec.eval_split) != str(cfg.splits.names.test):
            raise E6Error("E6 evaluates on the test splits (T22 step 2)")
        unknown = {str(name) for name in spec.estimators} - {str(name) for name in cfg.directions.names}
        if unknown:
            raise E6Error(f"unknown estimators {sorted(unknown)}")
        return cls(
            experiment=str(spec.experiment),
            task_id=str(spec.task_id),
            model=str(spec.model),
            pairs=tuple(pairs),
            estimators=tuple(str(name) for name in spec.estimators),
            layer_rule=str(spec.layer_rule),
            n_train={str(key): int(value) for key, value in spec.n_train.items()},
            seeds=tuple(int(seed) for seed in spec.seeds),
            spec=threshold,
            eval_split=str(spec.eval_split),
            target_metrics=tuple(str(name) for name in spec.target_metrics),
            reference_runs={str(key): str(value) for key, value in spec.reference_runs.items()},
            reference_seeds=tuple(int(seed) for seed in spec.reference_seeds),
            reference_tolerance=float(spec.reference_tolerance),
        )

    def datasets(self) -> list[str]:
        """Every dataset a pair reads, in first-use order."""
        out: list[str] = []
        for pair in self.pairs:
            for end in (pair.source, pair.target):
                if end.dataset not in out:
                    out.append(end.dataset)
        return out


def _endpoint(cfg: DictConfig, dataset: str) -> Endpoint:
    """A single-concept dataset (Section 2.2: its concept is its own name)."""
    if "items_per_concept" in cfg.datasets[dataset]:
        raise E6Error(f"{dataset} has several concepts; an E6 endpoint needs one (T22 step 1)")
    return Endpoint(dataset, dataset)


def source_setting(plan: E6Plan, pair: Pair, estimator: str, seed: int, layer: int) -> Setting:
    """The setting the probe is fitted in: the source dataset, its n, the plan's layer."""
    return Setting(
        experiment=plan.experiment,
        task_id=plan.task_id,
        model=plan.model,
        dataset=pair.source.dataset,
        concept=pair.source.concept,
        layer=layer,
        layer_rule=plan.layer_rule,
        estimator=estimator,
        n_target=int(plan.n_train[pair.source.dataset]),
        seed=seed,
    )


def require_certifiable(negatives: int, pair: Pair, seed: int, cfg: DictConfig) -> None:
    """T22 acceptance test (a): θ is set on a source thr split with enough negatives (Section 3.2)."""
    floor = int(cfg.splits.certifiable_thr_negatives)
    if negatives < floor:
        raise E6Error(
            f"{pair.source.dataset} seed {seed}: thr split has {negatives} negatives, fewer than {floor}"
        )


def evaluate_pair(
    inputs: Mapping[str, PipelineInputs],
    pair: Pair,
    estimator: str,
    seed: int,
    plan: E6Plan,
    cfg: DictConfig,
    *,
    swept_layer: int | None,
    run_id: str,
    git_commit: str,
    certify: bool = True,
    log: logging.Logger | None = None,
) -> list[tuple[dict, str, float]]:
    """The E6 metrics rows of one probe: the in-distribution and the transferred evaluation."""
    log = log or logging.getLogger(__name__)
    names = cfg.splits.names
    source_inputs = inputs[pair.source.dataset]
    layer = resolve_layer(plan.layer_rule, source_inputs.n_blocks, cfg, swept_layer)
    setting = source_setting(plan, pair, estimator, seed, layer)
    parts = select_parts(source_inputs, setting, cfg, log)
    fit, thr, test = parts[str(names.fit)], parts[str(names.thr)], parts[str(names.test)]
    if certify:
        require_certifiable(thr_negatives(thr.y), pair, seed, cfg)

    direction = fit_direction(get_estimator(estimator, cfg), fit, seed)
    if direction.jittered:
        log.warning("E6 %s → %s %s seed %s: Cholesky jitter was needed", pair.source.dataset, pair.target.dataset, estimator, seed)
    beta = stored_beta(direction)
    thetas = all_thresholds(score(thr.x, beta), thr.y, plan.spec.objective, cfg)
    theta = float(thetas[rule_order(cfg).index(plan.spec.rule)])

    target_setting = Setting(
        experiment=plan.experiment, task_id=plan.task_id, model=plan.model, dataset=pair.target.dataset,
        concept=pair.target.concept, layer=layer, layer_rule=plan.layer_rule, estimator=estimator,
        n_target=int(cfg.pipeline.unset_index), seed=seed, fit_dataset=pair.source.dataset,
    )
    target_inputs = inputs[pair.target.dataset]
    if target_inputs.hidden_size != source_inputs.hidden_size:
        raise E6Error("source and target caches come from models of different width")
    target = select_parts(target_inputs, target_setting, cfg, log)[str(names.test)]

    common = {
        "experiment": plan.experiment,
        "task_id": plan.task_id,
        "run_id": run_id,
        "git_commit": git_commit,
        "model": plan.model,
        "layer": int(layer),
        "layer_rule": plan.layer_rule,
        "estimator": estimator,
        "lambda": float(direction.lam),
        "n_train": int(direction.n_train),
        "n_target": int(setting.n_target),
        "fit_dataset": pair.source.dataset,
        "seed": int(seed),
    }
    negatives = float(thr_negatives(thr.y))
    rows = []
    for end, part in ((pair.source, test), (pair.target, target)):
        s = score(part.x, beta)
        place = {**common, "dataset": end.dataset, "concept": end.concept}
        rows.append((_columns(place, None, plan.eval_split, part.y, cfg), AUROC, auroc(part.y, s)))
        for metric in plan.target_metrics:
            value = negatives if metric == "thr_negatives" else _thresholded(metric, part.y, s, theta)
            rows.append((_columns(place, plan.spec, plan.eval_split, part.y, cfg), metric, value))
    return rows


def _thresholded(metric: str, y: np.ndarray, s: np.ndarray, theta: float) -> float:
    if metric == "recall_at_target":
        return recall_at_target(y, s, theta)
    if metric == "achieved_fpr":
        return achieved_fpr(y, s, theta)
    raise E6Error(f"no E6 value for {metric}")


def _columns(place: dict, spec: ThresholdSpec | None, eval_split: str, y: np.ndarray, cfg: DictConfig) -> dict:
    """The Section 2.4.5 setting columns of one metrics row (real labels only)."""
    row = dict(place)
    row.update(
        threshold_rule=spec.rule if spec else NONE,
        threshold_split=spec.split if spec else NONE,
        objective=spec.objective if spec else NONE,
        label_mode=str(cfg.pipeline.real_labels),
        repetition=int(cfg.pipeline.unset_index),
        eval_split=eval_split,
        n_pos_eval=int(np.sum(y == 1)),
        n_neg_eval=int(np.sum(y == 0)),
    )
    return row


def reference_rows(e6: pd.DataFrame) -> pd.DataFrame:
    """The in-distribution rows of an E6 metrics table (`dataset` = `fit_dataset`)."""
    return e6[e6["dataset"] == e6["fit_dataset"]]


def check_reference(
    e6: pd.DataFrame, e3: Mapping[str, pd.DataFrame], plan: E6Plan, cfg: DictConfig, strict: bool = True
) -> pd.DataFrame:
    """T22 acceptance test (c): in-distribution rows equal E3's rows of the same n and seed.

    `e3` maps each source dataset to its E3 metrics table. Returns one row per
    compared value with both values. Raises if any value is missing, and, with
    `strict`, if any differs by more than `reference_tolerance` (without
    `strict` the caller writes the table first and decides).
    """
    keys = ["estimator", "seed", "threshold_rule", "threshold_split", "objective", "eval_split", "metric"]
    out = []
    for dataset, frame in e3.items():
        mine = reference_rows(e6)
        mine = mine[(mine["dataset"] == dataset) & mine["seed"].isin(plan.reference_seeds)]
        if mine.empty:
            raise E6Error(f"no in-distribution E6 rows for {dataset} at the reference seeds")
        theirs = frame[
            (frame["dataset"] == dataset)
            & (frame["n_target"] == int(plan.n_train[dataset]))
            & (frame["label_mode"] == str(cfg.pipeline.real_labels))
            & frame["seed"].isin(plan.reference_seeds)
            & frame["estimator"].isin(plan.estimators)
            & frame["metric"].isin(_REFERENCE_METRICS)
            & (frame["eval_split"] == plan.eval_split)
        ]
        theirs = theirs[(theirs["threshold_rule"] == NONE) | (
            (theirs["threshold_rule"] == plan.spec.rule)
            & (theirs["threshold_split"] == plan.spec.split)
            & (theirs["objective"] == plan.spec.objective)
        )]
        mine = mine[mine["metric"].isin(_REFERENCE_METRICS)]
        joined = mine[keys + ["value"]].merge(theirs[keys + ["value"]], on=keys, how="left", suffixes=("_e6", "_e3"))
        if joined["value_e3"].isna().any():
            missing = joined[joined["value_e3"].isna()][keys].head().to_dict("records")
            raise E6Error(f"E3 has no value for {dataset}: {missing}")
        joined.insert(0, "dataset", dataset)
        out.append(joined)
    table = pd.concat(out, ignore_index=True)
    table["difference"] = (table["value_e6"] - table["value_e3"]).abs()
    worst = float(table["difference"].max())
    if strict and worst > plan.reference_tolerance:
        raise E6Error(f"in-distribution rows differ from E3 by up to {worst:.3g} (> {plan.reference_tolerance})")
    return table
