"""One pipeline setting, steps 2–9 of Task T09.

    output = run_setting(inputs, setting, plan, cfg, run_id=..., git_commit=..., root=...)

For one (concept, layer, estimator, n, seed): select the rows (fit rows by
`fit_rank`, Section 3.4), apply the label mode, fit the estimator on the fit
rows, score fit, thr and test with the stored float32 β, set θ for every
threshold of the plan, run the three gates on the thr split (Section 5), and
compute the Section 3.7 metrics on the plan's evaluation splits. The metrics
are returned as rows laid out by `metric_layout`, which the driver also uses to
know when a setting is complete.

Label modes. `real` is the normal fit; its random-label gate refits the same
estimator on five within-item shuffles (Section 5.3), and each repetition's
thr AUROC is also returned as a `label_mode = shuffled` metrics row with its
`repetition`. `shuffled` (with a repetition) fits and evaluates on that one
shuffle alone, as a stand-alone control: the shuffle is drawn over the fit and
thr items exactly as the gate draws it, and `cvlr` keeps the λ and scaling it
chooses on the real labels, so it reproduces the gate's value for that
repetition; only thr is evaluated, because test labels are never shuffled.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

import probepipe.baselines  # noqa: F401  registers cvlr and copylr
from probepipe.baselines import CopiedLogistic, save_model, write_cv_grid
from probepipe.directions import Direction, DirectionEstimator, get_estimator
from probepipe.gates import (
    GateResult,
    concat_gate_rows,
    random_label_gate,
    signal_gate,
    sweep,
    to_gate_rows,
    within_item_shuffle,
)
from probepipe.metrics import (
    achieved_fpr,
    auroc,
    auroc_shuffled,
    balanced_acc,
    recall_at_target,
    selectivity,
    thr_negatives,
)
from probepipe.pipeline.inputs import POSITION, PipelineInputs
from probepipe.pipeline.probe import probe_path, probe_stem, save_probe, score, stored_beta
from probepipe.pipeline.settings import COPYLR, S1, Plan, PlanError, Setting, ThresholdSpec
from probepipe.thresholds import TARGET_FPR, all_thresholds, rule_order

CVLR = "cvlr"
NONE = "none"
# Metrics that do not depend on a threshold, in output order.
_PLAIN = ("auroc", "lambda_used", "fit_seconds", "n_train_rows")
# Metrics that need the real-label gates; computed on thr only, where the gates run.
_GATED = ("selectivity", "auroc_shuffled", "surface_auroc")
_TARGET = ("recall_at_target", "achieved_fpr", "thr_negatives")
_BALANCED = ("balanced_acc", "thr_negatives")


@dataclass(frozen=True)
class LayoutEntry:
    """One metrics row of a setting: where it is evaluated, under which threshold, which metric."""

    eval_split: str
    metric: str
    spec: ThresholdSpec | None = None
    label_mode: str = "real"
    repetition: int = -1


def metric_layout(plan: Plan, cfg: DictConfig, label_mode: str | None = None) -> list[LayoutEntry]:
    """The metrics rows one setting of `plan` writes, in order.

    Per evaluation split: the threshold-free metrics; on thr, the gate metrics
    and one `auroc` row per shuffled repetition (real label mode with gates);
    then, per threshold spec, the metrics of its objective.
    """
    pipe = cfg.pipeline
    real = str(pipe.real_labels)
    shuffled = str(pipe.shuffled_labels)
    thr = str(cfg.splits.names.thr)
    label_mode = real if label_mode is None else label_mode
    if label_mode == shuffled:
        return [LayoutEntry(thr, "auroc", label_mode=shuffled, repetition=0)]
    out = []
    for split in plan.eval_splits:
        out += [LayoutEntry(split, name) for name in _PLAIN]
        if plan.gates and split == thr:
            out += [LayoutEntry(split, name) for name in _GATED]
            out += [
                LayoutEntry(split, "auroc", label_mode=shuffled, repetition=repetition)
                for repetition in range(plan.repetitions)
            ]
        for spec in plan.thresholds:
            names = _TARGET if spec.objective == TARGET_FPR else _BALANCED
            out += [LayoutEntry(split, name, spec) for name in names]
    return out


@dataclass
class SettingOutput:
    """What one setting produced."""

    setting: Setting
    rows: list[tuple[dict, str, float]]
    gates: pd.DataFrame
    direction: Direction
    probe: Path | None = None
    gate_results: dict[str, GateResult] = field(default_factory=dict)


@dataclass(frozen=True)
class _Part:
    """The rows of one split of a setting."""

    x: np.ndarray
    y: np.ndarray
    items: np.ndarray
    folds: np.ndarray


class _FixedLogistic(CopiedLogistic):
    """`cvlr`'s refit at a fixed λ and scaling, for the random-label gate (Section 5.3).

    Section 5.3 reuses the λ and scaling chosen on the real labels, with no
    second cross-validation. T08's `CopiedLogistic` fits once at a given λ but
    always with raw scaling; this sets the scaling too.
    """

    name = CVLR

    def __init__(self, cfg: DictConfig, lam: float, scaling: str) -> None:
        super().__init__(cfg, lam=lam)
        self.scaling = scaling


def make_estimator(name: str, plan: Plan, cfg: DictConfig) -> DirectionEstimator:
    """The plan's estimator; `copylr` takes the plan's stand-in λ when one is set (development only)."""
    if name == COPYLR and plan.copylr_lambda is not None:
        return CopiedLogistic(cfg, lam=plan.copylr_lambda)
    return get_estimator(name, cfg)


def fit_direction(estimator: DirectionEstimator, part: _Part, seed: int) -> Direction:
    if getattr(estimator, "needs_cv_fold", False):
        return estimator.fit(part.x, part.y, part.items, seed, cv_fold=part.folds)
    return estimator.fit(part.x, part.y, part.items, seed)


def gate_refit(direction: Direction, estimator: DirectionEstimator, cfg: DictConfig, seed: int):
    """`refit(x, y, items) -> β` with the real-label hyperparameters bound (Section 5.3)."""
    if direction.estimator == CVLR:
        bound = _FixedLogistic(cfg, direction.lam, str(direction.details["scaling"]))
    elif direction.estimator == COPYLR:
        bound = CopiedLogistic(cfg, lam=direction.lam)
    else:
        bound = estimator

    def refit(x: np.ndarray, y: np.ndarray, items: np.ndarray) -> np.ndarray:
        return bound.fit(x, y, items, seed).beta

    return refit


def select_parts(
    inputs: PipelineInputs,
    setting: Setting,
    cfg: DictConfig,
    log: logging.Logger,
    with_test: bool = True,
) -> dict[str, _Part]:
    """The fit, thr and test rows of a setting; fit rows are the first n/2 items by `fit_rank`.

    A concept with fewer fit items than n/2 uses all of them (Section 9, issue 9.1.13).
    With `with_test` false the test rows are not read at all (the layer sweep, T11 (a)).
    """
    names = cfg.splits.names
    table = inputs.concept_rows(setting.concept, setting.seed)
    slab = inputs.layer(setting.layer)
    fit = table["split"] == str(names.fit)
    if setting.n_target != int(cfg.pipeline.unset_index):
        wanted = setting.n_target // 2
        available = int(table.loc[fit, "item_id"].nunique())
        if available < wanted:
            log.info("concept %s has %s fit items, fewer than n/2 = %s; all are used", setting.concept, available, wanted)
        fit &= table["fit_rank"] < wanted
    masks = {str(names.fit): fit, str(names.thr): table["split"] == str(names.thr)}
    if with_test:
        masks[str(names.test)] = table["split"] == str(names.test)
    parts = {}
    for name, mask in masks.items():
        rows = table[mask.to_numpy()]
        parts[name] = _Part(
            x=slab[rows[POSITION].to_numpy()],
            y=rows["label"].to_numpy(dtype=np.int64),
            items=rows["item_id"].to_numpy().astype(str),
            folds=rows["cv_fold"].to_numpy().astype(np.int64),
        )
    return parts


def _shuffled_parts(parts: dict[str, _Part], setting: Setting, cfg: DictConfig) -> dict[str, _Part]:
    """fit and thr with the gate's within-item shuffle for `setting.repetition` (test dropped)."""
    names = cfg.splits.names
    fit, thr = parts[str(names.fit)], parts[str(names.thr)]
    labels = within_item_shuffle(
        np.concatenate([fit.y, thr.y]), np.concatenate([fit.items, thr.items]), setting.seed, setting.repetition, cfg
    )
    return {
        str(names.fit): _Part(fit.x, labels[: len(fit.y)], fit.items, fit.folds),
        str(names.thr): _Part(thr.x, labels[len(fit.y) :], thr.items, thr.folds),
    }


def run_setting(
    inputs: PipelineInputs,
    setting: Setting,
    plan: Plan,
    cfg: DictConfig,
    *,
    run_id: str,
    git_commit: str,
    root: Path,
    log: logging.Logger | None = None,
) -> SettingOutput:
    """Steps 2–9 for one setting; writes the probe file, returns metrics and gate rows."""
    log = log or logging.getLogger(__name__)
    pipe = cfg.pipeline
    names = cfg.splits.names
    real = setting.label_mode == str(pipe.real_labels)
    if setting.fit_dataset != setting.dataset:
        raise PlanError("cross-dataset transfer (E6) is not part of the T09 runner")
    if setting.label_mode not in (str(pipe.real_labels), str(pipe.shuffled_labels)):
        raise PlanError(f"unknown label mode {setting.label_mode}")
    if real != (setting.repetition == int(pipe.unset_index)):
        raise PlanError("a real-label setting has repetition -1; a shuffled one needs a repetition")

    with_test = str(names.test) in plan.eval_splits
    if with_test and setting.experiment == S1:
        raise PlanError("the layer sweep (S1) never reads the test split (T11 (a))")
    parts = select_parts(inputs, setting, cfg, log, with_test)
    estimator = make_estimator(setting.estimator, plan, cfg)
    if not real:
        if setting.estimator == CVLR:
            # Section 5.3: a shuffled cvlr reuses the λ and scaling chosen on the real labels.
            chosen = fit_direction(estimator, parts[str(names.fit)], setting.seed)
            estimator = _FixedLogistic(cfg, chosen.lam, str(chosen.details["scaling"]))
        parts = _shuffled_parts(parts, setting, cfg)
    fit, thr = parts[str(names.fit)], parts[str(names.thr)]
    direction = fit_direction(estimator, fit, setting.seed)
    if direction.jittered:
        log.warning("setting %s: Cholesky jitter was needed", setting)
    beta = stored_beta(direction)
    scores = {name: score(part.x, beta) for name, part in parts.items()}

    common = {
        "experiment": setting.experiment,
        "task_id": setting.task_id,
        "run_id": run_id,
        "git_commit": git_commit,
        "model": setting.model,
        "dataset": setting.dataset,
        "concept": setting.concept,
        "layer": int(setting.layer),
        "layer_rule": setting.layer_rule,
        "estimator": setting.estimator,
        "lambda": float(direction.lam),
        "n_train": int(direction.n_train),
        "n_target": int(setting.n_target),
        "fit_dataset": setting.fit_dataset,
        "seed": int(setting.seed),
    }
    if not real:
        value = auroc(thr.y, scores[str(names.thr)])
        row = _columns(common, None, str(names.thr), thr.y, setting.label_mode, setting.repetition)
        return SettingOutput(setting, [(row, "auroc", value)], concat_gate_rows([]), direction)

    thetas = _thresholds(plan, parts, scores, cfg)
    gates, results = _gates(inputs, setting, plan, cfg, direction, estimator, parts, scores, run_id)
    rows = []
    for entry in metric_layout(plan, cfg):
        part = parts[entry.eval_split]
        s = scores[entry.eval_split]
        row = _columns(common, entry.spec, entry.eval_split, part.y, entry.label_mode, entry.repetition)
        rows.append((row, entry.metric, _value(entry, part, s, thetas, results, direction, parts, cfg)))

    probe = None
    if plan.write_probes:
        probe = _write_probe(inputs, setting, direction, thetas, run_id, git_commit, root, cfg)
    return SettingOutput(setting, rows, gates, direction, probe, results)


def _thresholds(plan: Plan, parts, scores, cfg: DictConfig) -> dict[tuple[str, str], np.ndarray]:
    """θ for every rule per (split, objective) the plan needs, plus the probe's own pair."""
    needed = {(spec.split, spec.objective) for spec in plan.thresholds}
    needed.add((str(cfg.pipeline.probe_theta_split), str(cfg.pipeline.probe_theta_objective)))
    return {
        (split, objective): all_thresholds(scores[split], parts[split].y, objective, cfg)
        for split, objective in sorted(needed)
    }


def _gates(inputs, setting, plan, cfg, direction, estimator, parts, scores, run_id):
    """Signal, random-label and surface gates on the thr split; canonical and sweep rows."""
    if not plan.gates:
        return concat_gate_rows([]), {}
    names = cfg.splits.names
    fit, thr = parts[str(names.fit)], parts[str(names.thr)]
    signal = signal_gate(scores[str(names.thr)], thr.y, cfg, n_fit_rows=direction.n_train)
    refit = gate_refit(direction, estimator, cfg, setting.seed)
    shuffled = random_label_gate(
        fit.x, fit.y, fit.items, thr.x, thr.y, thr.items, refit, setting.seed, cfg, repetitions=range(plan.repetitions)
    )
    surface = inputs.surface(setting.concept, setting.seed)
    key = {
        "run_id": run_id,
        "model": setting.model,
        "dataset": setting.dataset,
        "concept": setting.concept,
        "layer": int(setting.layer),
        "estimator": setting.estimator,
        "n_train": int(direction.n_train),
        "n_target": int(setting.n_target),
        "seed": int(setting.seed),
    }
    canonical = concat_gate_rows([to_gate_rows(result, cfg=cfg, **key) for result in (signal, shuffled)])
    rows = concat_gate_rows([canonical, sweep(canonical, cfg)])
    return rows, {"signal": signal, "random_label": shuffled, "surface": surface}


def _columns(common: dict, spec: ThresholdSpec | None, eval_split: str, y: np.ndarray, label_mode: str, repetition: int) -> dict:
    """The Section 2.4.5 setting columns of one metrics row."""
    row = dict(common)
    row.update(
        threshold_rule=spec.rule if spec else NONE,
        threshold_split=spec.split if spec else NONE,
        objective=spec.objective if spec else NONE,
        label_mode=label_mode,
        repetition=int(repetition),
        eval_split=eval_split,
        n_pos_eval=int(np.sum(y == 1)),
        n_neg_eval=int(np.sum(y == 0)),
    )
    return row


def _value(entry: LayoutEntry, part: _Part, s: np.ndarray, thetas, results, direction: Direction, parts, cfg) -> float:
    """The value of one layout entry."""
    if entry.repetition != int(cfg.pipeline.unset_index):
        return float(results["random_label"].shuffled_aurocs[entry.repetition])
    metric = entry.metric
    if entry.spec is None:
        if metric == "auroc":
            return auroc(part.y, s)
        if metric == "lambda_used":
            return float(direction.lam)
        if metric == "fit_seconds":
            return float(direction.fit_seconds)
        if metric == "n_train_rows":
            return float(direction.n_train)
        shuffled = results["random_label"].shuffled_aurocs
        if metric == "selectivity":
            return selectivity(results["signal"].statistic, shuffled)
        if metric == "auroc_shuffled":
            return auroc_shuffled(shuffled)
        if metric == "surface_auroc":
            return float(results["surface"].statistic)
        raise PlanError(f"no value for {metric}")
    spec = entry.spec
    if metric == "thr_negatives":
        return float(thr_negatives(parts[spec.split].y))
    theta = float(thetas[(spec.split, spec.objective)][rule_order(cfg).index(spec.rule)])
    if metric == "recall_at_target":
        return recall_at_target(part.y, s, theta)
    if metric == "achieved_fpr":
        return achieved_fpr(part.y, s, theta)
    if metric == "balanced_acc":
        return balanced_acc(part.y, s, theta)
    raise PlanError(f"no value for {metric}")


def _write_probe(inputs, setting, direction, thetas, run_id, git_commit, root, cfg) -> Path:
    pipe = cfg.pipeline
    stem = probe_stem(setting.concept, setting.estimator, setting.layer, setting.n_target, setting.seed, cfg)
    path = probe_path(root, run_id, stem, cfg)
    theta = thetas[(str(pipe.probe_theta_split), str(pipe.probe_theta_objective))]
    metadata = {
        "model_short": setting.model,
        "model_revision": inputs.model_revision,
        "dataset": setting.dataset,
        "concept": setting.concept,
        "layer": setting.layer,
        "estimator": setting.estimator,
        "lambda": repr(float(direction.lam)),
        "n_train_rows": direction.n_train,
        "seed": setting.seed,
        "split_manifest_xxhash": inputs.split_hash(setting.seed),
        "rule_order": ",".join(rule_order(cfg)),
        "run_id": run_id,
        "git_commit": git_commit,
        "n_target": setting.n_target,
        "theta_split": str(pipe.probe_theta_split),
        "theta_objective": str(pipe.probe_theta_objective),
    }
    save_probe(path, direction, theta, metadata, cfg)
    if "cv_grid" in direction.details:
        write_cv_grid(direction, path, cfg)
    if "model" in direction.details:
        save_model(direction, path, cfg)
    return path
