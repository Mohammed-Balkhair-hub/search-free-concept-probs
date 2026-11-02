"""E2: threshold rules and the calibration trap on the E1 probes (Task T15).

    probes = e2_probe_files(root, source_run, cfg)
    rows = evaluate_probe(inputs, probe, setting, specs, cfg, run_id=..., git_commit=...)

No direction is refitted. Each E1 probe file is reloaded, its stored float32 β
scores the fit, thr and test rows of its own setting (the same rows E1 used:
the split manifest of its seed, the first n/2 fit items by `fit_rank`), and θ
is set by every rule of `experiment_plans.E2.thresholds` on the split each
names. Before anything is written, the probe's own stored θ (all four rules,
`target_fpr` on `thr`) must be reproduced exactly from the rescored rows, which
checks that the rows, the labels and the scores are the ones E1 used.

Metrics are evaluated on `test` (T15 step 4): `recall_at_target`,
`achieved_fpr` and `thr_negatives` under `target_fpr`; `balanced_acc` and
`thr_negatives` under `balanced`; plus the threshold-free test `auroc` as a
cross-check against the E1 tables. A rule that defines no θ (`platt` and `iso`
under `target_fpr`, Section 3.6) gives NaN for the metrics that need θ.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from probepipe.metrics import achieved_fpr, auroc, balanced_acc, recall_at_target, thr_negatives
from probepipe.pipeline import Plan, PipelineInputs, Probe, Setting, ThresholdSpec
from probepipe.pipeline.layers import resolve_layer
from probepipe.pipeline.runner import select_parts
from probepipe.thresholds import TARGET_FPR, all_thresholds, rule_order

PLAN = "E2"
NONE = "none"
_SUFFIX = ".safetensors"
_PARTIAL = ".partial"
_TARGET_METRICS = ("recall_at_target", "achieved_fpr", "thr_negatives")
_BALANCED_METRICS = ("balanced_acc", "thr_negatives")
_NEEDS_THETA = {"recall_at_target", "achieved_fpr", "balanced_acc"}


class E2Error(Exception):
    """Raised when a probe does not match its inputs or cannot be reproduced."""


@dataclass(frozen=True)
class E2Plan:
    """What `experiment_plans.E2` asks for, plus the E1 plan the probes came from."""

    experiment: str
    task_id: str
    model: str
    dataset: str
    source: Plan
    source_run: str
    expected_probes: int
    eval_splits: tuple[str, ...]
    specs: tuple[ThresholdSpec, ...]

    @classmethod
    def from_config(cls, cfg: DictConfig) -> E2Plan:
        spec = cfg.experiment_plans[PLAN]
        if not math.isclose(float(spec.target_fpr), float(cfg.thresholds.target_fpr)):
            raise E2Error("experiment_plans.E2.target_fpr differs from thresholds.target_fpr")
        if [str(rule) for rule in spec.rules] != rule_order(cfg):
            raise E2Error("experiment_plans.E2.rules differ from the Section 3.6 rule order")
        source = Plan.from_config(cfg, str(spec.source_plan))
        if (source.model, source.dataset) != (str(spec.model), str(spec.dataset)):
            raise E2Error("E2 and its source plan name different models or datasets")
        return cls(
            experiment=str(spec.experiment),
            task_id=str(spec.task_id),
            model=str(spec.model),
            dataset=str(spec.dataset),
            source=source,
            source_run=str(spec.source_run),
            expected_probes=int(spec.expected_probes),
            eval_splits=tuple(str(name) for name in spec.eval_splits),
            specs=tuple(ThresholdSpec.parse(text, cfg) for text in spec.thresholds),
        )


def e2_probe_files(root: Path, source_run: str, cfg: DictConfig) -> list[Path]:
    """Every finished probe file of the source run, sorted by name."""
    folder = Path(root) / str(cfg.pipeline.probes_dir) / source_run
    if not folder.is_dir():
        raise E2Error(f"{folder} does not exist; copy the E1 probes there first")
    return sorted(path for path in folder.glob(f"*{_SUFFIX}") if _PARTIAL not in path.name)


def layer_rules(plan: E2Plan, n_blocks: int, swept_layer: int, cfg: DictConfig) -> dict[int, str]:
    """Layer → layer rule of the source plan; two rules on one layer cannot be told apart."""
    out: dict[int, str] = {}
    for rule in plan.source.layer_rules:
        layer = resolve_layer(rule, n_blocks, cfg, swept_layer)
        if layer in out:
            raise E2Error(f"layer rules {out[layer]} and {rule} both give layer {layer}")
        out[layer] = rule
    return out


def setting_of(probe: Probe, plan: E2Plan, rules: dict[int, str]) -> Setting:
    """The E2 setting of one E1 probe, from its metadata."""
    meta = probe.metadata
    layer = int(meta["layer"])
    if layer not in rules:
        raise E2Error(f"probe at layer {layer} is at none of the source plan's layers {sorted(rules)}")
    return Setting(
        experiment=plan.experiment,
        task_id=plan.task_id,
        model=str(meta["model_short"]),
        dataset=str(meta["dataset"]),
        concept=str(meta["concept"]),
        layer=layer,
        layer_rule=rules[layer],
        estimator=str(meta["estimator"]),
        n_target=int(meta["n_target"]),
        seed=int(meta["seed"]),
    )


def check_probe(probe: Probe, setting: Setting, plan: E2Plan, inputs: PipelineInputs, cfg: DictConfig) -> None:
    """The probe belongs to the source run and matches this machine's cache and split manifest."""
    meta = probe.metadata
    expected = {
        "run_id": plan.source_run,
        "model_short": plan.model,
        "dataset": plan.dataset,
        "model_revision": inputs.model_revision,
        "split_manifest_xxhash": inputs.split_hash(setting.seed),
        "rule_order": ",".join(rule_order(cfg)),
        "theta_split": str(cfg.pipeline.probe_theta_split),
        "theta_objective": str(cfg.pipeline.probe_theta_objective),
    }
    wrong = {key: (meta.get(key), value) for key, value in expected.items() if str(meta.get(key)) != str(value)}
    if wrong:
        raise E2Error(f"probe {setting.concept}/{setting.estimator}/L{setting.layer}/s{setting.seed}: {wrong}")
    if setting.estimator not in plan.source.estimators or setting.seed not in plan.source.seeds:
        raise E2Error(f"probe {setting} is outside the source plan")
    if probe.beta.shape != (inputs.hidden_size,):
        raise E2Error(f"probe β has shape {probe.beta.shape}, cache hidden size {inputs.hidden_size}")


def evaluate_probe(
    inputs: PipelineInputs,
    probe: Probe,
    setting: Setting,
    plan: E2Plan,
    cfg: DictConfig,
    *,
    run_id: str,
    git_commit: str,
    log: logging.Logger | None = None,
) -> list[tuple[dict, str, float]]:
    """The E2 metrics rows of one probe: (setting columns, metric, value)."""
    log = log or logging.getLogger(__name__)
    check_probe(probe, setting, plan, inputs, cfg)
    names = cfg.splits.names
    parts = select_parts(inputs, setting, cfg, log, with_test=True)
    fit = parts[str(names.fit)]
    n_train = int(probe.metadata["n_train_rows"])
    if len(fit.y) != n_train:
        raise E2Error(f"{setting}: {len(fit.y)} fit rows here, {n_train} when the probe was fitted")
    scores = {name: probe.score(part.x) for name, part in parts.items()}
    pairs = {(spec.split, spec.objective) for spec in plan.specs}
    pairs.add((str(cfg.pipeline.probe_theta_split), str(cfg.pipeline.probe_theta_objective)))
    thetas = {
        (split, objective): all_thresholds(scores[split], parts[split].y, objective, cfg)
        for split, objective in sorted(pairs)
    }
    stored = thetas[(str(cfg.pipeline.probe_theta_split), str(cfg.pipeline.probe_theta_objective))]
    if not np.array_equal(stored.astype(np.float32), probe.theta, equal_nan=True):
        raise E2Error(f"{setting}: θ recomputed {stored.astype(np.float32)} differs from the stored {probe.theta}")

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
        "lambda": float(probe.metadata["lambda"]),
        "n_train": n_train,
        "n_target": int(setting.n_target),
        "label_mode": str(cfg.pipeline.real_labels),
        "repetition": int(cfg.pipeline.unset_index),
        "fit_dataset": setting.fit_dataset,
        "seed": int(setting.seed),
    }
    order = rule_order(cfg)
    rows = []
    for split in plan.eval_splits:
        part, s = parts[split], scores[split]
        evaluated = {
            "eval_split": split,
            "n_pos_eval": int(np.sum(part.y == int(cfg.labels.positive))),
            "n_neg_eval": int(np.sum(part.y == int(cfg.labels.negative))),
        }
        plain = {**common, **evaluated, "threshold_rule": NONE, "threshold_split": NONE, "objective": NONE}
        rows.append((plain, "auroc", float(auroc(part.y, s))))
        for spec in plan.specs:
            theta = float(thetas[(spec.split, spec.objective)][order.index(spec.rule)])
            columns = {
                **common,
                **evaluated,
                "threshold_rule": spec.rule,
                "threshold_split": spec.split,
                "objective": spec.objective,
            }
            wanted = _TARGET_METRICS if spec.objective == TARGET_FPR else _BALANCED_METRICS
            for metric in wanted:
                rows.append((columns, metric, _value(metric, theta, part.y, s, parts[spec.split].y)))
    return rows


def _value(metric: str, theta: float, y: np.ndarray, s: np.ndarray, threshold_labels: np.ndarray) -> float:
    if metric == "thr_negatives":
        return float(thr_negatives(threshold_labels))
    if metric in _NEEDS_THETA and math.isnan(theta):
        return math.nan
    if metric == "recall_at_target":
        return float(recall_at_target(y, s, theta))
    if metric == "achieved_fpr":
        return float(achieved_fpr(y, s, theta))
    if metric == "balanced_acc":
        return float(balanced_acc(y, s, theta))
    raise E2Error(f"no value for {metric}")
