"""The restartable batch driver of Task T09 step 10.

    summary = run_plan(inputs, plan, settings, cfg, run_id=..., git_commit=..., root=...)

Outputs go to `results/runs/<run_id>/metrics.parquet` and `gate.parquet`, and
probes to `probes/<run_id>/`. A setting is complete when the metrics file holds
all the rows `metric_layout` gives it; the driver skips complete settings, so a
run continues where it stopped when it is started again with the same run ID.

Order of writes per setting: probe file, gate rows, metrics rows. The metrics
rows are the completion marker. On start, rows of incomplete settings (a crash
between writes, or rows deleted by hand) are removed from both files before
those settings run again, so no row is ever duplicated. Gate rows are keyed by
the probe (`GATE_KEY`): two layer rules that name the same layer share them.
Surface rows are written once per (concept, seed).

A `ShuffledLabelLeakError` from the random-label gate is not caught: it stops
the batch (Section 5.3).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig
from tqdm import tqdm

from probepipe.gates import SURFACE, concat_gate_rows, to_gate_rows, write_gate_rows
from probepipe.metrics import MetricsWriter
from probepipe.pipeline.inputs import PipelineInputs
from probepipe.pipeline.runner import metric_layout, run_setting
from probepipe.pipeline.settings import GATE_KEY, SETTING_KEY, Plan, Setting
from probepipe.schemas import validate_gate, validate_metrics

_PARTIAL_SUFFIX = ".partial.parquet"


@dataclass(frozen=True)
class RunPaths:
    """Where a run writes."""

    metrics: Path
    gate: Path
    run_dir: Path

    @classmethod
    def of(cls, root: Path, run_id: str, cfg: DictConfig) -> RunPaths:
        run_dir = Path(root) / str(cfg.pipeline.results_dir) / run_id
        return cls(run_dir / str(cfg.pipeline.metrics_file), run_dir / str(cfg.pipeline.gate_file), run_dir)


@dataclass(frozen=True)
class DriverSummary:
    planned: int
    skipped: int
    ran: int
    removed_metric_rows: int
    removed_gate_rows: int


def complete_keys(metrics_path: Path, plan: Plan, cfg: DictConfig) -> tuple[set[tuple], int, int]:
    """Setting keys of `plan`'s experiment with all their rows; prune the rest from both files.

    Returns (complete keys, metrics rows removed, gate rows removed).
    """
    paths = RunPaths(metrics_path, metrics_path.with_name(str(cfg.pipeline.gate_file)), metrics_path.parent)
    if not paths.metrics.is_file():
        removed_gates = _prune_gates(paths.gate, set(), cfg)
        return set(), 0, removed_gates
    frame = pd.read_parquet(paths.metrics)
    expected = len(metric_layout(plan, cfg))
    ours = frame["experiment"] == plan.experiment
    counts = frame[ours].groupby(list(SETTING_KEY), dropna=False).size()
    complete = {tuple(key) for key, count in counts.items() if count == expected}
    keys = list(frame[list(SETTING_KEY)].itertuples(index=False, name=None))
    keep = [(not mine) or (key in complete) for mine, key in zip(ours.tolist(), keys)]
    removed = len(frame) - sum(keep)
    if removed:
        _replace(frame[keep], paths.metrics, validate_metrics)
    kept = frame[keep]
    covered = {
        tuple(row)
        for row in kept[list(GATE_KEY)].drop_duplicates().itertuples(index=False, name=None)
    }
    return complete, removed, _prune_gates(paths.gate, covered, cfg)


def _prune_gates(gate_path: Path, covered: set[tuple], cfg: DictConfig) -> int:
    """Remove probe gate rows whose probe has no complete setting; surface rows stay."""
    if not gate_path.is_file():
        return 0
    frame = pd.read_parquet(gate_path)
    keys = list(frame[list(GATE_KEY)].itertuples(index=False, name=None))
    keep = [(gate == SURFACE) or (key in covered) for gate, key in zip(frame["gate"].tolist(), keys)]
    removed = len(frame) - sum(keep)
    if removed:
        _replace(concat_gate_rows([frame[keep]]), gate_path, validate_gate)
    return removed


def _replace(frame: pd.DataFrame, path: Path, validate) -> None:
    partial = path.with_name(path.stem + _PARTIAL_SUFFIX)
    frame.reset_index(drop=True).to_parquet(partial, index=False)
    validate(partial)
    os.replace(partial, path)


def _existing_gate_keys(gate_path: Path) -> set[tuple]:
    if not gate_path.is_file():
        return set()
    frame = pd.read_parquet(gate_path, columns=[*GATE_KEY, "gate", "sweep_point"])
    return set(frame.itertuples(index=False, name=None))


def write_surface_rows(inputs: PipelineInputs, plan: Plan, cfg: DictConfig, run_id: str, gate_path: Path) -> int:
    """Canonical surface-gate rows for each (concept, seed) of the plan not yet in the gate file."""
    if not plan.gates:
        return 0
    placeholders = cfg.gates.placeholders
    existing = _existing_gate_keys(gate_path)
    frames = []
    for concept in plan.concepts:
        for seed in plan.seeds:
            key = (str(placeholders.model), plan.dataset, concept, int(placeholders.layer), str(placeholders.estimator),
                   int(placeholders.n_target), int(seed), SURFACE, 0)
            if key in existing:
                continue
            result = inputs.surface(concept, int(seed))
            frames.append(
                to_gate_rows(
                    result,
                    run_id=run_id,
                    model=str(placeholders.model),
                    dataset=plan.dataset,
                    concept=concept,
                    layer=int(placeholders.layer),
                    estimator=str(placeholders.estimator),
                    n_train=int(result.n_fit_rows),
                    n_target=int(placeholders.n_target),
                    seed=int(seed),
                    cfg=cfg,
                )
            )
    if frames:
        write_gate_rows(concat_gate_rows(frames), gate_path)
    return len(frames)


def run_plan(
    inputs: PipelineInputs,
    plan: Plan,
    settings: list[Setting],
    cfg: DictConfig,
    *,
    run_id: str,
    git_commit: str,
    root: Path,
    log: logging.Logger | None = None,
    progress: bool = True,
) -> DriverSummary:
    """Run every setting not already complete in the run's metrics file."""
    log = log or logging.getLogger(__name__)
    paths = RunPaths.of(root, run_id, cfg)
    complete, removed_metrics, removed_gates = complete_keys(paths.metrics, plan, cfg)
    if removed_metrics or removed_gates:
        log.info("removed %s metrics rows and %s gate rows of incomplete settings", removed_metrics, removed_gates)
    write_surface_rows(inputs, plan, cfg, run_id, paths.gate)
    todo = [setting for setting in settings if setting.key() not in complete]
    log.info("plan %s: %s settings, %s complete, %s to run", plan.name, len(settings), len(settings) - len(todo), len(todo))
    for setting in tqdm(todo, desc=plan.name, unit="setting", disable=not progress):
        output = run_setting(inputs, setting, plan, cfg, run_id=run_id, git_commit=git_commit, root=root, log=log)
        if len(output.gates):
            existing = _existing_gate_keys(paths.gate)
            fresh = [
                (*key, gate, point) not in existing
                for key, gate, point in zip(
                    output.gates[list(GATE_KEY)].itertuples(index=False, name=None),
                    output.gates["gate"].tolist(),
                    output.gates["sweep_point"].tolist(),
                )
            ]
            if any(fresh):
                write_gate_rows(output.gates[fresh], paths.gate)
        with MetricsWriter(paths.metrics, cfg) as writer:
            for row, metric, value in output.rows:
                writer.add(row, {metric: value})
        _log_setting(log, output)
    return DriverSummary(len(settings), len(settings) - len(todo), len(todo), removed_metrics, removed_gates)


def _log_setting(log: logging.Logger, output) -> None:
    s = output.setting
    results = output.gate_results
    decisions = " ".join(f"{name}={result.decision}({result.statistic:.4f})" for name, result in results.items())
    log.info(
        "setting %s %s L%s %s n%s s%s: n_train %s lambda %.4g fit_seconds %.3f %s",
        s.experiment, s.concept, s.layer, s.estimator, s.n_target, s.seed,
        output.direction.n_train, output.direction.lam, output.direction.fit_seconds, decisions,
    )
