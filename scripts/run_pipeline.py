"""Task T09 entry point: run an experiment plan through the S0–S5 pipeline.

    python scripts/run_pipeline.py --plan T09_dev                  # end-to-end on TinyLlama
    python scripts/run_pipeline.py --plan T09_dev --resume <run_id>  # continue a stopped run
    python scripts/run_pipeline.py --plan E1 --canonical            # T14, once the caches exist

The plan is `experiment_plans.<name>` of `configs/base.yaml`. When the plan has
the `swept` layer rule, the swept layer comes from
`results/derived/layer_choice.json` (T11), or, for a plan with
`swept_layer: sweep` (development), from a layer sweep on the plan's held-out
concepts run first in the same run and written to
`results/runs/<run_id>/layer_choice.json`.

Writes `results/runs/<run_id>/metrics.parquet`, `gate.parquet` and
`probes/<run_id>/`. A stopped run continues with `--resume <run_id>`: complete
settings are skipped (T09 step 10).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow
import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.logging.run import git_commit, start_run
from probepipe.pipeline import (
    PipelineInputs,
    Plan,
    RunPaths,
    read_swept_layer,
    run_plan,
    select_swept_layer,
    write_layer_choice,
)
from probepipe.pipeline.layers import SWEEP, SWEPT
from probepipe.schemas import validate_gate, validate_metrics

OWNER = "MB"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", required=True, help="a key of experiment_plans in configs/base.yaml")
    parser.add_argument("--resume", default=None, help="run ID of a stopped run to continue")
    parser.add_argument("--limit", type=int, default=None, help="run only the first N settings (a quick check)")
    parser.add_argument("--canonical", action="store_true", help="a run whose outputs may enter the frozen file")
    parser.add_argument("--no-registry", action="store_true", help="skip the data-registry checks (development)")
    return parser.parse_args()


def swept_layer(inputs, plan: Plan, cfg, root: Path, run_id: str, commit: str, log) -> int | None:
    """The swept layer: from T11's file, or from a sweep run first in this run (development)."""
    if SWEPT not in plan.layer_rules:
        return None
    if plan.swept_layer != SWEEP:
        return read_swept_layer(root / str(cfg.pipeline.layer_choice_file), plan.model)
    sweep = plan.sweep
    run_plan(inputs, sweep, sweep.settings(cfg, inputs.n_blocks), cfg, run_id=run_id, git_commit=commit, root=root, log=log)
    paths = RunPaths.of(root, run_id, cfg)
    metrics = pd.read_parquet(paths.metrics)
    choice = select_swept_layer(metrics[metrics["experiment"] == sweep.experiment], plan.model, cfg)
    path = write_layer_choice(
        paths.run_dir / str(cfg.pipeline.run_layer_choice_file),
        {plan.model: choice.to_json(list(sweep.concepts), run_id, list(sweep.seeds), inputs.n_blocks)},
    )
    log.info(
        "swept layer %s (closed-form variant %s, near tie %s) written to %s",
        choice.layer, choice.closed_form_variant, choice.near_tie, path,
    )
    print(f"layer sweep ({len(sweep.concepts)} held-out concepts, {len(sweep.seeds)} seeds), mean thr AUROC:")
    print(choice.table.round(4).to_string())
    print(f"swept layer {choice.layer}; closed-form variant {choice.closed_form_variant}; near tie {choice.near_tie}")
    return choice.layer


def report(paths: RunPaths, plan: Plan, cfg) -> None:
    """Short tables of the run for the console: AUROC per cell, gate decisions, the trap check."""
    metrics = pd.read_parquet(paths.metrics)
    rows = metrics[(metrics["experiment"] == plan.experiment) & (metrics["label_mode"] == str(cfg.pipeline.real_labels))]
    test = str(cfg.splits.names.test)
    auroc = rows[(rows["metric"] == "auroc") & (rows["eval_split"] == test)]
    if not auroc.empty:
        table = auroc.pivot_table(index=["concept", "layer_rule"], columns="estimator", values="value", aggfunc="mean")
        print("mean test AUROC over seeds:")
        print(table.round(4).to_string())
    fpr = rows[(rows["metric"] == "achieved_fpr") & (rows["eval_split"] == test)]
    if not fpr.empty:
        table = fpr.pivot_table(
            index=["estimator", "threshold_rule"], columns="threshold_split", values="value", aggfunc="mean"
        )
        print("mean achieved FPR on test (target_fpr), by the split theta was set on:")
        print(table.round(4).to_string())
    if paths.gate.is_file():
        gates = pd.read_parquet(paths.gate)
        canonical = gates[gates["sweep_point"] == 0]
        print("gate decisions at the canonical cut-offs:")
        print(canonical.groupby(["gate", "decision"]).size().to_string())


def main() -> None:
    configure_process()
    args = parse_args()
    root = repo_root()
    base = load_config(root=root)
    plan = Plan.from_config(base, args.plan)
    if args.canonical and (not bool(base.models[plan.model].in_results) or plan.copylr_lambda is not None):
        raise SystemExit(f"plan {plan.name} uses a development model or a stand-in λ; it cannot be canonical")
    overrides = {"model": plan.model, "dataset": plan.dataset, "seed": int(plan.seeds[0])}
    if args.resume:
        overrides["run_id"] = args.resume
    with start_run(
        task_id=plan.task_id, experiment=None, overrides=overrides, owner=OWNER, canonical=args.canonical, root=root
    ) as run:
        cfg = load_config(overrides=overrides, root=root)
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        commit = git_commit(root)[: int(cfg.logging.git_short_hash_hex_chars)]
        inputs = PipelineInputs(cfg, root, plan.model, plan.dataset, plan.cache, not args.no_registry, log)
        swept = swept_layer(inputs, plan, cfg, root, run.run_id, commit, log)
        settings = plan.settings(cfg, inputs.n_blocks, swept)
        if args.limit is not None:
            settings = settings[: args.limit]
        summary = run_plan(inputs, plan, settings, cfg, run_id=run.run_id, git_commit=commit, root=root, log=log)
        paths = RunPaths.of(root, run.run_id, cfg)
        validate_metrics(paths.metrics)
        if paths.gate.is_file():
            validate_gate(paths.gate)
            run.record_output(paths.gate)
        run.record_output(paths.metrics)
        mlflow.log_metric("settings_planned", summary.planned)
        mlflow.log_metric("settings_ran", summary.ran)
        log.info("summary %s", summary)
        report(paths, plan, cfg)
        print(f"settings planned {summary.planned}, skipped {summary.skipped}, ran {summary.ran}")
        print(f"metrics {paths.metrics.relative_to(root).as_posix()}")
        print(f"run_id {run.run_id}")


if __name__ == "__main__":
    main()
