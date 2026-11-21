"""Task T22 entry point: E6 cross-dataset transfer on the main model.

    python scripts/run_e6.py --canonical
    python scripts/run_e6.py --limit 2      # a quick check on the first 2 probes

For every pair of `experiment_plans.E6.pairs`, estimator and seed: fit β on the
source fit split, set θ (`pct`, target FPR) on the source thr split, and
evaluate the same probe on the source test split (in-distribution reference)
and on the target test split (transferred). Writes
`results/runs/<run_id>/metrics.parquet` with `experiment = E6`, then runs
acceptance tests (a) and (c) of T22: every transferred row has `fit_dataset` ≠
`dataset` (and every source thr split has ≥ 150 negatives, checked per probe),
and the in-distribution rows equal E3's rows of the same n for the reference
seeds. Fails if either does not hold.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.experiments.e6 import E6Error, E6Plan, check_reference, evaluate_pair, reference_rows
from probepipe.logging.run import git_commit, start_run
from probepipe.metrics import MetricsWriter
from probepipe.pipeline import PipelineInputs, RunPaths
from probepipe.pipeline.layers import read_swept_layer
from probepipe.schemas import validate_metrics

OWNER = "SA"
REFERENCE_FILE = "e3_reference_check.csv"


def main() -> None:
    configure_process()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--canonical", action="store_true", help="a canonical run (clean git tree)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N probes (a quick check)")
    args = parser.parse_args()
    root = repo_root()
    base = load_config(root=root)
    plan = E6Plan.from_config(base)
    first = plan.pairs[0].source.dataset
    overrides = {"model": plan.model, "dataset": first, "seed": int(plan.seeds[0])}
    with start_run(task_id=plan.task_id, owner=OWNER, overrides=overrides, root=root, canonical=args.canonical) as run:
        cfg = load_config(overrides=overrides, root=root)
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        commit = git_commit(root)[: int(cfg.logging.git_short_hash_hex_chars)]
        inputs = {name: PipelineInputs(cfg, root, plan.model, name, name, True, log) for name in plan.datasets()}
        swept = read_swept_layer(root / str(cfg.pipeline.layer_choice_file), plan.model)
        jobs = [(pair, estimator, seed) for pair in plan.pairs for seed in plan.seeds for estimator in plan.estimators]
        if args.limit is not None:
            jobs = jobs[: args.limit]
        log.info("E6 pairs %s; %s probes; swept layer %s", [(p.source.dataset, p.target.dataset) for p in plan.pairs], len(jobs), swept)
        paths = RunPaths.of(root, run.run_id, cfg)
        with MetricsWriter(paths.metrics, cfg) as writer:
            for pair, estimator, seed in jobs:
                for columns, metric, value in evaluate_pair(
                    inputs, pair, estimator, seed, plan, cfg, swept_layer=swept,
                    run_id=run.run_id, git_commit=commit, log=log,
                ):
                    writer.add(columns, {metric: value})
                log.info("probe %s → %s %s seed %s done", pair.source.dataset, pair.target.dataset, estimator, seed)
        validate_metrics(paths.metrics)
        run.record_output(paths.metrics)

        metrics = pd.read_parquet(paths.metrics)
        transferred = metrics[metrics["dataset"] != metrics["fit_dataset"]]
        if transferred.empty or len(transferred) + len(reference_rows(metrics)) != len(metrics):
            raise E6Error("acceptance (a): rows are neither in-distribution nor transferred")
        e3 = {
            name: pd.read_parquet(RunPaths.of(root, run_id, cfg).metrics)
            for name, run_id in plan.reference_runs.items()
        }
        if args.limit is None:
            table = check_reference(metrics, e3, plan, cfg, strict=False)
            table.to_csv(paths.run_dir / REFERENCE_FILE, index=False, lineterminator="\n")
            run.record_output(paths.run_dir / REFERENCE_FILE)
            worst = float(table["difference"].max())
            off = table[table["difference"] > plan.reference_tolerance]
            log.info("acceptance (c): %s values compared with E3, max difference %.3g, %s above tolerance", len(table), worst, len(off))
            print(f"acceptance (c): {len(table)} in-distribution values compared with E3, max |diff| {worst:.3g}")
            if not off.empty:
                print(off[["dataset", "estimator", "seed", "metric", "value_e6", "value_e3"]].to_string(index=False))
                raise E6Error(f"acceptance (c) fails: {len(off)} values differ from E3 by more than {plan.reference_tolerance}")
        print(f"metrics {paths.metrics.relative_to(root).as_posix()} ({len(metrics)} rows)")
        print(f"run_id {run.run_id}")


if __name__ == "__main__":
    main()
