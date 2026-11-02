"""Task T15 entry point: E2 metrics from the E1 probe files (no refitting).

    python scripts/run_e2.py              # all probes of experiment_plans.E2.source_run
    python scripts/run_e2.py --limit 8    # a quick check on the first 8 probes

Reloads every probe of the E1 run, checks it against this machine's cache,
manifest and split manifests (data registry included), rescores fit, thr and
test with its stored β, checks that its stored θ is reproduced, sets θ with
every threshold spec of `experiment_plans.E2`, and writes the test metrics with
`experiment = E2` to `results/runs/<run_id>/metrics.parquet`. Fails if a probe
cannot be reproduced or the run did not reload exactly `expected_probes` files.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.experiments.e2 import E2Plan, e2_probe_files, evaluate_probe, layer_rules, setting_of
from probepipe.logging.run import git_commit, start_run
from probepipe.metrics import MetricsWriter
from probepipe.pipeline import PipelineInputs, RunPaths, load_probe
from probepipe.pipeline.layers import read_swept_layer
from probepipe.schemas import validate_metrics

OWNER = "SA"


def main() -> None:
    configure_process()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="only the first N probes (a quick check)")
    args = parser.parse_args()
    root = repo_root()
    base = load_config(root=root)
    plan = E2Plan.from_config(base)
    overrides = {"model": plan.model, "dataset": plan.dataset, "seed": int(plan.source.seeds[0])}
    with start_run(task_id=plan.task_id, owner=OWNER, overrides=overrides, root=root) as run:
        cfg = load_config(overrides=overrides, root=root)
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        commit = git_commit(root)[: int(cfg.logging.git_short_hash_hex_chars)]
        inputs = PipelineInputs(cfg, root, plan.model, plan.dataset, plan.source.cache, True, log)
        swept = read_swept_layer(root / str(cfg.pipeline.layer_choice_file), plan.model)
        rules = layer_rules(plan, inputs.n_blocks, swept, cfg)
        log.info("source run %s; layers %s", plan.source_run, rules)
        files = e2_probe_files(root, plan.source_run, cfg)
        log.info("probe files found %s (expected %s)", len(files), plan.expected_probes)
        if args.limit is None and len(files) != plan.expected_probes:
            raise SystemExit(f"{len(files)} probe files in the source run, expected {plan.expected_probes}")
        probes = [(path, load_probe(path)) for path in files]
        settings = [(path, probe, setting_of(probe, plan, rules)) for path, probe in probes]
        settings.sort(key=lambda item: (item[2].layer, item[2].concept, item[2].seed, item[2].estimator))
        if args.limit is not None:
            settings = settings[: args.limit]
        paths = RunPaths.of(root, run.run_id, cfg)
        reloaded = 0
        with MetricsWriter(paths.metrics, cfg) as writer:
            for path, probe, setting in settings:
                for columns, metric, value in evaluate_probe(
                    inputs, probe, setting, plan, cfg, run_id=run.run_id, git_commit=commit, log=log
                ):
                    writer.add(columns, {metric: value})
                reloaded += 1
                log.info("reloaded %s", path.name)
        validate_metrics(paths.metrics)
        run.record_output(paths.metrics)
        log.info("probes reloaded and reproduced %s", reloaded)
        print(f"probes reloaded and reproduced: {reloaded} of {len(files)} files")
        print(f"metrics {paths.metrics.relative_to(root).as_posix()}")
        print(f"run_id {run.run_id}")


if __name__ == "__main__":
    main()
