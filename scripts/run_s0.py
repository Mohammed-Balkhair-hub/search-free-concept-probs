"""Task T04 entry point: the S0 position check (steps 3 to 5).

    python scripts/run_s0.py                                   # TinyLlama development cache (s0 block)
    python scripts/run_s0.py --model qwen1.5b --dataset tqa --task-id T12 --owner MB   # T12

Structural check: every manifest has identical `prompt_text` within each item.
Numeric check: on the prompt-only development cache, at the copied layer, `mm`
is fitted on the fit rows of `splits_s<seed>.parquet` and scored on the thr rows
for each concept; AUROC must be 0.5 within `s0.auroc_tolerance`. If the two
rows of any item differ in the cache, the numbers are printed and the run stops
before writing metrics, since the tolerance then no longer tests for a bug.
Results go to `results/runs/<run_id>/metrics.parquet` with `experiment = S0`.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow
import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.data.hashes import xxhash_file
from probepipe.data.manifest import rows_path
from probepipe.data.registry import RegistryError, require_registered
from probepipe.extract.cache import cache_paths, validate_cache
from probepipe.extract.selection import cache_name, subset_concepts
from probepipe.logging.run import git_commit, start_run
from probepipe.metrics import MetricsWriter
from probepipe.splits import check_prompts, copied_layer, read_splits, s0_numeric, splits_path

METRICS_NAME = "metrics.parquet"
RESULTS_DIR = ("results", "runs")


def structural_check(cfg, root: Path, log: logging.Logger) -> dict[str, int]:
    """Step 3: re-assert identical prompts within every item of every manifest."""
    checked = {}
    for dataset in [str(name) for name in cfg.data.build_datasets]:
        rows = pd.read_parquet(rows_path(cfg, root, dataset), columns=["item_id", "prompt_text"])
        checked[dataset] = check_prompts(rows)
        log.info("s0_structural %s items_checked %s identical_prompts True", dataset, checked[dataset])
    return checked


def parse_args(s0) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(s0.model), help=f"default {s0.model}")
    parser.add_argument("--dataset", default=None, help=f"default {s0.dataset}")
    parser.add_argument(
        "--subset",
        default=None,
        help=f"cache subset; default {s0.cache_subset} for the s0 block's model and dataset, else the whole dataset",
    )
    parser.add_argument("--task-id", default=str(s0.task_id), help=f"task that runs the check; default {s0.task_id}")
    parser.add_argument("--owner", default=str(s0.owner), help=f"default {s0.owner}")
    return parser.parse_args()


def main() -> None:
    configure_process()
    root = repo_root()
    base = load_config(root=root)
    s0 = base.s0
    args = parse_args(s0)
    dataset = args.dataset or str(s0.dataset)
    default_cache = args.model == str(s0.model) and dataset == str(s0.dataset)
    subset = args.subset if args.subset is not None else (str(s0.cache_subset) if default_cache else None)
    overrides = {"model": args.model, "dataset": dataset, "seed": int(s0.seed)}
    with start_run(task_id=args.task_id, owner=args.owner, overrides=overrides, root=root) as run:
        cfg = load_config(overrides=overrides, root=root)
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        checked = structural_check(cfg, root, log)

        model, seed = args.model, int(s0.seed)
        name = cache_name(cfg, dataset, subset, True, None)
        cache, _ = cache_paths(cfg, root, model, name)
        manifest = rows_path(cfg, root, dataset)
        rows = pd.read_parquet(manifest, columns=["row_id", "item_id", "concept", "label"])
        attributes = validate_cache(cache)
        if int(attributes["prompt_only"]) != int(True):
            raise SystemExit(f"{cache} is not a prompt-only cache")
        manifest_hash = xxhash_file(manifest, int(cfg.hash_chunk_bytes))
        built_from = str(attributes["manifest_xxhash"])
        if built_from != manifest_hash:
            # An earlier version of the manifest (before T10 filled the surface
            # columns): accepted only when the cache and the manifest both match
            # the registry, which records the manifest the cache was built from.
            # s0_numeric then checks the cache's row_ids against the manifest.
            try:
                require_registered(cfg, root, cache)
                require_registered(cfg, root, manifest)
            except RegistryError as error:
                raise SystemExit(f"{cache} was built from manifest {built_from}: {error}") from error
            log.info("cache built from manifest %s; current manifest %s; both registered", built_from, manifest_hash)
        n_blocks = int(attributes["n_blocks"])
        if n_blocks != int(cfg.models[model].blocks):
            raise SystemExit(f"{cache}: n_blocks {n_blocks} differs from models.yaml")
        layer = copied_layer(cfg, n_blocks)
        log.info("cache %s n_blocks %s copied_layer %s", cache, n_blocks, layer)

        split_file = splits_path(cfg, root, dataset, seed)
        results = s0_numeric(cache, rows, read_splits(split_file), layer, cfg)
        wanted = subset_concepts(cfg, subset)
        expected = sorted(wanted if wanted is not None else rows["concept"].unique().tolist())
        if [r.concept for r in results] != expected:
            raise SystemExit(f"cache concepts {[r.concept for r in results]} differ from {expected}")
        for r in results:
            log.info(
                "s0_numeric %s layer %s fit_rows %s thr_rows %s beta_norm %.6g max_pair_abs_diff %.6g "
                "auroc %.6f passed %s",
                r.concept, r.layer, r.n_fit_rows, r.n_thr_rows, r.beta_norm, r.max_pair_abs_diff,
                r.auroc, r.passed,
            )
        print(f"structural: {checked}")
        print(f"copied layer {layer} of {n_blocks}; split file {split_file.name}")
        print("| Concept | Layer | Fit rows | Thr rows | Beta norm | Max abs pair diff | AUROC | Pass |")
        print("|---|---|---|---|---|---|---|---|")
        for r in results:
            print(
                f"| `{r.concept}` | {r.layer} | {r.n_fit_rows} | {r.n_thr_rows} | {r.beta_norm:.3g} | "
                f"{r.max_pair_abs_diff:.3g} | {r.auroc:.6f} | {'pass' if r.passed else 'FAIL'} |"
            )
        if any(r.max_pair_abs_diff != 0 for r in results):
            log.error("paired prompt-only rows are not identical; metrics not written")
            raise SystemExit("paired prompt-only rows differ; stopping for a decision (T04 step 4)")

        short = git_commit(root)[: int(cfg.logging.git_short_hash_hex_chars)]
        metrics_path = root.joinpath(*RESULTS_DIR, run.run_id, METRICS_NAME)
        with MetricsWriter(metrics_path, cfg) as writer:
            for r in results:
                setting = {
                    "experiment": str(s0.experiment),
                    "task_id": args.task_id,
                    "run_id": run.run_id,
                    "git_commit": short,
                    "model": model,
                    "dataset": dataset,
                    "concept": r.concept,
                    "layer": r.layer,
                    "layer_rule": str(s0.layer_rule),
                    "estimator": str(s0.estimator),
                    "lambda": math.nan,
                    "n_train": r.n_fit_rows,
                    "n_target": int(cfg.pipeline.unset_index),
                    "threshold_rule": str(s0.threshold_rule),
                    "threshold_split": str(s0.threshold_split),
                    "objective": str(s0.objective),
                    "label_mode": str(s0.label_mode),
                    "repetition": int(cfg.pipeline.unset_index),
                    "fit_dataset": dataset,
                    "seed": seed,
                    "eval_split": str(s0.eval_split),
                    "n_pos_eval": r.n_pos_eval,
                    "n_neg_eval": r.n_neg_eval,
                }
                writer.add(setting, {str(s0.metric): r.auroc})
                mlflow.log_metric(f"{s0.metric}_{r.concept}", r.auroc)
        run.record_output(metrics_path)
        print(f"metrics {metrics_path.relative_to(root).as_posix()}")
        print(f"run_id {run.run_id}")
        failed = [r.concept for r in results if not r.passed]
        if failed:
            raise SystemExit(f"S0 AUROC outside 0.5 ± tolerance for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
