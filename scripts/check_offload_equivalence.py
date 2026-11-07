"""Task T18 acceptance test (c): offloaded extraction does not depend on the device split.

    python scripts/check_offload_equivalence.py --model qwen7b --cache mwe
    python scripts/check_offload_equivalence.py --model qwen0.5b --cache mwe --gpu-memory 0.5GiB

A sample of the cache's rows (`reproducibility.check_rows`, drawn with the run
seed) is extracted twice, in the same batches: once with the canonical
`offload.max_memory_gpu` and once with `--gpu-memory` (default 3GiB), which
puts more blocks on the CPU. The two extractions must pass the same-batch rule
of Section 3.10: min cosine >= `smoke.equivalence_cosine_min` (0.999) and max
abs difference <= `reproducibility.max_abs_diff` (2e-2). The stored cache is
also compared (different-batch rule) as a sanity check. Exits with status 1 on
failure.
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.data.manifest import read_rows, rows_path
from probepipe.extract.cache import IDENTITY, cache_paths, read_attributes, read_row_ids
from probepipe.extract.extractor import ExtractSettings, extract_to_cache
from probepipe.extract.model import load_model
from probepipe.extract.reproducibility import compare_rows
from probepipe.extract.selection import Selection
from probepipe.logging.run import start_run

TASK_ID = "T18"
OWNER = "MB"


def main() -> None:
    configure_process()
    root = repo_root()
    cfg = load_config(root=root)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(str(key) for key in cfg.models))
    parser.add_argument("--cache", required=True, help="cache name, e.g. mwe")
    parser.add_argument("--rows", type=int, default=int(cfg.reproducibility.check_rows))
    parser.add_argument("--gpu-memory", default="3GiB", help="GPU budget of the second device split")
    args = parser.parse_args()
    stored, _ = cache_paths(cfg, root, args.model, args.cache)
    if not stored.is_file():
        raise SystemExit(f"{stored} does not exist")
    attributes = read_attributes(stored)
    dataset = args.cache.split(str(cfg.extract.name_separator))[0]
    overrides = {"model": args.model, "dataset": dataset}
    with start_run(task_id=TASK_ID, owner=OWNER, overrides=overrides, root=root) as run:
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        revision = str(attributes["model_revision"])
        if revision != str(cfg.models[args.model].revision):
            raise SystemExit("the cache's model_revision differs from models.yaml (Section 3.10 rule 5)")
        row_ids = read_row_ids(stored)
        rng = np.random.default_rng(int(cfg.seed))
        positions = np.sort(rng.choice(len(row_ids), size=min(args.rows, len(row_ids)), replace=False))
        manifest = read_rows(rows_path(cfg, root, dataset)).to_pandas().set_index("row_id")
        sample = [row_ids[index] for index in positions]
        part = manifest.loc[sample]
        prompt_only = bool(int(attributes["prompt_only"]))
        texts = part["prompt_text"] if prompt_only else part["text"]
        answers = [""] * len(sample) if prompt_only else part["answer_text"].tolist()
        selection = Selection(f"{args.cache}_offload", dataset, sample, texts.tolist(), answers, prompt_only, positions)
        splits = {
            "canonical": {0: str(cfg.offload.max_memory_gpu), "cpu": str(cfg.offload.max_memory_cpu)},
            "second": {0: str(args.gpu_memory), "cpu": str(cfg.offload.max_memory_cpu)},
        }
        with tempfile.TemporaryDirectory() as folder:
            paths = {}
            for name, max_memory in splits.items():
                loaded = load_model(cfg, args.model, revision, max_memory=max_memory)
                log.info("split %s max_memory %s blocks_by_device %s", name, max_memory, loaded.blocks_by_device)
                settings = ExtractSettings.from_config(cfg, loaded.offloaded, str(attributes["storage_dtype"]))
                identity = {key: attributes[key] for key in IDENTITY}
                identity["batch_size"] = settings.batch_size
                extra = {"extraction_run_id": run.run_id, "git_commit": "check", "created_utc": "check", "offloaded": 1}
                path = Path(folder) / f"{selection.name}_{name}.h5"
                extract_to_cache(
                    loaded.model,
                    loaded.tokenizer,
                    selection,
                    Path(folder) / f"{selection.name}_{name}.partial.h5",
                    path,
                    settings,
                    identity,
                    {**identity, **extra},
                    log=log,
                )
                paths[name] = path
                del loaded
                gc.collect()
                torch.cuda.empty_cache()
            index = np.arange(len(sample))
            same = compare_rows(paths["canonical"], index, paths["second"], index)
            stored_check = compare_rows(stored, positions, paths["canonical"], index)
        cosine_min = float(cfg.smoke.equivalence_cosine_min)
        abs_max = float(cfg.reproducibility.max_abs_diff)
        passed = same.min_cosine >= cosine_min and same.max_abs <= abs_max
        stored_passed = stored_check.different_batches_pass(cfg)
        log.info(
            "offload_equivalence rows %s identical %s min_cosine %.6f max_abs %.6f %s",
            same.rows, same.rows_identical, same.min_cosine, same.max_abs, "PASS" if passed else "FAIL",
        )
        log.info(
            "stored_vs_canonical rows %s identical %s min_cosine %.6f max_scaled_error %.4f max_abs %.4f %s",
            stored_check.rows, stored_check.rows_identical, stored_check.min_cosine,
            stored_check.max_scaled_error, stored_check.max_abs, "PASS" if stored_passed else "FAIL",
        )
        print(
            f"{'PASS' if passed else 'FAIL'} offload equivalence {args.model}/{args.cache}: {same.rows} rows, "
            f"{same.rows_identical} bit-identical, min cosine {same.min_cosine:.6f} (>= {cosine_min}), "
            f"max abs {same.max_abs:.4e} (<= {abs_max})"
        )
        print(
            f"{'PASS' if stored_passed else 'FAIL'} stored cache vs new extraction: min cosine "
            f"{stored_check.min_cosine:.6f}, max scaled error {stored_check.max_scaled_error:.4f}"
        )
    if not (passed and stored_passed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
