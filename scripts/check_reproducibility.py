"""Section 8.3 step 3: re-extract a sample of a cache's rows and compare them with the cache.

    python scripts/check_reproducibility.py --model qwen1.5b --cache mwe
    python scripts/check_reproducibility.py --model tinyllama --cache mwe_dev --rows 64

The sample (`reproducibility.check_rows` rows by default, drawn with the run
seed) is extracted on its own, so its batches differ from the original run.
It passes the different-batch rule of Section 3.10 (cosine and per-dimension
scaled error; see `probepipe.extract.reproducibility`) or the script exits with
status 1. Run it before the freeze and before the final tag.
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.data.manifest import read_rows, rows_path
from probepipe.extract.cache import IDENTITY, cache_paths, read_attributes, read_row_ids
from probepipe.extract.extractor import ExtractSettings, extract_to_cache
from probepipe.extract.model import load_model
from probepipe.extract.reproducibility import compare_rows
from probepipe.extract.selection import Selection
from probepipe.logging.run import start_run

TASK_ID = "QC"
OWNER = "MB"


def main() -> None:
    configure_process()
    root = repo_root()
    cfg = load_config(root=root)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(str(key) for key in cfg.models))
    parser.add_argument("--cache", required=True, help="cache name, e.g. mwe or mwe_dev")
    parser.add_argument("--rows", type=int, default=int(cfg.reproducibility.check_rows))
    args = parser.parse_args()
    stored, _ = cache_paths(cfg, root, args.model, args.cache)
    if not stored.is_file():
        raise SystemExit(f"{stored} does not exist")
    attributes = read_attributes(stored)
    dataset = args.cache.split(str(cfg.extract.name_separator))[0]
    overrides = {"model": args.model, "dataset": dataset}
    with start_run(task_id=TASK_ID, owner=OWNER, overrides=overrides, root=root) as run:
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        if str(attributes["model_revision"]) != str(cfg.models[args.model].revision):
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
        selection = Selection(f"{args.cache}_check", dataset, sample, texts.tolist(), answers, prompt_only, positions)
        loaded = load_model(cfg, args.model, str(attributes["model_revision"]))
        settings = ExtractSettings.from_config(cfg, loaded.offloaded, str(attributes["storage_dtype"]))
        identity = {key: attributes[key] for key in IDENTITY}
        identity["batch_size"] = settings.batch_size
        extra = {"extraction_run_id": run.run_id, "git_commit": "check", "created_utc": "check", "offloaded": int(loaded.offloaded)}
        with tempfile.TemporaryDirectory() as folder:
            new = Path(folder) / f"{selection.name}.h5"
            extract_to_cache(
                loaded.model,
                loaded.tokenizer,
                selection,
                Path(folder) / f"{selection.name}.partial.h5",
                new,
                settings,
                identity,
                {**identity, **extra},
                log=log,
            )
            result = compare_rows(stored, positions, new, np.arange(len(sample)))
        passed = result.different_batches_pass(cfg)
        log.info(
            "reproducibility %s rows %s identical %s min_cosine %.6f max_scaled_error %.4f (layer %s) max_abs %.4f %s",
            args.cache,
            result.rows,
            result.rows_identical,
            result.min_cosine,
            result.max_scaled_error,
            result.worst_layer,
            result.max_abs,
            "PASS" if passed else "FAIL",
        )
        print(
            f"{'PASS' if passed else 'FAIL'} {args.model}/{args.cache}: {result.rows} rows, "
            f"min cosine {result.min_cosine:.6f} (>= {cfg.reproducibility.cosine_min}), "
            f"max scaled error {result.max_scaled_error:.4f} (<= {cfg.reproducibility.scaled_error_max}), "
            f"max abs {result.max_abs:.4f}"
        )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
