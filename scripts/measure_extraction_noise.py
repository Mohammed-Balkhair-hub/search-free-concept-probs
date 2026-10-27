"""Measure the extraction noise floor (Section 9.1.14): re-extract a cache with other batchings.

    python scripts/measure_extraction_noise.py --model tinyllama --cache mwe_dev
    python scripts/measure_extraction_noise.py --model qwen1.5b --cache mwe --concepts held_out   # T12

Every row of the chosen concepts is extracted again under each batching
(`--batchings`, as batch:window[:asc]), and compared with the stored cache:

- activations: rows bit-identical, max abs difference, min cosine, max error in
  units of the dimension's standard deviation (the Section 3.10 rule);
- probes: `mm`, `lw` and `oas` fitted on the fit split of each copy (seed from
  the config) and scored on the thr split, at each `--layers`: the AUROC change
  and the cosine between the two directions.

Writes `logs/<run_id>/extraction_noise.csv` (one row per batching, layer,
concept and estimator) and `extraction_noise_summary.csv`. The re-extracted
caches go to a temporary folder and are deleted.
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.data.manifest import read_rows, rows_path
from probepipe.directions import get_estimator
from probepipe.extract.cache import IDENTITY, cache_paths, read_attributes, read_layer, read_row_ids
from probepipe.extract.extractor import ExtractSettings, extract_to_cache
from probepipe.extract.model import load_model
from probepipe.extract.reproducibility import compare_rows
from probepipe.extract.selection import Selection
from probepipe.logging.run import start_run
from probepipe.metrics import auroc
from probepipe.splits import copied_layer, splits_path

TASK_ID = "QC"
OWNER = "MB"
ESTIMATORS = ("mm", "lw", "oas")


def parse_batching(text: str) -> dict:
    parts = text.split(":")
    change = {"batch_size": int(parts[0]), "window_rows": int(parts[1])}
    if len(parts) > 2 and parts[2] == "asc":
        change["sort_descending"] = False
    return change


def main() -> None:
    configure_process()
    root = repo_root()
    cfg = load_config(root=root)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(str(key) for key in cfg.models))
    parser.add_argument("--cache", required=True)
    parser.add_argument("--concepts", default="all", help="'all', 'held_out', or a comma-separated list")
    parser.add_argument("--batchings", nargs="+", default=["16:1000", "32:2048:asc", "64:4096"])
    parser.add_argument("--layers", nargs="+", type=int, default=None, help="default: 1, the copied layer, L")
    args = parser.parse_args()
    stored, _ = cache_paths(cfg, root, args.model, args.cache)
    attributes = read_attributes(stored)
    dataset = args.cache.split(str(cfg.extract.name_separator))[0]
    n_blocks = int(attributes["n_blocks"])
    layers = args.layers or [1, copied_layer(cfg, n_blocks), n_blocks]
    with start_run(task_id=TASK_ID, owner=OWNER, overrides={"model": args.model, "dataset": dataset}, root=root) as run:
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        row_ids = read_row_ids(stored)
        manifest = read_rows(rows_path(cfg, root, dataset)).to_pandas()
        table = pd.DataFrame({"row_id": row_ids}).merge(manifest, on="row_id", how="left")
        split = pd.read_parquet(splits_path(cfg, root, dataset, int(cfg.seed)), columns=["row_id", "split"])
        table = table.merge(split, on="row_id", how="left", validate="one_to_one")
        if args.concepts == "held_out":
            wanted = [str(entry.name) for entry in cfg.concepts.entries if str(entry.role) == "held_out"]
        elif args.concepts == "all":
            wanted = sorted(table["concept"].unique())
        else:
            wanted = args.concepts.split(",")
        keep = np.flatnonzero(table["concept"].isin(wanted).to_numpy())
        part = table.iloc[keep].reset_index(drop=True)
        prompt_only = bool(int(attributes["prompt_only"]))
        texts = part["prompt_text"] if prompt_only else part["text"]
        answers = [""] * len(part) if prompt_only else part["answer_text"].tolist()
        selection = Selection(f"{args.cache}_noise", dataset, part["row_id"].tolist(), texts.tolist(), answers, prompt_only, keep)
        loaded = load_model(cfg, args.model, str(attributes["model_revision"]))
        base = ExtractSettings.from_config(cfg, loaded.offloaded, str(attributes["storage_dtype"]))
        stored_slabs = {layer: read_layer(stored, layer)[keep] for layer in layers}
        labels = part["label"].to_numpy()
        items = part["item_id"].to_numpy()
        names = cfg.splits.names
        probe_rows, summary_rows = [], []
        with tempfile.TemporaryDirectory() as folder:
            for text in args.batchings:
                settings = ExtractSettings(**{**base.__dict__, **parse_batching(text)})
                identity = {key: attributes[key] for key in IDENTITY}
                identity["batch_size"] = settings.batch_size
                extra = {"extraction_run_id": run.run_id, "git_commit": "noise", "created_utc": "noise", "offloaded": int(loaded.offloaded)}
                name = f"rebatch_{text.replace(':', '_')}"
                new = Path(folder) / f"{name}.h5"
                extract_to_cache(loaded.model, loaded.tokenizer, selection, Path(folder) / f"{name}.partial.h5", new, settings, identity, {**identity, **extra}, log=log)
                result = compare_rows(stored, keep, new, np.arange(len(keep)))
                summary_rows.append({"batching": text, "rows": result.rows, "rows_identical": result.rows_identical, "max_abs": result.max_abs, "min_cosine": result.min_cosine, "max_scaled_error": result.max_scaled_error, "passes_rule": result.different_batches_pass(cfg)})
                for layer in layers:
                    x, y = stored_slabs[layer], read_layer(new, layer)
                    for concept in wanted:
                        mask = (part["concept"] == concept).to_numpy()
                        fit = mask & (part["split"] == str(names.fit)).to_numpy()
                        thr = mask & (part["split"] == str(names.thr)).to_numpy()
                        for estimator in ESTIMATORS:
                            a = get_estimator(estimator, cfg).fit(x[fit], labels[fit], items[fit], int(cfg.seed))
                            b = get_estimator(estimator, cfg).fit(y[fit], labels[fit], items[fit], int(cfg.seed))
                            auroc_a = auroc(labels[thr], a.score(x[thr]))
                            auroc_b = auroc(labels[thr], b.score(y[thr]))
                            cosine = float(a.beta @ b.beta / (np.linalg.norm(a.beta) * np.linalg.norm(b.beta)))
                            probe_rows.append({"batching": text, "layer": layer, "concept": concept, "estimator": estimator, "auroc_stored": auroc_a, "auroc_new": auroc_b, "abs_delta_auroc": abs(auroc_a - auroc_b), "beta_cosine": cosine, "lambda_stored": a.lam})
                log.info("batching %s %s", text, summary_rows[-1])
        probes = pd.DataFrame(probe_rows)
        summary = pd.DataFrame(summary_rows)
        by_estimator = probes.groupby("estimator").agg(max_abs_delta_auroc=("abs_delta_auroc", "max"), mean_abs_delta_auroc=("abs_delta_auroc", "mean"), min_beta_cosine=("beta_cosine", "min"))
        probes.to_csv(run.log_dir / "extraction_noise.csv", index=False)
        summary.to_csv(run.log_dir / "extraction_noise_summary.csv", index=False)
        run.record_output(run.log_dir / "extraction_noise.csv")
        print(summary.to_string(index=False))
        print(by_estimator.round(4).to_string())
        print(f"written to {run.log_dir}")


if __name__ == "__main__":
    main()
