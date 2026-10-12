"""Task T03 entry point: extract hidden states into the HDF5 cache of Section 2.3.

    python scripts/extract.py --model tinyllama --dataset mwe --subset dev
    python scripts/extract.py --model tinyllama --dataset mwe --subset dev --prompt-only
    python scripts/extract.py --model qwen1.5b --dataset mwe
    python scripts/extract.py --model tinyllama --dataset mwe --limit-rows 64   # quick check

Writes `data/cache/<model>/<name>.partial.h5` and renames it to `<name>.h5`
when every row is in. If a run stops, run the same command again: it resumes
from the last finished window of the partial file. A model whose revision is
not yet pinned has it resolved and recorded in `configs/models.yaml`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.data.hashes import xxhash_file
from probepipe.data.manifest import read_rows, rows_path
from probepipe.extract.cache import cache_paths
from probepipe.extract.extractor import ExtractSettings, extract_to_cache
from probepipe.extract.model import load_model, resolve_revision, tokenizer_hash
from probepipe.extract.selection import select_rows
from probepipe.logging.run import git_commit, start_run

TASK_ID = "T03"
OWNER = "MB"


def parse_args(cfg) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(cfg.model), choices=sorted(str(key) for key in cfg.models))
    parser.add_argument("--dataset", default=str(cfg.dataset), choices=list(cfg.data.build_datasets))
    parser.add_argument(
        "--subset",
        default=None,
        choices=[str(cfg.extract.dev_subset)],
        help="the development subset: development plus held-out concepts",
    )
    parser.add_argument("--prompt-only", action="store_true", help="S0 rows: prompt text, empty answer")
    parser.add_argument("--limit-rows", type=int, default=None, help="debug: only the first N rows")
    parser.add_argument(
        "--storage-dtype",
        default=None,
        choices=[str(cfg.cache.storage_dtype), str(cfg.extract.fallback_storage_dtype)],
        help="float32 only when a float16 run stops on the activation range check",
    )
    parser.add_argument("--no-progress", action="store_true", help="hide the progress bars")
    return parser.parse_args()


def main() -> None:
    configure_process()
    root = repo_root()
    args = parse_args(load_config(root=root))
    overrides = {"model": args.model, "dataset": args.dataset}
    if args.limit_rows is not None:
        overrides["limit_rows"] = args.limit_rows
    with start_run(task_id=TASK_ID, owner=OWNER, overrides=overrides, root=root) as run:
        cfg = load_config(overrides=overrides, root=root)
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        manifest = rows_path(cfg, root, args.dataset)
        if not manifest.is_file():
            raise SystemExit(f"{manifest} is missing; run scripts/build_manifests.py first")
        manifest_hash = xxhash_file(manifest, int(cfg.hash_chunk_bytes))
        selection = select_rows(
            cfg, read_rows(manifest), args.dataset, args.subset, args.prompt_only, args.limit_rows
        )
        final, partial = cache_paths(cfg, root, args.model, selection.name)
        if final.exists():
            raise SystemExit(f"{final} already exists; delete it to extract again")
        revision = resolve_revision(cfg, args.model, root=root, record=True)
        log.info("model %s revision %s", args.model, revision)
        loaded = load_model(cfg, args.model, revision)
        log.info("device_map blocks %s offloaded %s", loaded.blocks_by_device, int(loaded.offloaded))
        settings = ExtractSettings.from_config(cfg, loaded.offloaded, args.storage_dtype)
        spec = cfg.models[args.model]
        identity = {
            "model_id": str(spec.hub_id),
            "model_revision": revision,
            "tokenizer_hash": tokenizer_hash(cfg, args.model, revision),
            "dtype_compute": str(cfg.load.dtype),
            "storage_dtype": settings.storage_dtype,
            "position": str(cfg.extract.position),
            "max_len": settings.max_len,
            "batch_size": settings.batch_size,
            "n_blocks": int(spec.blocks),
            "hidden_size": int(spec.hidden),
            "manifest_xxhash": manifest_hash,
            "prompt_only": int(args.prompt_only),
        }
        attributes = dict(identity)
        attributes.update(
            {
                "extraction_run_id": run.run_id,
                "git_commit": git_commit(root),
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "offloaded": int(loaded.offloaded),
            }
        )
        result = extract_to_cache(
            loaded.model,
            loaded.tokenizer,
            selection,
            partial,
            final,
            settings,
            identity,
            attributes,
            log=log,
            progress=not args.no_progress,
        )
        run.record_output(result.path)
        log.info("cache %s rows %s", result.path, result.rows)
        log.info("rows_this_run %s windows_resumed %s", result.rows_this_run, result.windows_resumed)
        log.info("rows_per_second %.2f wall_seconds %.1f", result.rows_per_second, result.wall_seconds)
        log.info("peak_gpu_bytes_extract %s", result.peak_gpu_bytes)
        log.info("max_abs_activation %.4f", result.max_abs)
        log.info(
            "truncated_rows %s answers_over_cap %s longest_answer_tokens %s",
            result.truncated_rows,
            result.answers_over_cap,
            result.longest_answer_tokens,
        )
        print(
            f"{result.path.name}: rows={result.rows} rows_per_second={result.rows_per_second:.1f} "
            f"wall_seconds={result.wall_seconds:.1f} peak_gpu_gib={result.peak_gpu_bytes / 2**30:.2f} "
            f"max_abs={result.max_abs:.2f}"
        )


if __name__ == "__main__":
    main()
