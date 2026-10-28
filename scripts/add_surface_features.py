"""Task T10 entry point: fill the nine surface-feature columns of every row manifest.

    python scripts/add_surface_features.py                  # refuses while caches depend on a manifest
    python scripts/add_surface_features.py --dataset tqa
    python scripts/add_surface_features.py --allow-stale-caches

Each `data/manifests/<dataset>/rows.parquet` gets its surface columns
(Section 5.2) and, where empty, `n_chars_prompt`. The new file is validated
against Section 2.4.1 before it replaces the old one, and a second run gives
the same bytes. No dataset text is logged.

T03 records the xxhash of the whole `rows.parquet` in each cache's
`manifest_xxhash`, and `configs/data_registry.yaml` registers both. Filling the
columns changes that hash, so the script stops when a registered cache was built
from the manifest, unless `--allow-stale-caches` is given.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.data.hashes import xxhash_file
from probepipe.data.manifest import rows_path
from probepipe.data.registry import load_registry
from probepipe.data.surface_features import update_manifest
from probepipe.logging.run import start_run

TASK_ID = "T10"
OWNER = "SA"
CACHE_KIND = "cache"


def dependent_caches(root: Path, manifest_hash: str) -> list[str]:
    """Registered caches whose `manifest_xxhash` is this manifest's current hash."""
    entries = load_registry(root)
    return sorted(
        path
        for path, entry in entries.items()
        if str(entry.get("kind")) == CACHE_KIND and str(entry.get("manifest")) == manifest_hash
    )


def main() -> None:
    configure_process()
    root = repo_root()
    cfg = load_config(root=root)
    datasets = [str(name) for name in cfg.data.build_datasets]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=datasets, action="append", help="repeatable; default all")
    parser.add_argument(
        "--allow-stale-caches",
        action="store_true",
        help="update a manifest even though registered caches record its old hash",
    )
    args = parser.parse_args()
    chosen = args.dataset or datasets
    chunk = int(cfg.hash_chunk_bytes)
    blocked = {}
    for dataset in chosen:
        path = rows_path(cfg, root, dataset)
        if not path.is_file():
            raise SystemExit(f"{path} is missing; run scripts/build_manifests.py first")
        caches = dependent_caches(root, xxhash_file(path, chunk))
        if caches:
            blocked[dataset] = caches
    if blocked and not args.allow_stale_caches:
        lines = [f"  {dataset}: {', '.join(caches)}" for dataset, caches in blocked.items()]
        raise SystemExit(
            "these manifests have registered caches built from their current bytes; "
            "updating them would make the caches' manifest_xxhash stale:\n" + "\n".join(lines)
        )
    with start_run(task_id=TASK_ID, owner=OWNER, root=root) as run:
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        for dataset in chosen:
            path = rows_path(cfg, root, dataset)
            old_hash, new_hash = update_manifest(path, cfg)
            run.record_output(path)
            log.info("surface_features %s old_xxhash %s new_xxhash %s", dataset, old_hash, new_hash)
            if dataset in blocked:
                log.warning("surface_features %s stale caches %s", dataset, blocked[dataset])
            print(f"{dataset}: {old_hash} -> {new_hash}")
        print(f"run_id {run.run_id}")


if __name__ == "__main__":
    main()
