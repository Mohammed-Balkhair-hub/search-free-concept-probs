"""Task T10 entry point: fill the nine surface-feature columns of every row manifest.

    python scripts/add_surface_features.py
    python scripts/add_surface_features.py --dataset tqa

Each `data/manifests/<dataset>/rows.parquet` gets its surface columns
(Section 5.2) and, where empty, `n_chars_prompt`. The new file is validated
against Section 2.4.1 and checked to differ from the old one only in those
columns before it replaces it; a second run gives the same bytes. No dataset
text is logged.

The manifest's file xxhash changes, so the script refreshes that manifest's
entry in `configs/data_registry.yaml` (commit it with the change). Caches keep
their `manifest_xxhash` attribute, which still names the manifest bytes they were
built from; their `row_id`s and `text` are unchanged, and the registry checks a
cache against its own recorded manifest, not the current file.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.data.manifest import rows_path
from probepipe.data.registry import entry_for, load_registry, manifest_versions, save_registry
from probepipe.data.surface_features import update_manifest
from probepipe.logging.run import start_run

TASK_ID = "T10"
OWNER = "SA"
FILE_KIND = "file"
CACHE_KIND = "cache"


def built_from(entries: dict, manifest_hash: str) -> list[str]:
    """Registered caches whose recorded manifest is `manifest_hash`."""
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
    args = parser.parse_args()
    chosen = args.dataset or datasets
    for dataset in chosen:
        path = rows_path(cfg, root, dataset)
        if not path.is_file():
            raise SystemExit(f"{path} is missing; run scripts/build_manifests.py first")
    with start_run(task_id=TASK_ID, owner=OWNER, root=root) as run:
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        entries = load_registry(root)
        refreshed = False
        for dataset in chosen:
            path = rows_path(cfg, root, dataset)
            old_hash, new_hash = update_manifest(path, cfg)
            run.record_output(path)
            log.info("surface_features %s old_xxhash %s new_xxhash %s", dataset, old_hash, new_hash)
            caches = built_from(entries, old_hash)
            if caches:
                log.info("surface_features %s caches built from %s: %s", dataset, old_hash, caches)
            relative = path.relative_to(root).as_posix()
            if relative in entries and str(entries[relative]["xxhash"]) != new_hash:
                old_entry = entries[relative]
                previous = manifest_versions(old_entry)
                entries[relative] = entry_for(cfg, root, relative, FILE_KIND)
                entries[relative]["previous"] = previous
                refreshed = True
                log.info("registry %s %s -> %s", relative, old_hash, new_hash)
            print(f"{dataset}: {old_hash} -> {new_hash}")
        if refreshed:
            save_registry(root, entries)
            print("configs/data_registry.yaml refreshed; commit it with this change")
        print(f"run_id {run.run_id}")


if __name__ == "__main__":
    main()
