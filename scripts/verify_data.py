"""Check the local data files against `configs/data_registry.yaml`.

    python scripts/verify_data.py              # check every registered file
    python scripts/verify_data.py --record     # add or refresh entries for the files present

`data/` is git-ignored, so every machine builds its own copy. This prints one
line per registered file (PASS, FAIL or MISSING) and exits with status 1 if any
file differs. Run it after building data and before running experiments.

`--record` hashes the row manifests, split files and caches found on disk and
writes them to the registry. Use it only when the data is meant to change (a
new cache, a rebuilt manifest), and commit the registry with the change.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.loader import load_config, repo_root
from probepipe.data.registry import FAIL, MISSING, check_all, entry_for, load_registry, save_registry


def discover(cfg, root: Path) -> dict[str, str]:
    """Every data file the registry knows how to hash: path -> kind."""
    found: dict[str, str] = {}
    manifests = root / str(cfg.data.manifest_dirname)
    for dataset in cfg.data.build_datasets:
        folder = manifests / str(dataset)
        rows = folder / str(cfg.data.rows_filename)
        if rows.is_file():
            found[rows.relative_to(root).as_posix()] = "file"
        prefix = str(cfg.splits.filename_template).split("{")[0]
        for path in sorted(folder.glob(f"{prefix}*.parquet")):
            found[path.relative_to(root).as_posix()] = "splits"
    caches = root / str(cfg.extract.cache_dirname)
    for path in sorted(caches.glob(f"*/*{cfg.extract.cache_suffix}")):
        if not path.name.endswith(str(cfg.cache.partial_suffix)):
            found[path.relative_to(root).as_posix()] = "cache"
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true", help="add or refresh entries for the files on disk")
    args = parser.parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    if args.record:
        entries = load_registry(root)
        for relative, kind in discover(cfg, root).items():
            entries[relative] = entry_for(cfg, root, relative, kind, entries.get(relative))
            print(f"recorded {kind:6} {relative} {entries[relative]['xxhash']}")
        save_registry(root, entries)
        return
    results = check_all(cfg, root)
    if not results:
        raise SystemExit("the registry is empty; run with --record first")
    for result in results:
        extra = f" ({result.detail}; expected {result.expected}, found {result.actual})" if result.status == FAIL else ""
        print(f"{result.status:7} {result.kind:6} {result.path}{extra}")
    failed = [result for result in results if result.status == FAIL]
    missing = [result for result in results if result.status == MISSING]
    print(f"{len(results) - len(failed) - len(missing)} pass, {len(failed)} fail, {len(missing)} missing")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
