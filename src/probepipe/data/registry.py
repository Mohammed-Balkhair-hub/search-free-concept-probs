"""The data registry: expected hashes of the git-ignored data files.

`data/` is not in git, so each machine builds its own manifests, splits and
caches. `configs/data_registry.yaml` records the hash each file must have, so
anyone can check that their copy is the one the results were computed from.

Three kinds of entry, each hashed so that the value does not depend on
library versions where that can be avoided:

- `file`: xxhash of the file bytes (row manifests, written byte-reproducibly by T02);
- `splits`: T04's table xxhash of a split manifest (independent of Parquet versions);
- `cache`: xxhash of a cache's `acts` payload (T03), plus a check that the
  cache's `manifest_xxhash` attribute names the registered manifest it was built from.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from omegaconf import DictConfig

from probepipe.data.hashes import xxhash_file

REGISTRY_FILE = "configs/data_registry.yaml"
KINDS = ("file", "splits", "cache")
_FILE, _SPLITS, _CACHE = KINDS
_ENTRIES = "entries"
_KIND = "kind"
_XXHASH = "xxhash"
_MANIFEST = "manifest"
PASS = "PASS"
FAIL = "FAIL"
MISSING = "MISSING"


class RegistryError(Exception):
    """Raised when a registered data file is missing or has another hash."""


@dataclass(frozen=True)
class Check:
    """The outcome of checking one registered file."""

    path: str
    kind: str
    status: str
    expected: str
    actual: str
    detail: str = ""


def load_registry(root: Path) -> dict:
    """The registry as a mapping `{path: {kind, xxhash[, manifest]}}`."""
    path = Path(root) / REGISTRY_FILE
    if not path.is_file():
        return {}
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return dict(document.get(_ENTRIES) or {})


def save_registry(root: Path, entries: dict) -> None:
    """Write the registry with sorted paths and LF line endings."""
    document = {_ENTRIES: {key: entries[key] for key in sorted(entries)}}
    text = yaml.safe_dump(document, sort_keys=False, default_flow_style=False, width=sys.maxsize)
    path = Path(root) / REGISTRY_FILE
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def content_hash(cfg: DictConfig, path: Path, kind: str) -> str:
    """The registry hash of one file."""
    if kind == _FILE:
        return xxhash_file(path, int(cfg.hash_chunk_bytes))
    if kind == _SPLITS:
        from probepipe.splits.core import read_splits, table_xxhash

        return table_xxhash(read_splits(path))
    if kind == _CACHE:
        from probepipe.extract.cache import acts_xxhash

        return acts_xxhash(path)
    raise RegistryError(f"unknown registry kind {kind}")


def entry_for(cfg: DictConfig, root: Path, relative: str, kind: str) -> dict:
    """A new registry entry for a file as it is on disk now."""
    path = Path(root) / relative
    entry = {_KIND: kind, _XXHASH: content_hash(cfg, path, kind)}
    if kind == _CACHE:
        from probepipe.extract.cache import read_attributes

        entry[_MANIFEST] = str(read_attributes(path)["manifest_xxhash"])
    return entry


def check_entry(cfg: DictConfig, root: Path, relative: str, entry: dict) -> Check:
    """Compare one registered file with the copy on this machine."""
    kind = str(entry[_KIND])
    expected = str(entry[_XXHASH])
    path = Path(root) / relative
    if not path.is_file():
        return Check(relative, kind, MISSING, expected, "")
    actual = content_hash(cfg, path, kind)
    if actual != expected:
        return Check(relative, kind, FAIL, expected, actual, "content differs")
    if kind == _CACHE:
        from probepipe.extract.cache import read_attributes

        built_from = str(read_attributes(path)["manifest_xxhash"])
        if built_from != str(entry[_MANIFEST]):
            return Check(relative, kind, FAIL, expected, actual, f"built from manifest {built_from}")
    return Check(relative, kind, PASS, expected, actual)


def check_all(cfg: DictConfig, root: Path) -> list[Check]:
    """Check every registered file, in path order."""
    entries = load_registry(root)
    return [check_entry(cfg, root, key, entries[key]) for key in sorted(entries)]


def require_registered(cfg: DictConfig, root: Path, path: Path) -> None:
    """Raise unless `path` is registered and matches its hash.

    Experiment entry points call this on their inputs, so a run never uses a
    manifest, split file or cache that differs from the shared one.
    """
    root = Path(root)
    relative = Path(path).resolve().relative_to(root.resolve()).as_posix()
    entries = load_registry(root)
    if relative not in entries:
        raise RegistryError(f"{relative} is not in {REGISTRY_FILE}; record it with scripts/verify_data.py --record")
    result = check_entry(cfg, root, relative, entries[relative])
    if result.status != PASS:
        raise RegistryError(
            f"{relative}: {result.status} {result.detail}; expected {result.expected}, found {result.actual or 'nothing'}"
        )
