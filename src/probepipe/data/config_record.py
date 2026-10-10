"""Record raw-file hashes in the config files and keep base.yaml in step.

Section 3.2 requires every downloaded file's SHA-256 in `configs/datasets.yaml`
(the 46 MWE files are listed per concept in `configs/concepts.yaml`, so their
hashes live there). `configs/base.yaml` repeats both blocks and
`tests/test_config.py` asserts the copies are equal, so writing a hash always
mirrors the block back into `base.yaml`. Only the mirrored blocks are rewritten;
the rest of `base.yaml`, including its double-quoted separators, is untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from probepipe.data.download import VIA_FALLBACK, VIA_HUB, RawFile
from probepipe.data.rows import MWE

MIRRORED = ("models", "datasets", "concepts", "gates")
_CONFIGS = "configs"
_BASE = "base.yaml"
_SUFFIX = ".yaml"
_SHA256 = "sha256"
_VIA = "download_via"
_WIDTH = sys.maxsize


class ConfigRecordError(Exception):
    """Raised when a config file does not have the block that has to be edited."""


def record_raw_hashes(root: Path, files: list[RawFile]) -> list[str]:
    """Write each file's SHA-256 into its config file; return the keys changed."""
    by_dataset: dict[str, list[RawFile]] = {}
    for item in files:
        by_dataset.setdefault(item.dataset, []).append(item)
    changed: list[str] = []
    for dataset, items in sorted(by_dataset.items()):
        if dataset == MWE:
            changed.extend(_record_concepts(root, items))
        else:
            changed.extend(_record_dataset(root, dataset, items))
    if changed:
        mirror_into_base(root)
    return changed


def mirror_into_base(root: Path) -> list[str]:
    """Copy each mirrored block of a dedicated config file into base.yaml."""
    base_path = root / _CONFIGS / _BASE
    lines = base_path.read_text(encoding="utf-8").splitlines(keepends=True)
    changed: list[str] = []
    for key in MIRRORED:
        source = root / _CONFIGS / f"{key}{_SUFFIX}"
        if not source.is_file():
            continue
        wanted = source.read_text(encoding="utf-8").splitlines(keepends=True)
        if wanted and not wanted[-1].endswith("\n"):
            wanted[-1] = wanted[-1] + "\n"
        start, end = _block_bounds(lines, key)
        if lines[start:end] == wanted:
            continue
        lines[start:end] = wanted
        changed.append(key)
    if changed:
        base_path.write_text("".join(lines), encoding="utf-8")
    return changed


def _record_concepts(root: Path, files: list[RawFile]) -> list[str]:
    path = root / _CONFIGS / "concepts.yaml"
    document = _load(path)
    entries = document["concepts"]["entries"]
    by_name = {str(entry["name"]): entry for entry in entries}
    changed: list[str] = []
    for item in files:
        entry = by_name.get(item.config_key)
        if entry is None:
            raise ConfigRecordError(f"concepts.yaml has no entry {item.config_key}")
        via = item.via if item.via in (VIA_HUB, VIA_FALLBACK) else entry.get(_VIA)
        if entry.get(_SHA256) != item.sha256 or entry.get(_VIA) != via:
            entry[_SHA256] = item.sha256
            entry[_VIA] = via
            changed.append(f"concepts.entries.{item.config_key}")
    if changed:
        _dump(path, document)
    return changed


def _record_dataset(root: Path, dataset: str, files: list[RawFile]) -> list[str]:
    path = root / _CONFIGS / "datasets.yaml"
    document = _load(path)
    spec = document["datasets"].get(dataset)
    if spec is None:
        raise ConfigRecordError(f"datasets.yaml has no dataset {dataset}")
    changed: list[str] = []
    for item in files:
        if spec.get(_SHA256) != item.sha256:
            spec[_SHA256] = item.sha256
            changed.append(f"datasets.{dataset}.{_SHA256}")
    if changed:
        _dump(path, document)
    return changed


def _block_bounds(lines: list[str], key: str) -> tuple[int, int]:
    head = f"{key}:"
    start = None
    for index, line in enumerate(lines):
        if line.rstrip("\n") == head:
            start = index
            break
    if start is None:
        raise ConfigRecordError(f"{_BASE} has no top-level block {head}")
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index][:1] not in (" ", "\t", "\n", "#"):
            end = index
            break
    return start, end


def _load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ConfigRecordError(f"{path} is not a mapping")
    return document


def _dump(path: Path, document: dict) -> None:
    text = yaml.safe_dump(
        document,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=_WIDTH,
    )
    path.write_text(text, encoding="utf-8")
