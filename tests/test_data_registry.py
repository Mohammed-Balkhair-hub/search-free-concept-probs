"""The data registry: recorded hashes catch a changed or missing data file."""

from __future__ import annotations

from pathlib import Path

import pytest

from probepipe.config.loader import load_config, repo_root
from probepipe.data.registry import (
    FAIL,
    MISSING,
    PASS,
    RegistryError,
    check_all,
    entry_for,
    lineage_problem,
    load_registry,
    manifest_versions,
    require_registered,
    save_registry,
)

_ROWS = "data/manifests/mwe/rows.parquet"


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _root_with_file(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    target = tmp_path / _ROWS
    target.parent.mkdir(parents=True)
    target.write_bytes(b"rows")
    return tmp_path


def test_record_then_check_passes(cfg, tmp_path: Path) -> None:
    root = _root_with_file(tmp_path)
    save_registry(root, {_ROWS: entry_for(cfg, root, _ROWS, "file")})
    assert [result.status for result in check_all(cfg, root)] == [PASS]
    require_registered(cfg, root, root / _ROWS)
    assert b"\r\n" not in (root / "configs" / "data_registry.yaml").read_bytes()


def test_a_changed_file_fails_and_is_refused(cfg, tmp_path: Path) -> None:
    root = _root_with_file(tmp_path)
    save_registry(root, {_ROWS: entry_for(cfg, root, _ROWS, "file")})
    (root / _ROWS).write_bytes(b"other rows")
    assert [result.status for result in check_all(cfg, root)] == [FAIL]
    with pytest.raises(RegistryError):
        require_registered(cfg, root, root / _ROWS)


def test_missing_and_unregistered_files(cfg, tmp_path: Path) -> None:
    root = _root_with_file(tmp_path)
    save_registry(root, {_ROWS: entry_for(cfg, root, _ROWS, "file")})
    (root / _ROWS).unlink()
    assert [result.status for result in check_all(cfg, root)] == [MISSING]
    other = root / "data" / "manifests" / "tqa" / "rows.parquet"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"tqa")
    with pytest.raises(RegistryError):
        require_registered(cfg, root, other)


def test_committed_registry_covers_every_shared_data_file() -> None:
    entries = load_registry(repo_root())
    kinds = [entry["kind"] for entry in entries.values()]
    assert kinds.count("file") == 4
    assert kinds.count("splits") == 33
    assert kinds.count("cache") >= 2
    for path, entry in entries.items():
        if entry["kind"] == "cache":
            assert entry["manifest"] in manifest_versions(entries[_ROWS]) or "/mwe" not in path
            assert lineage_problem(entries, entry) == ""


def test_record_keeps_previous_manifest_versions(cfg, tmp_path: Path) -> None:
    root = _root_with_file(tmp_path)
    old = {**entry_for(cfg, root, _ROWS, "file"), "previous": ["aaaa"]}
    (root / _ROWS).write_bytes(b"rows with surface features")
    entry = entry_for(cfg, root, _ROWS, "file", old)
    assert entry["previous"] == ["aaaa"]
    assert manifest_versions(entry) == [entry["xxhash"], "aaaa"]


def test_cache_lineage_must_reach_a_registered_manifest() -> None:
    entries = {
        _ROWS: {"kind": "file", "xxhash": "new", "previous": ["old"]},
        "data/cache/m/a.h5": {"kind": "cache", "xxhash": "c1", "manifest": "old"},
        "data/cache/m/b.h5": {"kind": "cache", "xxhash": "c2", "manifest": "new"},
        "data/cache/m/c.h5": {"kind": "cache", "xxhash": "c3", "manifest": "stranger"},
    }
    assert lineage_problem(entries, entries["data/cache/m/a.h5"]) == ""
    assert lineage_problem(entries, entries["data/cache/m/b.h5"]) == ""
    assert "stranger" in lineage_problem(entries, entries["data/cache/m/c.h5"])
    assert lineage_problem(entries, entries[_ROWS]) == ""
