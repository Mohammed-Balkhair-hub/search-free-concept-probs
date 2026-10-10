"""Task T02 acceptance tests (a) to (e), run against the built manifests.

These need `data/raw/` and `data/manifests/` on the machine, so they are
skipped where the data is not present (GitHub Actions). Build them with
`python scripts/build_manifests.py`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from probepipe.config.loader import load_config, repo_root
from probepipe.data.build import build_dataset
from probepipe.data.cap import load_token_counter
from probepipe.data.manifest import (
    COLUMNS,
    build_log_path,
    read_rows,
    rows_path,
    sample_indices,
    take_rows,
    write_rows,
)
from probepipe.schemas.rows import SchemaError, validate_rows

_FIXTURE_DIR = "tests/fixtures"
_NONE = "(none)"


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def root() -> Path:
    return repo_root()


@pytest.fixture(scope="module")
def datasets(cfg) -> list[str]:
    return [str(name) for name in cfg.data.build_datasets]


def _require(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"{path} is absent; run scripts/build_manifests.py first")


def read_log(path: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Parse `build.log` into its top-level values and its indented blocks."""
    values: dict[str, str] = {}
    blocks: dict[str, list[str]] = {}
    current = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "":
            continue
        if not line.startswith(" "):
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                values[parts[0]] = parts[1]
            else:
                current = parts[0]
                blocks[current] = []
            continue
        entry = line.strip()
        if current:
            blocks[current].append(entry)
        key, _, rest = entry.partition(" ")
        values[key] = rest
    return values, blocks


# (a) the Section 2.4.1 validator passes on all four manifests.
def test_validator_passes_on_every_manifest(cfg, root, datasets) -> None:
    for dataset in datasets:
        path = rows_path(cfg, root, dataset)
        _require(path)
        validate_rows(path)


# (b) row counts, with every drop logged.
def test_mwe_row_count_or_the_logged_short_files(cfg, root) -> None:
    path = rows_path(cfg, root, "mwe")
    _require(path)
    values, blocks = read_log(build_log_path(cfg, root, "mwe"))
    per_file = int(cfg.datasets.mwe.items_per_concept)
    n_concepts = len(cfg.concepts.entries)
    full_items = n_concepts * per_file
    items_read = int(values["items_read"])
    rows_written = int(values["rows_written"])
    assert read_rows(path).num_rows == rows_written
    short = [] if blocks["short_files"] == [_NONE] else blocks["short_files"]
    missing = sum(per_file - int(entry.split()[-1]) for entry in short)
    assert items_read == full_items - missing
    assert rows_written == (items_read - int(values["items_dropped"])) * len(("p", "n"))
    if rows_written != full_items * len(("p", "n")):
        assert short, "a lower count must come with the list of short files"


def test_tqa_has_the_expected_row_count(cfg, root) -> None:
    path = rows_path(cfg, root, "tqa")
    _require(path)
    expected = int(cfg.datasets.tqa.n_records) * len(("p", "n"))
    assert read_rows(path).num_rows == expected


@pytest.mark.parametrize("dataset", ["halud", "haluqa"])
def test_halueval_row_counts_account_for_every_drop(cfg, root, dataset: str) -> None:
    path = rows_path(cfg, root, dataset)
    _require(path)
    values, blocks = read_log(build_log_path(cfg, root, dataset))
    items = int(cfg.datasets[dataset].n_items)
    dropped = int(values["items_dropped"])
    rows_written = int(values["rows_written"])
    both = len(("p", "n"))
    assert rows_written == (items - dropped) * both
    assert read_rows(path).num_rows == rows_written
    logged = [] if blocks["dropped_rows"] == [_NONE] else blocks["dropped_rows"]
    assert len(logged) == dropped * both


# (c) five rows per dataset match the manifest byte for byte.
def test_fixture_rows_match_the_manifest(cfg, root, datasets, tmp_path: Path) -> None:
    for dataset in datasets:
        path = rows_path(cfg, root, dataset)
        _require(path)
        name = str(cfg.data.fixture_filename_template).format(dataset=dataset)
        fixture = root / _FIXTURE_DIR / name
        _require(fixture)
        table = read_rows(path)
        indices = sample_indices(table.num_rows, int(cfg.data.fixture_rows_per_dataset))
        rebuilt = tmp_path / name
        write_rows(take_rows(table, indices), rebuilt, cfg)
        assert rebuilt.read_bytes() == fixture.read_bytes(), dataset


def test_every_fixture_row_is_listed_for_the_hand_check(cfg, root, datasets) -> None:
    pending = root / _FIXTURE_DIR / str(cfg.data.fixture_pending_check_filename)
    _require(pending)
    text = pending.read_text(encoding="utf-8")
    assert "PENDING HUMAN CHECK" in text
    for dataset in datasets:
        name = str(cfg.data.fixture_filename_template).format(dataset=dataset)
        fixture = root / _FIXTURE_DIR / name
        _require(fixture)
        for row_id in pq.read_table(fixture).column("row_id").to_pylist():
            assert f"`{row_id}`" in text


# (d) building twice from the same raw files gives the same Parquet payload.
def test_second_build_reproduces_the_payload(cfg, root, datasets, tmp_path: Path) -> None:
    raw = root / str(cfg.data.raw_dirname)
    _require(raw)
    log = logging.getLogger("probepipe.test.t02")
    counter = load_token_counter(cfg)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "raw").symlink_to(raw, target_is_directory=True)
    for dataset in datasets:
        committed = rows_path(cfg, root, dataset)
        _require(committed)
        report = build_dataset(cfg, tmp_path, dataset, counter, log)
        assert report.manifest_xxhash
        assert rows_path(cfg, tmp_path, dataset).read_bytes() == committed.read_bytes(), dataset
        assert build_log_path(cfg, tmp_path, dataset).read_text(
            encoding="utf-8"
        ) == build_log_path(cfg, root, dataset).read_text(encoding="utf-8"), dataset


# (e) labels are 0 or 1 and every item has exactly one row of each.
def test_labels_and_item_pairing(cfg, root, datasets) -> None:
    positive = int(cfg.labels.positive)
    negative = int(cfg.labels.negative)
    for dataset in datasets:
        path = rows_path(cfg, root, dataset)
        _require(path)
        table = read_rows(path)
        labels = table.column("label").to_pylist()
        assert set(labels) <= {positive, negative}, dataset
        seen: dict[str, list[int]] = {}
        for item_id, label in zip(table.column("item_id").to_pylist(), labels):
            seen.setdefault(item_id, []).append(label)
        assert all(sorted(pair) == [negative, positive] for pair in seen.values()), dataset
        assert len(seen) * len(("p", "n")) == table.num_rows, dataset


def test_column_order_and_concept_coverage(cfg, root, datasets) -> None:
    for dataset in datasets:
        path = rows_path(cfg, root, dataset)
        _require(path)
        table = read_rows(path)
        assert table.schema.names == list(COLUMNS), dataset
        concepts = set(table.column("concept").to_pylist())
        if dataset == "mwe":
            assert concepts == {str(entry.name) for entry in cfg.concepts.entries}
        else:
            assert concepts == {dataset}


def test_validator_rejects_a_manifest_with_a_broken_pair(cfg, root, tmp_path: Path) -> None:
    path = rows_path(cfg, root, "tqa")
    _require(path)
    table = read_rows(path)
    broken = tmp_path / "broken.parquet"
    write_rows(take_rows(table, [0]), broken, cfg)
    with pytest.raises(SchemaError):
        validate_rows(broken)
