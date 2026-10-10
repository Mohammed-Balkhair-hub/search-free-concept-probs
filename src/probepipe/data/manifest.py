"""Assemble, write and report a row manifest (Section 2.4.1).

The build is a pure function of the hash-verified bytes in `data/raw/`: fixed
row order, fixed column order, fixed compression, and no timestamp or random
state in the payload, so two builds from the same raw files give Parquet files
with the same xxhash.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig

from probepipe.data.download import RawFile
from probepipe.data.hashes import xxhash_file

COLUMNS = (
    "row_id",
    "item_id",
    "dataset",
    "concept",
    "label",
    "prompt_text",
    "answer_text",
    "text",
    "source_file",
    "source_index",
    "n_chars_answer",
    "n_words_answer",
    "n_punct_answer",
    "n_digits_answer",
    "n_upper_answer",
    "n_sentences_answer",
    "mean_word_len_answer",
    "ends_with_period",
    "type_token_ratio_answer",
    "n_chars_prompt",
)
SURFACE_COLUMNS = (
    "n_chars_answer",
    "n_words_answer",
    "n_punct_answer",
    "n_digits_answer",
    "n_upper_answer",
    "n_sentences_answer",
    "mean_word_len_answer",
    "ends_with_period",
    "type_token_ratio_answer",
)
_STRING_COLUMNS = (
    "row_id",
    "item_id",
    "dataset",
    "concept",
    "prompt_text",
    "answer_text",
    "text",
    "source_file",
)
_PARTIAL_SUFFIX = ".partial"
_NONE = "(none)"


@dataclass(frozen=True)
class Row:
    """One manifest row before it becomes a Parquet column."""

    row_id: str
    item_id: str
    dataset: str
    concept: str
    label: int
    prompt_text: str
    answer_text: str
    source_file: str
    source_index: int


@dataclass(frozen=True)
class Drop:
    """One dropped row, with the reason that goes in `build.log`."""

    item_id: str
    source_file: str
    source_index: int
    label: int
    reason: str
    detail: str = ""


@dataclass
class BuildReport:
    """Everything `build.log` prints, in a form the tests can assert on."""

    dataset: str
    download_method: str
    revision: str
    items_read: int = 0
    items_dropped: int = 0
    rows_written: int = 0
    answer_token_cap: int = 0
    prompt_token_limit: int = 0
    prompts_over_limit: int = 0
    longest_prompt_tokens: int = 0
    texts_over_limit: int = 0
    longest_text_tokens: int = 0
    longest_answer_tokens: int = 0
    longest_answer_chars: int = 0
    longest_answer_row_id: str = ""
    identical_answer_items: int = 0
    manifest_xxhash: str = ""
    surface_columns_filled_by: str = ""
    drops: list[Drop] = field(default_factory=list)
    short_files: list[tuple[str, int]] = field(default_factory=list)
    files: list[tuple[str, str, str]] = field(default_factory=list)
    raw: list[RawFile] = field(default_factory=list)
    fallback_files: list[str] = field(default_factory=list)


def row_id_parts(cfg: DictConfig, dataset: str, concept: str, index: int) -> tuple[str, str, str]:
    """Return (item_id, positive row_id, negative row_id) for one item.

    Section 2.2: `<dataset>-<concept>-<item index, 5 digits>-<p or n>`. The item
    index is the record's `source_index`, so an ID stays tied to its raw record
    and is unaffected by any drop.
    """
    separator = str(cfg.data.row_id_field_separator)
    digits = int(cfg.data.row_id_index_digits)
    item_id = separator.join((dataset, concept, f"{index:0{digits}d}"))
    positive = item_id + separator + str(cfg.data.row_id_positive_suffix)
    negative = item_id + separator + str(cfg.data.row_id_negative_suffix)
    return item_id, positive, negative


def schema() -> pa.Schema:
    """The fixed column order and types of Section 2.4.1."""
    fields = []
    for name in COLUMNS:
        if name in _STRING_COLUMNS:
            fields.append(pa.field(name, pa.string(), nullable=False))
        elif name == "label":
            fields.append(pa.field(name, pa.int8(), nullable=False))
        elif name in ("source_index", "n_chars_prompt"):
            fields.append(pa.field(name, pa.int32(), nullable=False))
        else:
            fields.append(pa.field(name, pa.float32(), nullable=True))
    return pa.schema(fields)


def to_table(rows: list[Row]) -> pa.Table:
    """Build the Parquet table. Surface columns stay NaN until Task T10."""
    unfilled = np.full(len(rows), np.nan, dtype=np.float32)
    columns = {
        "row_id": [row.row_id for row in rows],
        "item_id": [row.item_id for row in rows],
        "dataset": [row.dataset for row in rows],
        "concept": [row.concept for row in rows],
        "label": np.array([row.label for row in rows], dtype=np.int8),
        "prompt_text": [row.prompt_text for row in rows],
        "answer_text": [row.answer_text for row in rows],
        "text": [row.prompt_text + row.answer_text for row in rows],
        "source_file": [row.source_file for row in rows],
        "source_index": np.array([row.source_index for row in rows], dtype=np.int32),
        "n_chars_prompt": np.array([len(row.prompt_text) for row in rows], dtype=np.int32),
    }
    for name in SURFACE_COLUMNS:
        columns[name] = unfilled
    ordered = {name: columns[name] for name in COLUMNS}
    return pa.table(ordered, schema=schema())


def write_rows(table: pa.Table, path: Path, cfg: DictConfig) -> str:
    """Write the manifest with fixed settings and return its xxhash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + _PARTIAL_SUFFIX)
    pq.write_table(
        table,
        partial,
        compression=str(cfg.data.parquet_compression),
        version=str(cfg.data.parquet_version),
        row_group_size=int(cfg.data.parquet_row_group_size),
        write_statistics=bool(cfg.data.parquet_write_statistics),
        store_schema=True,
    )
    partial.replace(path)
    return xxhash_file(path, int(cfg.hash_chunk_bytes))


def read_rows(path: Path) -> pa.Table:
    """Read a manifest back as an Arrow table, in stored row order."""
    return pq.read_table(path)


def take_rows(table: pa.Table, indices: list[int]) -> pa.Table:
    """The named row positions of a manifest, in the order given."""
    return table.take(indices)


def sample_indices(n_rows: int, count: int) -> list[int]:
    """Evenly spaced row positions; a pure function of the two counts.

    Rows come in positive/negative pairs, so an even spacing over an even row
    count would only ever land on positive rows. Every second pick is shifted
    by one row so a sample covers both labels.
    """
    if n_rows <= 0 or count <= 0:
        return []
    wanted = min(count, n_rows)
    picks = []
    for index in range(wanted):
        position = index * n_rows // wanted + index % 2
        picks.append(min(position, n_rows - 1))
    return picks


def manifest_dir(cfg: DictConfig, root: Path, dataset: str) -> Path:
    """`data/manifests/<dataset>/`, created if missing."""
    path = root / str(cfg.data.manifest_dirname) / dataset
    path.mkdir(parents=True, exist_ok=True)
    return path


def rows_path(cfg: DictConfig, root: Path, dataset: str) -> Path:
    """`data/manifests/<dataset>/rows.parquet`."""
    return manifest_dir(cfg, root, dataset) / str(cfg.data.rows_filename)


def build_log_path(cfg: DictConfig, root: Path, dataset: str) -> Path:
    """`data/manifests/<dataset>/build.log`."""
    return manifest_dir(cfg, root, dataset) / str(cfg.data.build_log_filename)


def raw_files_section(files: list[RawFile]) -> list[tuple[str, str, str]]:
    """(name, sha256, via) for each raw file, in download order."""
    return [(item.name, item.sha256, item.via) for item in files]


def render_build_log(report: BuildReport) -> str:
    """Render `build.log`. No timestamp, so the file is diffable across builds."""
    lines = [
        f"dataset {report.dataset}",
        f"download_method {report.download_method}",
        f"revision {report.revision}",
        "",
        "counts",
        f"  items_read {report.items_read}",
        f"  items_dropped {report.items_dropped}",
        f"  rows_written {report.rows_written}",
        "",
        "answers",
        f"  longest_answer_chars {report.longest_answer_chars}",
        f"  longest_answer_row_id {report.longest_answer_row_id}",
        f"  longest_answer_tokens {report.longest_answer_tokens}",
        f"  answer_token_cap {report.answer_token_cap}",
        "",
        "prompts",
        f"  prompt_token_limit {report.prompt_token_limit}",
        f"  prompts_over_limit {report.prompts_over_limit}",
        f"  longest_prompt_tokens {report.longest_prompt_tokens}",
        f"  texts_over_limit {report.texts_over_limit}",
        f"  longest_text_tokens {report.longest_text_tokens}",
        "",
        "manifest",
        f"  rows_parquet_xxhash {report.manifest_xxhash}",
        f"  column_order {','.join(COLUMNS)}",
        f"  surface_columns_filled_by {report.surface_columns_filled_by}",
        "",
    ]
    lines.extend(_block("dropped_rows", _drop_lines(report.drops)))
    lines.extend(_block("short_files", [f"{name} {count}" for name, count in report.short_files]))
    lines.extend(_block("fallback_files", report.fallback_files))
    lines.extend(
        _block("anomalies", [f"items_with_identical_answers {report.identical_answer_items}"])
    )
    raw_lines = [f"{name} {digest} {via}" for name, digest, via in report.files]
    lines.extend(_block("raw_files", raw_lines))
    return "\n".join(lines) + "\n"


def write_build_log(report: BuildReport, path: Path) -> None:
    """Write `data/manifests/<dataset>/build.log`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_build_log(report), encoding="utf-8")


def _block(title: str, entries: list[str]) -> list[str]:
    body = entries if entries else [_NONE]
    return [title] + [f"  {entry}" for entry in body] + [""]


def _drop_lines(drops: list[Drop]) -> list[str]:
    return [
        f"{drop.item_id} label={drop.label} {drop.source_file}:{drop.source_index} "
        f"{drop.reason}{'' if not drop.detail else ' ' + drop.detail}"
        for drop in drops
    ]
