"""The nine surface features of `answer_text` (Section 5.2, Task T10).

Every feature is computed on the answer exactly as stored: no strip and no
Unicode normalisation, so MWE's leading space counts. Definitions (also in
`docs/DECISIONS.md`, 2026-10-28):

- `n_chars_answer`: `len(text)`, in code points.
- `n_words_answer`: `len(text.split())`.
- `n_punct_answer`: characters whose Unicode category starts with `P`.
- `n_digits_answer`: characters of category `Nd`.
- `n_upper_answer`: characters with `str.isupper()`.
- `n_sentences_answer`: matches of `[.!?](?=\\s|$)`.
- `mean_word_len_answer`: mean `len(w)` over the words; 0 with no words.
- `ends_with_period`: 1 if `text.rstrip()` ends with `.`, else 0.
- `type_token_ratio_answer`: distinct words / words, case-sensitive; 0 with no words.

All nine are float32 in the manifest (Section 2.4.1).
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig

from probepipe.data.hashes import xxhash_file
from probepipe.data.manifest import SURFACE_COLUMNS, schema, write_rows
from probepipe.schemas.rows import validate_rows

_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_PUNCTUATION = "P"
_DECIMAL_DIGIT = "Nd"
_PERIOD = "."
_PROMPT_LENGTH = "n_chars_prompt"
_STAGED_SUFFIX = ".surface"


def answer_features(text: str) -> tuple[float, ...]:
    """The nine features of one answer, in the order of `SURFACE_COLUMNS`."""
    words = text.split()
    n_words = len(words)
    categories = [unicodedata.category(ch) for ch in text]
    return (
        float(len(text)),
        float(n_words),
        float(sum(cat.startswith(_PUNCTUATION) for cat in categories)),
        float(sum(cat == _DECIMAL_DIGIT for cat in categories)),
        float(sum(ch.isupper() for ch in text)),
        float(len(_SENTENCE_END.findall(text))),
        float(sum(len(word) for word in words) / n_words) if n_words else float(0),
        float(text.rstrip().endswith(_PERIOD)),
        float(len(set(words)) / n_words) if n_words else float(0),
    )


def feature_columns(answers) -> dict[str, np.ndarray]:
    """`SURFACE_COLUMNS` -> float32 arrays for a sequence of answers."""
    values = np.array([answer_features(str(text)) for text in answers], dtype=np.float64)
    values = values.reshape(len(answers), len(SURFACE_COLUMNS))
    return {name: values[:, index].astype(np.float32) for index, name in enumerate(SURFACE_COLUMNS)}


def with_surface_features(table: pa.Table) -> pa.Table:
    """The manifest with its nine surface columns computed and `n_chars_prompt` filled.

    `n_chars_prompt` is filled from `prompt_text` where it is null; a stored
    value that disagrees raises, since it would mean the manifest changed.
    Column order and types are those of Section 2.4.1.
    """
    columns = {name: table.column(name) for name in table.column_names}
    for name, values in feature_columns(table.column("answer_text").to_pylist()).items():
        columns[name] = pa.array(values, type=pa.float32())
    lengths = np.array([len(text) for text in table.column("prompt_text").to_pylist()], dtype=np.int32)
    stored = table.column(_PROMPT_LENGTH).to_numpy(zero_copy_only=False)
    present = ~table.column(_PROMPT_LENGTH).is_null().to_numpy(zero_copy_only=False)
    if np.any(stored[present] != lengths[present]):
        raise ValueError("n_chars_prompt disagrees with prompt_text; rebuild the manifest")
    columns[_PROMPT_LENGTH] = pa.array(lengths, type=pa.int32())
    target = schema()
    return pa.table({name: columns[name] for name in target.names}, schema=target)


def changed_columns(old: pa.Table, new: pa.Table) -> list[str]:
    """Columns other than the nine surface features whose values differ.

    `n_chars_prompt` counts as unchanged when it was null before, since filling
    it is part of the update. An empty list means everything a cache depends on
    (`row_id` order, `text`) is exactly as before.
    """
    changed = []
    for name in old.column_names:
        if name in SURFACE_COLUMNS:
            continue
        before, after = old.column(name), new.column(name)
        if name == _PROMPT_LENGTH:
            present = ~before.is_null().to_numpy(zero_copy_only=False)
            same = np.array_equal(
                before.to_numpy(zero_copy_only=False)[present], after.to_numpy(zero_copy_only=False)[present]
            )
        else:
            same = before.equals(after)
        if not same:
            changed.append(name)
    return changed


def update_manifest(path: Path, cfg: DictConfig) -> tuple[str, str]:
    """Fill the surface columns of one `rows.parquet` in place; return (old, new) xxhash.

    The new file is written next to the old one, validated against Section
    2.4.1, checked to differ from the old one only in the surface columns, and
    only then moved over it, so a failed run leaves the manifest as it was.
    """
    path = Path(path)
    chunk = int(cfg.hash_chunk_bytes)
    old_hash = xxhash_file(path, chunk)
    staged = path.with_name(path.name + _STAGED_SUFFIX)
    try:
        old = pq.read_table(path)
        write_rows(with_surface_features(old), staged, cfg)
        validate_rows(staged)
        changed = changed_columns(old, pq.read_table(staged))
        if changed:
            raise ValueError(f"{path}: the update would change {', '.join(changed)}")
        os.replace(staged, path)
    finally:
        if staged.exists():
            staged.unlink()
    return old_hash, xxhash_file(path, chunk)
