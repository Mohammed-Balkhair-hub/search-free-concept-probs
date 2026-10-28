"""Task T10 surface-feature tests (CPU, CI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from probepipe.config.loader import load_config, repo_root
from probepipe.data.hashes import xxhash_file
from probepipe.data.manifest import SURFACE_COLUMNS, Row, row_id_parts, to_table, write_rows
from probepipe.data.surface_features import (
    answer_features,
    changed_columns,
    update_manifest,
    with_surface_features,
)
from probepipe.schemas.rows import validate_rows

CFG = load_config()
HAND = OmegaConf.to_container(
    OmegaConf.load(repo_root() / "tests" / "fixtures" / "surface_features_hand.yaml")
)["answers"]


@pytest.mark.parametrize("case", HAND, ids=[repr(case["text"]) for case in HAND])
def test_e_hand_checked_answers(case: dict) -> None:
    got = dict(zip(SURFACE_COLUMNS, answer_features(case["text"])))
    for name in SURFACE_COLUMNS:
        assert np.float32(got[name]) == pytest.approx(np.float32(case[name]), abs=1e-6), name


def test_no_words_gives_zero_ratios() -> None:
    features = dict(zip(SURFACE_COLUMNS, answer_features("   ")))
    assert features["n_chars_answer"] == 3
    assert features["n_words_answer"] == 0
    assert features["mean_word_len_answer"] == 0
    assert features["type_token_ratio_answer"] == 0


def tiny_manifest(path: Path) -> Path:
    answers = [(" (A)", " (B)"), (" Yes, it is.", " No"), (" 42", " forty-two!"), (" «oui»", " non…")]
    rows = []
    for index, (positive, negative) in enumerate(answers):
        item_id, pos_id, neg_id = row_id_parts(CFG, "mwe", "toy", index)
        prompt = f"Question {index}?\n\nAnswer:"
        for row_id, label, answer in ((pos_id, 1, positive), (neg_id, 0, negative)):
            rows.append(Row(row_id, item_id, "mwe", "toy", label, prompt, answer, "toy.jsonl", index))
    write_rows(to_table(rows), path, CFG)
    return path


def test_manifest_update_validates_and_is_idempotent(tmp_path: Path) -> None:
    path = tiny_manifest(tmp_path / "rows.parquet")
    before = pd.read_parquet(path)
    assert before["n_chars_answer"].isna().all()
    old, first = update_manifest(path, CFG)
    assert old != first
    validate_rows(path)
    after = pd.read_parquet(path)
    assert list(after.columns) == list(before.columns)
    for name in SURFACE_COLUMNS:
        assert str(after[name].dtype) == "float32"
        assert not after[name].isna().any()
    assert (after["n_chars_prompt"] == before["n_chars_prompt"]).all()
    assert after.drop(columns=list(SURFACE_COLUMNS)).equals(before.drop(columns=list(SURFACE_COLUMNS)))
    again_old, second = update_manifest(path, CFG)
    assert again_old == first == second
    assert xxhash_file(path, int(CFG.hash_chunk_bytes)) == first
    assert not list(tmp_path.glob("*.surface*"))


def test_manifest_update_fills_missing_prompt_lengths(tmp_path: Path) -> None:
    path = tiny_manifest(tmp_path / "rows.parquet")
    table = pq.read_table(path)
    index = table.column_names.index("n_chars_prompt")
    nulls = table.column("n_chars_prompt").to_pylist()
    nulls[0] = None
    table = table.set_column(index, table.schema.field(index).with_nullable(True), pa.array(nulls, pa.int32()))
    filled = with_surface_features(table)
    expected = len(table.column("prompt_text")[0].as_py())
    assert filled.column("n_chars_prompt")[0].as_py() == expected


def test_manifest_update_rejects_a_changed_prompt_length(tmp_path: Path) -> None:
    path = tiny_manifest(tmp_path / "rows.parquet")
    frame = pd.read_parquet(path)
    frame.loc[0, "n_chars_prompt"] = frame.loc[0, "n_chars_prompt"] + 1
    with pytest.raises(ValueError, match="n_chars_prompt"):
        with_surface_features(pa.Table.from_pandas(frame, preserve_index=False))


def test_only_surface_columns_may_change(tmp_path: Path) -> None:
    path = tiny_manifest(tmp_path / "rows.parquet")
    old = pq.read_table(path)
    filled = with_surface_features(old)
    assert changed_columns(old, filled) == []
    index = filled.column_names.index("text")
    edited = filled.set_column(index, "text", pa.array(["x"] * filled.num_rows))
    assert changed_columns(old, edited) == ["text"]
