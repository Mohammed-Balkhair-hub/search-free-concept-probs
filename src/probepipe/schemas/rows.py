"""Validator for the row manifest, Section 2.4.1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError

_COLUMNS = (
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
_FLOAT_COLUMNS = (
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


def validate_rows(path: Path | str) -> None:
    """Raise SchemaError when the row manifest violates Section 2.4.1."""
    frame = pd.read_parquet(path)
    problems: list[str] = []
    problems.extend(_columns(frame))
    if problems:
        raise SchemaError(problems)
    problems.extend(_dtypes(frame))
    if frame["row_id"].duplicated().any():
        problems.append("row_id values are not unique")
    if frame["row_id"].eq("").any() or frame["answer_text"].eq("").any():
        problems.append("row_id and answer_text must be non-empty")
    if frame["prompt_text"].eq("").any():
        problems.append("prompt_text must be non-empty")
    problems.extend(_items(frame))
    if problems:
        raise SchemaError(problems)


def _columns(frame: pd.DataFrame) -> list[str]:
    if list(frame.columns) != list(_COLUMNS):
        return ["row manifest columns do not match the schema"]
    return []


def _dtypes(frame: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    if str(frame["label"].dtype) != "int8":
        problems.append("label must be int8")
    if str(frame["source_index"].dtype) != "int32":
        problems.append("source_index must be int32")
    if str(frame["n_chars_prompt"].dtype) != "int32":
        problems.append("n_chars_prompt must be int32")
    for name in _STRING_COLUMNS:
        if not _is_string(frame[name]):
            problems.append(f"{name} must be a string column")
    for name in _FLOAT_COLUMNS:
        if str(frame[name].dtype) != "float32":
            problems.append(f"{name} must be float32")
    return problems


def _items(frame: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    cfg = load_config()
    positive = int(cfg.labels.positive)
    negative = int(cfg.labels.negative)
    expected = {positive, negative}
    for item_id, group in frame.groupby("item_id", sort=False):
        if len(group) != 2:
            problems.append(f"item {item_id} does not have two rows")
            continue
        if set(group["label"].tolist()) != expected:
            problems.append(f"item {item_id} labels are not the positive and negative pair")
        if group["prompt_text"].nunique() != 1:
            problems.append(f"item {item_id} rows do not share prompt_text")
    return problems


def _is_string(series: pd.Series) -> bool:
    kind = str(series.dtype)
    return kind == "object" or kind.startswith("str") or kind.startswith("string")
