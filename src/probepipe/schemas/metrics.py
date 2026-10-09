"""Validator for the metrics file, Section 2.4.5."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError

_COLUMNS = (
    "experiment",
    "task_id",
    "run_id",
    "git_commit",
    "model",
    "dataset",
    "concept",
    "layer",
    "layer_rule",
    "estimator",
    "lambda",
    "n_train",
    "threshold_rule",
    "threshold_split",
    "objective",
    "label_mode",
    "fit_dataset",
    "seed",
    "eval_split",
    "metric",
    "value",
    "n_pos_eval",
    "n_neg_eval",
)
_ENUM_COLUMNS = (
    "experiment",
    "layer_rule",
    "estimator",
    "threshold_rule",
    "threshold_split",
    "objective",
    "label_mode",
    "eval_split",
    "metric",
)


def validate_metrics(path: Path | str) -> None:
    """Raise SchemaError when the metrics file violates Section 2.4.5."""
    frame = pd.read_parquet(path)
    if list(frame.columns) != list(_COLUMNS):
        raise SchemaError(["metrics columns do not match the schema"])
    problems: list[str] = []
    if str(frame["layer"].dtype) != "int16":
        problems.append("layer must be int16")
    if str(frame["n_train"].dtype) != "int32":
        problems.append("n_train must be int32")
    if str(frame["seed"].dtype) != "int32":
        problems.append("seed must be int32")
    if str(frame["n_pos_eval"].dtype) != "int32" or str(frame["n_neg_eval"].dtype) != "int32":
        problems.append("evaluation counts must be int32")
    if str(frame["lambda"].dtype) != "float64" or str(frame["value"].dtype) != "float64":
        problems.append("lambda and value must be float64")
    cfg = load_config()
    enums = cfg.enums
    for column in _ENUM_COLUMNS:
        allowed = {str(item) for item in enums[column]}
        observed = {str(item) for item in frame[column].tolist()}
        if not observed.issubset(allowed):
            problems.append(f"{column} contains a value outside the allowed set")
    identity = [column for column in _COLUMNS if column != "value"]
    if frame.duplicated(identity).any():
        problems.append("metrics has more than one row for a setting and metric")
    if problems:
        raise SchemaError(problems)
