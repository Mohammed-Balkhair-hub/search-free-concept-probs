"""Validator for the metrics file, Section 2.4.5."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError

COLUMNS = (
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
    "n_target",
    "threshold_rule",
    "threshold_split",
    "objective",
    "label_mode",
    "repetition",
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
    validate_metrics_frame(pd.read_parquet(path))


def validate_metrics_frame(frame: pd.DataFrame, cfg=None) -> None:
    """Raise SchemaError when a metrics frame (a run's file or the canonical CSV read back) violates 2.4.5."""
    if list(frame.columns) != list(COLUMNS):
        raise SchemaError(["metrics columns do not match the schema"])
    problems: list[str] = []
    if str(frame["layer"].dtype) != "int16":
        problems.append("layer must be int16")
    if str(frame["n_train"].dtype) != "int32":
        problems.append("n_train must be int32")
    if str(frame["n_target"].dtype) != "int32":
        problems.append("n_target must be int32")
    if str(frame["repetition"].dtype) != "int8":
        problems.append("repetition must be int8")
    if str(frame["seed"].dtype) != "int32":
        problems.append("seed must be int32")
    if str(frame["n_pos_eval"].dtype) != "int32" or str(frame["n_neg_eval"].dtype) != "int32":
        problems.append("evaluation counts must be int32")
    if str(frame["lambda"].dtype) != "float64" or str(frame["value"].dtype) != "float64":
        problems.append("lambda and value must be float64")
    cfg = load_config() if cfg is None else cfg
    enums = cfg.enums
    for column in _ENUM_COLUMNS:
        allowed = {str(item) for item in enums[column]}
        observed = {str(item) for item in frame[column].tolist()}
        if not observed.issubset(allowed):
            problems.append(f"{column} contains a value outside the allowed set")
    problems.extend(_count_problems(frame, cfg))
    identity = [column for column in COLUMNS if column != "value"]
    if frame.duplicated(identity).any():
        problems.append("metrics has more than one row for a setting and metric")
    if problems:
        raise SchemaError(problems)


def _count_problems(frame: pd.DataFrame, cfg) -> list[str]:
    """`n_target` and `repetition` agree with `n_train` and `label_mode`.

    `n_target` is the n a setting asked for and `n_train` the rows it really
    used: a concept with fewer fit rows uses all of them (Section 9, issue
    9.1.13), so `n_train` never exceeds `n_target`. `n_target` = -1 means "all
    fit rows" (no n-sweep). `repetition` numbers the shuffled-label refits and
    is -1 for real labels.
    """
    problems = []
    unset = int(cfg.pipeline.unset_index)
    all_rows = frame["n_target"] == unset
    if ((frame["n_target"] <= 0) & ~all_rows).any():
        problems.append("n_target must be positive, or -1 for all fit rows")
    if ((frame["n_train"] > frame["n_target"]) & ~all_rows).any():
        problems.append("n_train exceeds n_target")
    real = frame["label_mode"] == str(cfg.pipeline.real_labels)
    if (real & (frame["repetition"] != unset)).any():
        problems.append("real-label rows must have repetition -1")
    if (~real & (frame["repetition"] < 0)).any():
        problems.append("shuffled-label rows need a repetition >= 0")
    return problems
