"""Validator for the gate file, Section 2.4.6."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError

_COLUMNS = (
    "run_id",
    "model",
    "dataset",
    "concept",
    "layer",
    "estimator",
    "n_train",
    "n_target",
    "seed",
    "gate",
    "statistic",
    "cutoff",
    "decision",
    "sweep_point",
)


def validate_gate(path: Path | str) -> None:
    """Raise SchemaError when the gate file violates Section 2.4.6."""
    frame = pd.read_parquet(path)
    if list(frame.columns) != list(_COLUMNS):
        raise SchemaError(["gate columns do not match the schema"])
    problems: list[str] = []
    if str(frame["layer"].dtype) != "int16":
        problems.append("layer must be int16")
    if any(str(frame[column].dtype) != "int32" for column in ("n_train", "n_target", "seed")):
        problems.append("n_train, n_target and seed must be int32")
    if str(frame["statistic"].dtype) != "float64" or str(frame["cutoff"].dtype) != "float64":
        problems.append("statistic and cutoff must be float64")
    if str(frame["sweep_point"].dtype) != "int8":
        problems.append("sweep_point must be int8")
    if frame["statistic"].isna().any() or frame["cutoff"].isna().any():
        problems.append("statistic and cutoff must be present")
    if (frame["sweep_point"] < 0).any():
        problems.append("sweep_point must be non-negative")
    cfg = load_config()
    gates = {str(item) for item in cfg.enums.gate}
    decisions = {str(item) for item in cfg.enums.decision}
    estimators = {str(item) for item in cfg.enums.estimator}
    if not {str(item) for item in frame["gate"].tolist()}.issubset(gates):
        problems.append("gate contains a value outside the allowed set")
    if not {str(item) for item in frame["decision"].tolist()}.issubset(decisions):
        problems.append("decision contains a value outside the allowed set")
    if not {str(item) for item in frame["estimator"].tolist()}.issubset(estimators):
        problems.append("estimator contains a value outside the allowed set")
    if problems:
        raise SchemaError(problems)
