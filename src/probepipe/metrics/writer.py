"""Long-format writer for results/runs/<run_id>/metrics.parquet (Section 2.4.5)."""

from __future__ import annotations

import numbers
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError
from probepipe.schemas.metrics import COLUMNS as _COLUMNS, validate_metrics

_METRIC_COLUMN = "metric"
_VALUE_COLUMN = "value"
SETTING_COLUMNS = tuple(c for c in _COLUMNS if c not in (_METRIC_COLUMN, _VALUE_COLUMN))
_DTYPES = {
    "layer": "int16",
    "n_train": "int32",
    "n_target": "int32",
    "repetition": "int8",
    "seed": "int32",
    "n_pos_eval": "int32",
    "n_neg_eval": "int32",
    "lambda": "float64",
    "value": "float64",
}
_INT_COLUMNS = {c: d for c, d in _DTYPES.items() if d.startswith("int")}
_FLOAT_COLUMNS = tuple(c for c, d in _DTYPES.items() if d == "float64" and c != _VALUE_COLUMN)
_PARTIAL_SUFFIX = ".partial.parquet"


class MetricsWriter:
    """Collect (setting, metric) rows and append them to a run's metrics file.

    Rows are buffered by `add` and written by `close`. On close the existing
    file (if any) and the new rows are combined, written to a partial file,
    checked with `validate_metrics`, and only then moved into place, so a
    file that fails the schema never replaces a good one.

    Use as a context manager; if the block raises, nothing is written.
    """

    def __init__(self, path: Path | str, cfg: DictConfig | None = None) -> None:
        self.path = Path(path)
        cfg = load_config() if cfg is None else cfg
        self._metric_names = {str(name) for name in cfg.metrics.names}
        self._rows: list[dict] = []
        self._closed = False
        self._aborted = False

    def add(self, setting: Mapping, metrics: Mapping[str, float]) -> None:
        """Add one row per metric, all sharing the setting columns."""
        if self._closed:
            raise RuntimeError("writer is closed")
        missing = [c for c in SETTING_COLUMNS if c not in setting]
        extra = [c for c in setting if c not in SETTING_COLUMNS]
        problems: list[str] = []
        if missing:
            problems.append(f"setting is missing columns: {', '.join(missing)}")
        if extra:
            problems.append(f"setting has unknown columns: {', '.join(map(str, extra))}")
        unknown = [str(name) for name in metrics if str(name) not in self._metric_names]
        if unknown:
            problems.append(f"unknown metric names: {', '.join(unknown)}")
        if not missing:
            problems.extend(_value_problems(setting, metrics))
        if problems:
            raise SchemaError(problems)
        for name, value in metrics.items():
            row = {c: setting[c] for c in SETTING_COLUMNS}
            row[_METRIC_COLUMN] = str(name)
            row[_VALUE_COLUMN] = float(value)
            self._rows.append(row)

    def close(self) -> Path:
        """Append the buffered rows, validate the result, and return the path."""
        if self._aborted:
            raise RuntimeError("writer was aborted by an exception; nothing was written")
        if self._closed:
            return self.path
        self._closed = True
        frame = _typed_frame(self._rows)
        if self.path.is_file():
            existing = pd.read_parquet(self.path)
            frame = pd.concat([existing, frame], ignore_index=True).astype(_DTYPES)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(self.path.stem + _PARTIAL_SUFFIX)
        frame.to_parquet(partial, index=False)
        try:
            validate_metrics(partial)
        except SchemaError:
            partial.unlink()
            raise
        os.replace(partial, self.path)
        return self.path

    def __enter__(self) -> MetricsWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self._closed = True
            self._aborted = True


def _is_integer(value) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _value_problems(setting: Mapping, metrics: Mapping[str, float]) -> list[str]:
    """Reject values that a dtype cast would silently change (truncate, wrap, parse)."""
    problems: list[str] = []
    for column in SETTING_COLUMNS:
        value = setting[column]
        if column in _INT_COLUMNS:
            info = np.iinfo(_INT_COLUMNS[column])
            if not _is_integer(value) or not info.min <= value <= info.max:
                problems.append(f"{column} must be an integer that fits {info.dtype}: {value!r}")
        elif column in _FLOAT_COLUMNS:
            if not _is_real(value):
                problems.append(f"{column} must be a real number: {value!r}")
        elif not isinstance(value, str):
            problems.append(f"{column} must be a string: {value!r}")
    for name, value in metrics.items():
        if not _is_real(value):
            problems.append(f"value of {name} must be a real number: {value!r}")
    return problems


def _typed_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(_COLUMNS))
    return frame.astype(_DTYPES)


def export_csv(frame: pd.DataFrame, path: Path | str, cfg: DictConfig | None = None) -> None:
    """Write metrics rows as CSV: UTF-8, LF, floats to the configured significant digits."""
    cfg = load_config() if cfg is None else cfg
    digits = int(cfg.metrics.export_significant_digits)
    frame[list(_COLUMNS)].to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format=f"%.{digits}g",
    )
