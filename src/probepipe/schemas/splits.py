"""Validator for the split manifest, Section 2.4.2."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError

_COLUMNS = (
    "row_id",
    "item_id",
    "concept",
    "seed",
    "split",
    "cv_fold",
    "fit_rank",
)


def validate_splits(path: Path | str) -> None:
    """Raise SchemaError when the split manifest violates Section 2.4.2."""
    frame = pd.read_parquet(path)
    problems: list[str] = []
    if list(frame.columns) != list(_COLUMNS):
        problems.append("split manifest columns do not match the schema")
        raise SchemaError(problems)
    if str(frame["seed"].dtype) != "int32":
        problems.append("seed must be int32")
    if str(frame["cv_fold"].dtype) != "int8":
        problems.append("cv_fold must be int8")
    if str(frame["fit_rank"].dtype) != "int32":
        problems.append("fit_rank must be int32")
    if frame["row_id"].duplicated().any():
        problems.append("row_id values are not unique")
    cfg = load_config()
    fit_name = str(cfg.splits.names.fit)
    outside_fold = int(cfg.splits.cv_fold_outside_fit)
    outside_rank = int(cfg.splits.fit_rank_outside_fit)
    n_folds = int(cfg.splits.n_cv_folds)
    allowed_splits = {str(cfg.splits.names.fit), str(cfg.splits.names.thr), str(cfg.splits.names.test)}
    if not set(frame["split"].astype(str)).issubset(allowed_splits):
        problems.append("split contains a name outside fit, thr, test")
    for item_id, group in frame.groupby("item_id", sort=False):
        if len(group) != 2:
            problems.append(f"item {item_id} does not have two rows")
            continue
        if group["split"].nunique() != 1 or group["cv_fold"].nunique() != 1:
            problems.append(f"item {item_id} rows do not share split and cv_fold")
    fit_rows = frame[frame["split"] == fit_name]
    other_rows = frame[frame["split"] != fit_name]
    if not fit_rows.empty and (
        (fit_rows["cv_fold"] < 0).any() or (fit_rows["cv_fold"] >= n_folds).any()
    ):
        problems.append("fit rows must have cv_fold inside the fold range")
    if not other_rows.empty and (other_rows["cv_fold"] != outside_fold).any():
        problems.append("non-fit rows must use the outside cv_fold value")
    if not fit_rows.empty and (fit_rows["fit_rank"] < 0).any():
        problems.append("fit rows must have a non-negative fit_rank")
    if not other_rows.empty and (other_rows["fit_rank"] != outside_rank).any():
        problems.append("non-fit rows must use the outside fit_rank value")
    problems.extend(_proportions(frame, cfg, fit_name))
    if problems:
        raise SchemaError(problems)


def _proportions(frame: pd.DataFrame, cfg, fit_name: str) -> list[str]:
    problems: list[str] = []
    tolerance = float(cfg.splits.proportion_tolerance_items)
    fractions = {
        fit_name: float(cfg.splits.fit_fraction),
        str(cfg.splits.names.thr): float(cfg.splits.thr_fraction),
        str(cfg.splits.names.test): float(cfg.splits.test_fraction),
    }
    items = frame.drop_duplicates("item_id")
    for concept, group in items.groupby("concept", sort=False):
        n_items = len(group)
        for split_name, fraction in fractions.items():
            count = int((group["split"] == split_name).sum())
            if abs(count - (n_items * fraction)) > tolerance:
                problems.append(f"concept {concept} split {split_name} is outside the proportion tolerance")
    return problems
