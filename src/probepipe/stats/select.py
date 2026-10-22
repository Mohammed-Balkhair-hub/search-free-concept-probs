"""Pick per-concept values out of a long-format metrics table (Section 2.4.5)."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

CONCEPT = "concept"
SEED = "seed"
METRIC = "metric"
VALUE = "value"


def filter_rows(frame: pd.DataFrame, metric: str, where: Mapping | None = None) -> pd.DataFrame:
    """Rows of one metric whose columns equal every value in `where`."""
    rows = frame[frame[METRIC] == metric]
    for column, value in (where or {}).items():
        if column not in frame.columns:
            raise ValueError(f"unknown column in filter: {column}")
        rows = rows[rows[column] == value]
    if rows.empty:
        raise ValueError(f"no rows for metric {metric!r} with filter {dict(where or {})}")
    if rows[VALUE].isna().any():
        raise ValueError(f"metric {metric!r} has NaN values under filter {dict(where or {})}")
    return rows


def require_unique(rows: pd.DataFrame, keys: list[str]) -> None:
    """Raise when the filter leaves more than one row per key, so values are never mixed."""
    if rows.duplicated(keys).any():
        raise ValueError(
            f"filter leaves more than one row per {keys}; add the differing columns to the filter"
        )


def require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    """Raise when the table lacks a column the analysis groups by."""
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"table is missing columns: {', '.join(missing)}")


def require_same_seeds(rows: pd.DataFrame, keys: list[str]) -> None:
    """Raise unless every group has the same set of seeds, so no average uses fewer seeds."""
    seed_sets = rows.groupby(keys)[SEED].agg(lambda s: tuple(sorted(s)))
    if seed_sets.nunique() != 1:
        raise ValueError(f"groups of {keys} do not all have the same seeds; a run is missing")


def checked_rows(frame: pd.DataFrame, metric: str, where: Mapping | None = None) -> pd.DataFrame:
    """Rows of one setting with exactly one value per (concept, seed) and the same seeds per concept."""
    require_columns(frame, [METRIC, VALUE, CONCEPT, SEED])
    rows = filter_rows(frame, metric, where)
    require_unique(rows, [CONCEPT, SEED])
    require_same_seeds(rows, [CONCEPT])
    return rows


def concept_values(frame: pd.DataFrame, metric: str, where: Mapping | None = None) -> pd.Series:
    """Per-concept value averaged over seeds, indexed by concept in sorted order."""
    return checked_rows(frame, metric, where).groupby(CONCEPT)[VALUE].mean().sort_index()


def seed_values(frame: pd.DataFrame, metric: str, where: Mapping | None = None) -> pd.Series:
    """Per-seed value averaged over concepts, indexed by seed in sorted order.

    Every concept has the same seeds (checked), so each seed's mean covers
    every concept.
    """
    return checked_rows(frame, metric, where).groupby(SEED)[VALUE].mean().sort_index()
