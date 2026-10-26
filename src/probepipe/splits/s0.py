"""The S0 position check (Task T04, steps 3 and 4).

Structural half: both rows of every item share `prompt_text`, so the prompt
alone cannot carry the label. Numeric half: on a prompt-only cache, a probe fitted
on the fit rows must score the threshold rows at AUROC 0.5 within the tolerance;
anything else means a row-order or label bug. `s0_numeric` takes the cache,
manifest rows, split rows and layer, so later caches (T12, T18) can reuse it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from probepipe.extract.cache import read_layer, read_row_ids
from probepipe.metrics import auroc


class S0Error(Exception):
    """Raised when an S0 input is inconsistent or the structural check fails."""


@dataclass(frozen=True)
class S0Result:
    """One concept's numeric S0 check."""

    concept: str
    layer: int
    n_fit_rows: int
    n_thr_rows: int
    n_pos_eval: int
    n_neg_eval: int
    beta_norm: float
    max_pair_abs_diff: float
    auroc: float
    passed: bool


def check_prompts(rows: pd.DataFrame) -> int:
    """Assert identical `prompt_text` within every item; return items checked."""
    per_item = rows.groupby("item_id", sort=False)["prompt_text"].nunique()
    bad = per_item[per_item != 1]
    if not bad.empty:
        shown = ", ".join(map(str, bad.index.tolist()))
        raise S0Error(f"{len(bad)} items have rows with different prompt_text: {shown}")
    return int(len(per_item))


def copied_layer(cfg: DictConfig, n_blocks: int) -> int:
    """`copied_layer_fraction` × L rounded half up (Section 3.9)."""
    return int(math.floor(float(cfg.layers.copied_layer_fraction) * n_blocks + 0.5))


def mm_direction(acts: np.ndarray, labels: np.ndarray, cfg: DictConfig) -> np.ndarray:
    """Difference of class means, in float64 (Section 3.5, `mm`)."""
    # TEMPORARY until T05 merged: replace with probepipe.directions' mm estimator.
    x = acts.astype(np.float64)
    positive = labels == int(cfg.labels.positive)
    negative = labels == int(cfg.labels.negative)
    return x[positive].mean(axis=0) - x[negative].mean(axis=0)


def s0_numeric(
    cache_path: Path,
    rows: pd.DataFrame,
    splits: pd.DataFrame,
    layer: int,
    cfg: DictConfig,
) -> list[S0Result]:
    """Fit `mm` on the prompt-only fit rows, score the thr rows, one result per concept.

    `rows` is the dataset's manifest and `splits` one of its split files. The
    cache's `row_id`s must all be manifest rows, in manifest order, with both
    rows of each cached item present.
    """
    cache_ids = read_row_ids(Path(cache_path))
    manifest = rows[["row_id", "item_id", "concept", "label"]]
    cached = manifest[manifest["row_id"].isin(set(cache_ids))]
    if len(cached) != len(cache_ids):
        raise S0Error("the cache holds row_ids that are not in the manifest")
    if cached["row_id"].tolist() != list(cache_ids):
        raise S0Error("the cache's row order differs from the manifest's")
    if cached.groupby("item_id").size().ne(2).any():
        raise S0Error("the cache does not hold both rows of every item")
    table = cached.merge(splits[["row_id", "split"]], on="row_id", how="left", validate="one_to_one")
    if table["split"].isna().any():
        raise S0Error("some cached rows are missing from the split file")
    acts = read_layer(Path(cache_path), layer, row_ids=list(cache_ids))
    names = cfg.splits.names
    expected = float(cfg.s0.auroc_expected)
    tolerance = float(cfg.s0.auroc_tolerance)
    results: list[S0Result] = []
    for concept in sorted(table["concept"].unique()):
        mask = (table["concept"] == concept).to_numpy()
        part = table[mask]
        x = acts[mask]
        labels = part["label"].to_numpy()
        fit = (part["split"] == str(names.fit)).to_numpy()
        thr = (part["split"] == str(names.thr)).to_numpy()
        beta = mm_direction(x[fit], labels[fit], cfg)
        scores = x[thr].astype(np.float64) @ beta
        value = float(auroc(labels[thr], scores))
        results.append(
            S0Result(
                concept=str(concept),
                layer=int(layer),
                n_fit_rows=int(fit.sum()),
                n_thr_rows=int(thr.sum()),
                n_pos_eval=int((labels[thr] == int(cfg.labels.positive)).sum()),
                n_neg_eval=int((labels[thr] == int(cfg.labels.negative)).sum()),
                beta_norm=float(np.linalg.norm(beta)),
                max_pair_abs_diff=_max_pair_diff(part["item_id"].to_numpy(), x),
                auroc=value,
                passed=abs(value - expected) <= tolerance,
            )
        )
    return results


def _max_pair_diff(item_ids: np.ndarray, x: np.ndarray) -> float:
    """Largest absolute difference between the two rows of any item."""
    order = np.argsort(item_ids, kind="mergesort")
    paired = x[order]
    return float(np.abs(paired[0::2] - paired[1::2]).max()) if len(paired) else float("nan")
