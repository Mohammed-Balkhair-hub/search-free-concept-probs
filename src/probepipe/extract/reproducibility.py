"""Cache reproducibility (Section 3.10 rule 3, Section 8.3 step 3).

bf16 extraction is bit-identical when the same rows go through the same
batches, and differs by a few bf16 steps when the batches differ (other rows,
other padding). The check therefore has two parts:

- **same batches** (resume, offloading): every value must be equal within
  `reproducibility.max_abs_diff`;
- **different batches** (a re-extracted sample): per (row, layer), cosine
  similarity of at least `reproducibility.cosine_min`, and every element within
  `reproducibility.scaled_error_max` of the stored value in units of that
  dimension's standard deviation over the stored rows.

The scaled error is used instead of an absolute limit because bf16's step grows
with magnitude: LLM activations have a few outlier dimensions far larger than
the rest, where a one-step change exceeds any fixed absolute limit while being
irrelevant next to the spread of that dimension. Cosine alone is not enough,
because those outlier dimensions dominate it and would hide errors in the small
dimensions that a whitened probe (`lw`, `oas`) uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np
from omegaconf import DictConfig

from probepipe.extract.cache import ACTS


@dataclass(frozen=True)
class Comparison:
    """Worst-case differences between two extractions of the same rows."""

    rows: int
    layers: int
    rows_identical: int
    max_abs: float
    min_cosine: float
    max_scaled_error: float
    worst_layer: int

    def same_batches_pass(self, cfg: DictConfig) -> bool:
        """The rule for extractions with identical batches."""
        return self.max_abs <= float(cfg.reproducibility.max_abs_diff)

    def different_batches_pass(self, cfg: DictConfig) -> bool:
        """The rule for extractions whose batches differ."""
        return self.min_cosine >= float(cfg.reproducibility.cosine_min) and self.max_scaled_error <= float(
            cfg.reproducibility.scaled_error_max
        )


def compare_rows(stored_path, stored_positions: np.ndarray, new_path, new_positions: np.ndarray) -> Comparison:
    """Compare `acts` rows of two caches, layer by layer.

    `stored_positions[i]` in the stored cache and `new_positions[i]` in the new
    one must hold the same row. The per-dimension spread is taken over all rows
    of the stored cache, so a small sample is judged against the full cache.
    """
    stored_positions = np.asarray(stored_positions)
    new_positions = np.asarray(new_positions)
    with h5py.File(stored_path, "r") as stored, h5py.File(new_path, "r") as new:
        a_all, b_all = stored[ACTS], new[ACTS]
        n_layers = a_all.shape[1]
        identical = np.ones(len(stored_positions), dtype=bool)
        max_abs = float(0)
        min_cosine = float(1)
        max_scaled = float(0)
        worst_layer = 0
        for layer in range(n_layers):
            # float32 slab, float64 accumulation: a 90,800 x 1536 slab stays near 0.6 GB.
            slab = a_all[:, layer, :].astype(np.float32)
            spread = slab.std(axis=0, dtype=np.float64)
            spread = np.where(spread > 0, spread, np.inf)
            a = slab[stored_positions].astype(np.float64)
            b = b_all[:, layer, :].astype(np.float64)[new_positions]
            diff = np.abs(a - b)
            identical &= diff.max(axis=1) == 0
            max_abs = max(max_abs, float(diff.max()))
            norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            cosine = np.where(norms > 0, (a * b).sum(axis=1) / np.where(norms > 0, norms, 1), 1)
            min_cosine = min(min_cosine, float(cosine.min()))
            scaled = float((diff / spread).max())
            if scaled > max_scaled:
                max_scaled, worst_layer = scaled, layer
    return Comparison(
        rows=len(stored_positions),
        layers=n_layers,
        rows_identical=int(identical.sum()),
        max_abs=max_abs,
        min_cosine=min_cosine,
        max_scaled_error=max_scaled,
        worst_layer=worst_layer,
    )
