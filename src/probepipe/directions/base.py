"""The shared interface of every direction estimator (Section 3.5, Task T05).

An estimator receives one layer's fit rows as float32, their int labels, their
item IDs and the run seed, and returns a `Direction`: the vector β, the class
means μ₊ and μ₋ of the rows used, the constant λ it used, the row count and
the fit time. The score of a row is s = β · x, with no intercept; the threshold
rule supplies the cut (Section 3.6).

T08's baselines subclass `DirectionEstimator` and implement `_fit`; input
checks, class means, timing and the result object come from the base class,
so every estimator is called and logged the same way.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from omegaconf import DictConfig


class DirectionError(Exception):
    """Raised when an estimator's inputs are malformed or the fit cannot be done."""


@dataclass(frozen=True)
class Direction:
    """One fitted direction and what is needed to log and save it (Section 2.4.4).

    `beta`, `mu_pos` and `mu_neg` are float64. `lam` is the shrinkage or
    regularisation constant actually used; NaN for `mm`, which has none.
    `scale_mean` and `scale_std` are set only by estimators that z-score their
    input (T08's `cvlr`); `beta` is always in the raw activation space.
    """

    estimator: str
    beta: np.ndarray
    mu_pos: np.ndarray
    mu_neg: np.ndarray
    lam: float
    n_train: int
    fit_seconds: float
    jittered: bool = False
    scale_mean: np.ndarray | None = None
    scale_std: np.ndarray | None = None
    details: dict = field(default_factory=dict)

    def score(self, acts: np.ndarray) -> np.ndarray:
        """Scores s = β · x in float64 (Section 3.10)."""
        return np.asarray(acts, dtype=np.float64) @ self.beta


@dataclass(frozen=True)
class FitParts:
    """What a subclass's `_fit` returns to the base class."""

    beta: np.ndarray
    lam: float = math.nan
    jittered: bool = False
    scale_mean: np.ndarray | None = None
    scale_std: np.ndarray | None = None
    details: dict = field(default_factory=dict)


class DirectionEstimator(ABC):
    """Base class: `fit(acts, labels, item_ids, seed) -> Direction`."""

    name: str = ""

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.positive = int(cfg.labels.positive)
        self.negative = int(cfg.labels.negative)
        self.dtype = np.dtype(str(cfg.directions.covariance_dtype))

    def fit(self, acts: np.ndarray, labels: np.ndarray, item_ids, seed: int) -> Direction:
        """Fit on one layer's fit rows. Times everything after the input checks."""
        acts, labels, item_ids = self._check(acts, labels, item_ids)
        started = time.perf_counter()
        x = acts.astype(self.dtype)
        positive = labels == self.positive
        mu_pos = x[positive].mean(axis=0)
        mu_neg = x[~positive].mean(axis=0)
        parts = self._fit(x, labels, item_ids, int(seed), mu_pos, mu_neg)
        elapsed = time.perf_counter() - started
        beta = np.asarray(parts.beta, dtype=self.dtype)
        if beta.shape != (x.shape[1],) or not np.all(np.isfinite(beta)):
            raise DirectionError(f"{self.name}: β is not a finite vector of length {x.shape[1]}")
        return Direction(
            estimator=self.name,
            beta=beta,
            mu_pos=mu_pos,
            mu_neg=mu_neg,
            lam=float(parts.lam),
            n_train=int(len(labels)),
            fit_seconds=float(elapsed),
            jittered=bool(parts.jittered),
            scale_mean=parts.scale_mean,
            scale_std=parts.scale_std,
            details=dict(parts.details),
        )

    @abstractmethod
    def _fit(
        self,
        x: np.ndarray,
        labels: np.ndarray,
        item_ids: np.ndarray,
        seed: int,
        mu_pos: np.ndarray,
        mu_neg: np.ndarray,
    ) -> FitParts:
        """Return β (and λ) from float64 activations and the class means."""

    def _check(self, acts, labels, item_ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        acts = np.asarray(acts)
        labels = np.asarray(labels)
        item_ids = np.asarray(item_ids, dtype=object)
        if acts.ndim != 2:
            raise DirectionError(f"{self.name}: activations must be (rows, D), got {acts.shape}")
        if acts.dtype != np.float32:
            raise DirectionError(f"{self.name}: activations must be float32 (Section 3.5), got {acts.dtype}")
        if labels.shape != (acts.shape[0],) or item_ids.shape != (acts.shape[0],):
            raise DirectionError(f"{self.name}: labels and item IDs must have one entry per row")
        allowed = {self.positive, self.negative}
        if not set(np.unique(labels).tolist()) <= allowed:
            raise DirectionError(f"{self.name}: labels must be in {sorted(allowed)}")
        if not (np.any(labels == self.positive) and np.any(labels == self.negative)):
            raise DirectionError(f"{self.name}: both classes are needed")
        if not np.all(np.isfinite(acts)):
            raise DirectionError(f"{self.name}: activations are not finite")
        return acts, labels.astype(np.int64), item_ids
