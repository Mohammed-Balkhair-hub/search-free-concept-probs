"""The closed-form estimators `mm`, `lw` and `oas` (Section 3.5, Task T05).

`mm` is the difference of class means. `lw` and `oas` are linear discriminant
directions β = Σ̂⁻¹(μ₊ − μ₋), where Σ̂ is a shrinkage estimate of the
covariance of the class-centred residuals, fitted with `assume_centered=True`
because the residuals are centred by construction. β is solved by Cholesky
factorisation, never by an explicit inverse. The shrinkage λ comes from the
estimator in closed form and is never searched.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from sklearn.covariance import OAS, LedoitWolf

from probepipe.directions.base import DirectionError, DirectionEstimator, FitParts

_CHOLESKY = "cholesky"
log = logging.getLogger(__name__)


class MassMean(DirectionEstimator):
    """`mm`: β = μ₊ − μ₋ (Marks and Tegmark 2024). No constant; λ is NaN."""

    name = "mm"

    def _fit(self, x, labels, item_ids, seed, mu_pos, mu_neg) -> FitParts:
        return FitParts(beta=mu_pos - mu_neg)


class _ShrinkageLDA(DirectionEstimator):
    """Shared body of `lw` and `oas`: shrunk residual covariance, Cholesky solve."""

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        spec = cfg.directions[self.name]
        if str(spec.solver) != _CHOLESKY:
            raise DirectionError(f"{self.name}: only the Cholesky solver is allowed, not {spec.solver}")
        self.assume_centered = bool(spec.assume_centered)
        self.jitter = float(cfg.directions.cholesky_jitter)

    def _shrinkage(self):
        raise NotImplementedError

    def _fit(self, x, labels, item_ids, seed, mu_pos, mu_neg) -> FitParts:
        positive = labels == self.positive
        residuals = x - np.where(positive[:, None], mu_pos, mu_neg)
        estimator = self._shrinkage().fit(residuals)
        covariance = np.asarray(estimator.covariance_, dtype=self.dtype)
        difference = mu_pos - mu_neg
        beta, jittered = _cholesky_solve(covariance, difference, self.jitter, self.name)
        return FitParts(beta=beta, lam=float(estimator.shrinkage_), jittered=jittered)


class LedoitWolfLDA(_ShrinkageLDA):
    """`lw`: Ledoit–Wolf shrinkage (Ledoit and Wolf 2004, sklearn `LedoitWolf`)."""

    name = "lw"

    def _shrinkage(self):
        return LedoitWolf(assume_centered=self.assume_centered)


class OASLDA(_ShrinkageLDA):
    """`oas`: Oracle Approximating Shrinkage (Chen et al. 2010, sklearn `OAS`)."""

    name = "oas"

    def _shrinkage(self):
        return OAS(assume_centered=self.assume_centered)


def _cholesky_solve(covariance: np.ndarray, rhs: np.ndarray, jitter: float, name: str) -> tuple[np.ndarray, bool]:
    """Solve Σ̂ β = rhs by Cholesky; on failure add `jitter` × trace/D to the diagonal once.

    Shrinkage keeps Σ̂ positive definite, so the jitter should never be needed;
    it is a single fixed amount, never searched (T05 step 6).
    """
    try:
        return cho_solve(cho_factor(covariance, lower=True), rhs), False
    except LinAlgError:
        bump = jitter * float(np.trace(covariance)) / covariance.shape[0]
        log.warning("%s: covariance is not positive definite; adding %s to the diagonal once", name, bump)
        padded = covariance + bump * np.eye(covariance.shape[0], dtype=covariance.dtype)
        try:
            return cho_solve(cho_factor(padded, lower=True), rhs), True
        except LinAlgError as exc:
            raise DirectionError(f"{name}: covariance is not positive definite even after the jitter") from exc
