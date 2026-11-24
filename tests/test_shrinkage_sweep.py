"""E8: the fixed-λ solver of scripts/shrinkage_sweep.py."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from probepipe.config.loader import repo_root

sys.path.insert(0, str(repo_root() / "scripts"))
import shrinkage_sweep as sweep  # noqa: E402


def _data(rows: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    positive = np.arange(rows) % 2 == 0
    x = rng.normal(size=(rows, width)) * np.linspace(0.5, 3.0, width) + 0.3 * positive[:, None]
    return x, positive


@pytest.mark.parametrize(("rows", "width"), [(40, 60), (80, 30)])
@pytest.mark.parametrize("lam", [0.001, 0.1, 0.5, 0.99])
def test_solve_equals_a_direct_solve_of_the_shrunk_covariance(rows: int, width: int, lam: float) -> None:
    x, positive = _data(rows, width)
    parts = sweep.decompose(x, positive)
    residuals = parts["residuals"]
    covariance = residuals.T @ residuals / rows
    shrunk = (1 - lam) * covariance + lam * np.trace(covariance) / width * np.eye(width)
    expected = np.linalg.solve(shrunk, x[positive].mean(axis=0) - x[~positive].mean(axis=0))
    assert np.allclose(sweep.solve(parts, lam), expected, rtol=1e-8, atol=1e-10)


def test_full_shrinkage_is_the_mass_mean_direction() -> None:
    x, positive = _data(40, 60)
    parts = sweep.decompose(x, positive)
    beta = sweep.solve(parts, 1.0)
    delta = x[positive].mean(axis=0) - x[~positive].mean(axis=0)
    assert np.allclose(beta / np.linalg.norm(beta), delta / np.linalg.norm(delta))


def test_the_formula_shrinkage_matches_sklearn_estimators() -> None:
    from sklearn.covariance import OAS, LedoitWolf

    x, positive = _data(80, 30)
    residuals = sweep.decompose(x, positive)["residuals"]
    assert sweep.formula_lambda("lw", residuals) == pytest.approx(LedoitWolf(assume_centered=True).fit(residuals).shrinkage_)
    assert sweep.formula_lambda("oas", residuals) == pytest.approx(OAS(assume_centered=True).fit(residuals).shrinkage_)
