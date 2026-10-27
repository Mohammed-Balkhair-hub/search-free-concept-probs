"""Task T05: the closed-form estimators `mm`, `lw`, `oas` and their interface.

Tests (a) and (b) and the interface tests use synthetic data and run in CI.
Test (c) needs the TinyLlama development cache and the T04 split file and is
skipped where they are absent. Test (d) times a fit on the workstation CPU and
is marked `gpu` (workstation only), like the other timing guards.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest

from probepipe.config.loader import load_config, repo_root
from probepipe.directions import (
    Direction,
    DirectionError,
    DirectionEstimator,
    FitParts,
    available_estimators,
    get_estimator,
    register_estimator,
)
from probepipe.directions import closed_form
from probepipe.metrics import auroc

_CLOSED_FORM = ("mm", "lw", "oas")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _gaussian(rng, n_per_class: int, dim: int):
    """Two Gaussians with a shared, correlated covariance; returns data and the true Fisher direction."""
    mixing = rng.normal(size=(dim, dim)) / math.sqrt(dim)
    covariance = mixing @ mixing.T + 0.5 * np.eye(dim)
    shift = rng.normal(size=dim) * 0.3
    chol = np.linalg.cholesky(covariance)
    positive = shift + rng.normal(size=(n_per_class, dim)) @ chol.T
    negative = -shift + rng.normal(size=(n_per_class, dim)) @ chol.T
    acts = np.vstack([positive, negative]).astype(np.float32)
    labels = np.array([1] * n_per_class + [0] * n_per_class)
    items = np.array([f"i{index % n_per_class:05d}" for index in range(2 * n_per_class)], dtype=object)
    fisher = np.linalg.solve(covariance, 2 * shift)
    return acts, labels, items, fisher


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_a_lw_and_oas_recover_the_fisher_direction_and_mm_the_mean_difference(cfg) -> None:
    acts, labels, items, fisher = _gaussian(np.random.default_rng(0), 1000, 50)
    for name in ("lw", "oas"):
        direction = get_estimator(name, cfg).fit(acts, labels, items, seed=11)
        assert _cosine(direction.beta, fisher) >= 0.99, name
        assert 0 < direction.lam <= 1
    mm = get_estimator("mm", cfg).fit(acts, labels, items, seed=11)
    x = acts.astype(np.float64)
    assert np.array_equal(mm.beta, x[labels == 1].mean(axis=0) - x[labels == 0].mean(axis=0))
    assert math.isnan(mm.lam)


def test_b_lw_is_finite_when_rows_are_fewer_than_dimensions(cfg) -> None:
    rng = np.random.default_rng(1)
    acts = rng.normal(size=(100, 500)).astype(np.float32)
    acts[:50] += 0.2
    labels = np.array([1] * 50 + [0] * 50)
    items = np.array([f"i{index % 50:05d}" for index in range(100)], dtype=object)
    for name in ("lw", "oas"):
        direction = get_estimator(name, cfg).fit(acts, labels, items, seed=11)
        assert np.all(np.isfinite(direction.beta)), name
        assert 0 < direction.lam <= 1, name
        assert not direction.jittered


def test_result_fields_and_scores(cfg) -> None:
    acts, labels, items, _ = _gaussian(np.random.default_rng(2), 200, 20)
    for name in _CLOSED_FORM:
        direction = get_estimator(name, cfg).fit(acts, labels, items, seed=11)
        assert isinstance(direction, Direction) and direction.estimator == name
        assert direction.beta.dtype == np.float64 and direction.beta.shape == (20,)
        assert direction.mu_pos.shape == direction.mu_neg.shape == (20,)
        assert direction.n_train == 400 and direction.fit_seconds > 0
        scores = direction.score(acts)
        assert scores.dtype == np.float64
        assert np.allclose(scores, acts.astype(np.float64) @ direction.beta)
        assert auroc(labels, scores) > 0.9


def test_lw_matches_a_direct_computation(cfg) -> None:
    from sklearn.covariance import LedoitWolf

    acts, labels, items, _ = _gaussian(np.random.default_rng(3), 300, 30)
    x = acts.astype(np.float64)
    mu_pos, mu_neg = x[labels == 1].mean(axis=0), x[labels == 0].mean(axis=0)
    residuals = x - np.where((labels == 1)[:, None], mu_pos, mu_neg)
    reference = LedoitWolf(assume_centered=True).fit(residuals)
    expected = np.linalg.solve(reference.covariance_, mu_pos - mu_neg)
    direction = get_estimator("lw", cfg).fit(acts, labels, items, seed=11)
    assert np.allclose(direction.beta, expected, rtol=1e-8, atol=1e-10)
    assert direction.lam == pytest.approx(reference.shrinkage_)


def test_the_jitter_is_added_once_when_cholesky_fails(cfg, monkeypatch, caplog) -> None:
    acts, labels, items, _ = _gaussian(np.random.default_rng(4), 100, 10)
    real = closed_form.cho_factor
    calls = []

    def fail_first(matrix, lower=True):
        calls.append(matrix.copy())
        if len(calls) == 1:
            raise closed_form.LinAlgError("not positive definite")
        return real(matrix, lower=lower)

    monkeypatch.setattr(closed_form, "cho_factor", fail_first)
    direction = get_estimator("lw", cfg).fit(acts, labels, items, seed=11)
    assert direction.jittered and len(calls) == 2
    bump = float(cfg.directions.cholesky_jitter) * np.trace(calls[0]) / calls[0].shape[0]
    assert np.allclose(np.diag(calls[1]) - np.diag(calls[0]), bump)
    assert "not positive definite" in caplog.text

    def always_fail(matrix, lower=True):
        raise closed_form.LinAlgError("not positive definite")

    monkeypatch.setattr(closed_form, "cho_factor", always_fail)
    with pytest.raises(DirectionError):
        get_estimator("lw", cfg).fit(acts, labels, items, seed=11)


def test_inputs_are_checked(cfg) -> None:
    acts, labels, items, _ = _gaussian(np.random.default_rng(5), 20, 5)
    estimator = get_estimator("lw", cfg)
    with pytest.raises(DirectionError):
        estimator.fit(acts.astype(np.float64), labels, items, seed=11)
    with pytest.raises(DirectionError):
        estimator.fit(acts, np.ones_like(labels), items, seed=11)
    with pytest.raises(DirectionError):
        estimator.fit(acts, labels + 1, items, seed=11)
    with pytest.raises(DirectionError):
        estimator.fit(acts, labels[:-1], items, seed=11)
    bad = acts.copy()
    bad[0, 0] = np.nan
    with pytest.raises(DirectionError):
        estimator.fit(bad, labels, items, seed=11)


def test_registry_and_subclassing(cfg) -> None:
    assert {"lw", "mm", "oas"} <= set(available_estimators())
    with pytest.raises(DirectionError):
        get_estimator("nope", cfg)
    if "cvlr" not in available_estimators():
        with pytest.raises(DirectionError):
            get_estimator("cvlr", cfg)

    class Copy(DirectionEstimator):
        name = "copylr"

        def _fit(self, x, labels, item_ids, seed, mu_pos, mu_neg) -> FitParts:
            return FitParts(beta=np.ones(x.shape[1]), lam=0.5, details={"seen_seed": seed})

    from probepipe import directions

    previous = directions._REGISTRY.get("copylr")
    register_estimator(Copy)
    try:
        acts, labels, items, _ = _gaussian(np.random.default_rng(6), 10, 4)
        direction = get_estimator("copylr", cfg).fit(acts, labels, items, seed=22)
        assert direction.lam == 0.5 and direction.details == {"seen_seed": 22}
    finally:
        directions._REGISTRY.pop("copylr", None)
        if previous is not None:
            directions._REGISTRY["copylr"] = previous


def _development_inputs(cfg):
    from probepipe.data.manifest import rows_path
    from probepipe.extract.cache import cache_paths, read_row_ids
    from probepipe.extract.selection import cache_name
    from probepipe.splits import splits_path

    root = repo_root()
    cache, _ = cache_paths(cfg, root, "tinyllama", cache_name(cfg, "mwe", str(cfg.extract.dev_subset)))
    splits = splits_path(cfg, root, "mwe", int(cfg.seeds.experiments[0]))
    manifest = rows_path(cfg, root, "mwe")
    if not (cache.is_file() and splits.is_file() and manifest.is_file()):
        pytest.skip("needs the TinyLlama development cache and the mwe split file")
    rows = pd.read_parquet(manifest, columns=["row_id", "item_id", "concept", "label"])
    table = pd.DataFrame({"row_id": read_row_ids(cache)}).merge(rows, on="row_id", how="left")
    split = pd.read_parquet(splits, columns=["row_id", "split"])
    table = table.merge(split, on="row_id", how="left", validate="one_to_one")
    return cache, table


def test_c_each_estimator_beats_chance_on_the_development_concepts(cfg) -> None:
    from probepipe.extract.cache import read_layer
    from probepipe.splits import copied_layer

    cache, table = _development_inputs(cfg)
    layer = copied_layer(cfg, int(cfg.models.tinyllama.blocks))
    acts = read_layer(cache, layer, list(table["row_id"]))
    names = cfg.splits.names
    for concept in cfg.extract.dev_concepts:
        part = (table["concept"] == str(concept)).to_numpy()
        fit = part & (table["split"] == str(names.fit)).to_numpy()
        thr = part & (table["split"] == str(names.thr)).to_numpy()
        labels = table["label"].to_numpy()
        items = table["item_id"].to_numpy()
        for name in _CLOSED_FORM:
            direction = get_estimator(name, cfg).fit(acts[fit], labels[fit], items[fit], seed=11)
            value = auroc(labels[thr], direction.score(acts[thr]))
            assert value > 0.5, (concept, name, value)


@pytest.mark.gpu
def test_d_lw_fits_d1536_n1000_in_under_5_seconds(cfg) -> None:
    rng = np.random.default_rng(7)
    acts = rng.normal(size=(1000, 1536)).astype(np.float32)
    labels = np.array([1, 0] * 500)
    items = np.array([f"i{index // 2:05d}" for index in range(1000)], dtype=object)
    estimator = get_estimator("lw", cfg)
    started = time.perf_counter()
    direction = estimator.fit(acts, labels, items, seed=11)
    wall = time.perf_counter() - started
    assert direction.fit_seconds < 5.0 and wall < 5.0, (direction.fit_seconds, wall)
