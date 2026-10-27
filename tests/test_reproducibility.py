"""The cache reproducibility rule of Section 3.10 on small synthetic caches."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from probepipe.config.loader import load_config
from probepipe.extract.reproducibility import compare_rows


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _cache(path: Path, acts: np.ndarray) -> Path:
    with h5py.File(path, "w") as handle:
        handle.create_dataset("acts", data=acts.astype(np.float16))
    return path


def _stored(rng) -> np.ndarray:
    acts = rng.normal(size=(200, 3, 16))
    acts[:, :, 0] *= 200.0  # one large outlier dimension, as in real activations
    return acts


def test_identical_rows_pass_both_rules(cfg, tmp_path: Path) -> None:
    acts = _stored(np.random.default_rng(0))
    stored = _cache(tmp_path / "a.h5", acts)
    picks = np.array([3, 50, 120])
    new = _cache(tmp_path / "b.h5", acts[picks])
    result = compare_rows(stored, picks, new, np.arange(3))
    assert result.rows_identical == 3 and result.max_abs == 0
    assert result.same_batches_pass(cfg) and result.different_batches_pass(cfg)


def test_bf16_sized_noise_passes_only_the_different_batch_rule(cfg, tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    acts = _stored(rng)
    stored = _cache(tmp_path / "a.h5", acts)
    noisy = acts * (1 + rng.normal(scale=0.01, size=acts.shape))
    new = _cache(tmp_path / "b.h5", noisy)
    result = compare_rows(stored, np.arange(200), new, np.arange(200))
    assert result.max_abs > float(cfg.reproducibility.max_abs_diff)
    assert not result.same_batches_pass(cfg)
    assert result.different_batches_pass(cfg)


def test_an_error_in_a_small_dimension_fails_although_cosine_is_high(cfg, tmp_path: Path) -> None:
    acts = _stored(np.random.default_rng(2))
    stored = _cache(tmp_path / "a.h5", acts)
    broken = acts.copy()
    broken[7, 1, 5] += 3.0  # three standard deviations in one small dimension
    new = _cache(tmp_path / "b.h5", broken)
    result = compare_rows(stored, np.arange(200), new, np.arange(200))
    assert result.min_cosine > float(cfg.reproducibility.cosine_min)
    assert result.max_scaled_error > float(cfg.reproducibility.scaled_error_max)
    assert not result.different_batches_pass(cfg) and result.worst_layer == 1
