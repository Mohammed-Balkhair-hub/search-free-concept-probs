"""Task T08: the logistic baselines `cvlr` and `copylr`.

Tests (a) to (d) and (f) use synthetic data and run in CI. Test (e) needs the
TinyLlama development cache and the T04 split file and is skipped where they
are absent. The full-grid timing at D = 1536, n = 1,000 runs on the
benchmark machine and is marked `gpu`, like the other timing guards, so CI
skips it; its result is recorded in docs/ENVIRONMENT.md.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import time

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

import probepipe.baselines  # noqa: F401  (registers cvlr and copylr)
from probepipe.baselines import (
    CV_GRID_COLUMNS,
    CopiedLogistic,
    CrossValidatedLogistic,
    cv_grid_path,
    load_model,
    model_path,
    save_model,
    write_cv_grid,
)
from probepipe.baselines import logistic
from probepipe.config.loader import load_config, repo_root
from probepipe.directions import DirectionError, get_estimator
from probepipe.metrics import auroc


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _with(cfg, patch: dict):
    """A copy of the read-only config with `patch` merged in."""
    changed = copy.deepcopy(cfg)
    OmegaConf.set_readonly(changed, False)
    changed.merge_with(OmegaConf.create(patch))
    OmegaConf.set_readonly(changed, True)
    return changed


def _items(n_items: int, n_folds: int = 5):
    """Two rows per item (positive then negative) and fold = item index mod n_folds."""
    labels = np.tile([1, 0], n_items)
    items = np.repeat(np.array([f"i{k:05d}" for k in range(n_items)], dtype=object), 2)
    folds = np.repeat(np.arange(n_items) % n_folds, 2)
    return labels, items, folds


def _separable(rng, n_items: int, dim: int, margin: float):
    """Separable only along x0 − x1: a shared nuisance of sd 10 hides the class shift.

    The mean difference points along x0 alone, where the nuisance swamps the
    shift, so strong L2 shrinkage (which pulls β toward the mean difference)
    loses AUROC and only weak regularisation separates the classes.
    """
    labels, items, folds = _items(n_items)
    n = labels.size
    x = rng.normal(size=(n, dim))
    nuisance = rng.normal(scale=10.0, size=n)
    x[:, 0] = margin * (2 * labels - 1) + nuisance + rng.normal(scale=margin / 20, size=n)
    x[:, 1] = nuisance
    return x.astype(np.float32), labels, items, folds


def _noise(rng, n_items: int, dim: int):
    labels, items, folds = _items(n_items)
    return rng.normal(size=(labels.size, dim)).astype(np.float32), labels, items, folds


def test_a_separable_data_choose_weak_regularisation(cfg) -> None:
    acts, labels, items, folds = _separable(np.random.default_rng(0), 500, 20, 0.002)
    direction = get_estimator("cvlr", cfg).fit(acts, labels, items, 0, cv_fold=folds)
    assert direction.lam <= 1e-2
    assert auroc(labels, direction.score(acts)) >= 0.99


def test_b_noise_chooses_strong_regularisation_and_chance_auroc(cfg) -> None:
    # Labels independent of x. AUROC does not depend on the size of β, so
    # every λ scores about 0.5 and strong regularisation has no systematic
    # advantage; at 2,000 rows and D = 50 the chosen λ was ≥ 100 in 7 of 8
    # seeds (0 to 7, seed 7 chose 0.03). This test uses seed 0. The CV AUROC
    # was within 0.5 ± 0.05 for all 8 seeds.
    acts, labels, items, folds = _noise(np.random.default_rng(0), 1000, 50)
    direction = get_estimator("cvlr", cfg).fit(acts, labels, items, 0, cv_fold=folds)
    assert direction.lam >= 100
    assert abs(direction.details["cv_auroc"] - 0.5) <= 0.05


def test_c_zscored_beta_matches_the_sklearn_decision_function(cfg) -> None:
    zscore_only = _with(cfg, {"directions": {"cvlr": {"scalings": ["zscore"]}}})
    rng = np.random.default_rng(1)
    acts, labels, items, folds = _separable(rng, 200, 10, 0.5)
    acts = acts * rng.uniform(0.1, 50, size=acts.shape[1]).astype(np.float32) + 3
    direction = get_estimator("cvlr", zscore_only).fit(acts, labels, items, 0, cv_fold=folds)
    assert direction.details["scaling"] == "zscore"
    model = direction.details["model"]
    x = acts.astype(np.float64)
    decision = model.decision_function((x - direction.scale_mean) / direction.scale_std)
    ours = direction.score(acts)
    offset = decision - ours
    np.testing.assert_allclose(offset, offset[0], rtol=0, atol=1e-6 * np.abs(decision).max())
    a, b = ours - ours.mean(), decision - decision.mean()
    assert float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) == pytest.approx(1.0, abs=1e-12)


def test_d_folds_are_the_split_manifests_cv_fold(cfg, monkeypatch) -> None:
    from probepipe.splits import make_splits

    # A real T04 manifest for 300 synthetic items; the fit rows' cv_fold goes in.
    n_items = 300
    rows = pd.DataFrame(
        {
            "row_id": [f"syn-{k:05d}-{side}" for k in range(n_items) for side in "pn"],
            "item_id": [f"syn-{k:05d}" for k in range(n_items) for _ in "pn"],
            "concept": "synthetic",
        }
    )
    manifest = make_splits(rows, 11, cfg)
    fit = manifest[manifest["split"] == str(cfg.splits.names.fit)].reset_index(drop=True)
    labels = np.where(fit["row_id"].str.endswith("p"), 1, 0)
    acts = np.random.default_rng(2).normal(size=(len(fit), 8)).astype(np.float32)
    acts[:, 0] += labels

    seen: list[np.ndarray] = []
    original = logistic._cross_validate

    def spy(x, y, folds, *args):
        seen.append(np.array(folds))
        return original(x, y, folds, *args)

    monkeypatch.setattr(logistic, "_cross_validate", spy)
    in_process = _with(cfg, {"n_jobs": 1})
    get_estimator("cvlr", in_process).fit(
        acts, labels, fit["item_id"].to_numpy(), 11, cv_fold=fit["cv_fold"].to_numpy()
    )
    assert len(seen) == len(cfg.directions.cvlr.lambdas) * len(cfg.directions.cvlr.scalings)
    for folds in seen:
        np.testing.assert_array_equal(folds, fit["cv_fold"].to_numpy())


def test_d_folds_that_break_the_manifest_rules_are_rejected(cfg) -> None:
    acts, labels, items, folds = _noise(np.random.default_rng(3), 50, 4)
    estimator = get_estimator("cvlr", cfg)
    with pytest.raises(DirectionError, match="cv_fold"):
        estimator.fit(acts, labels, items, 0)
    split_item = folds.copy()
    split_item[0] = (split_item[1] + 1) % 5
    with pytest.raises(DirectionError, match="different folds"):
        estimator.fit(acts, labels, items, 0, cv_fold=split_item)
    outside_fit = folds.copy()
    outside_fit[:2] = int(cfg.splits.cv_fold_outside_fit)
    with pytest.raises(DirectionError, match="folds 0..4"):
        estimator.fit(acts, labels, items, 0, cv_fold=outside_fit)
    with pytest.raises(DirectionError, match="one entry per row"):
        estimator.fit(acts, labels, items, 0, cv_fold=folds[:-2])


def test_e_convergence_warnings_are_counted_and_logged(cfg, caplog) -> None:
    starved = _with(cfg, {"n_jobs": 1, "directions": {"cvlr": {"max_iter": 1}}})
    acts, labels, items, folds = _separable(np.random.default_rng(4), 100, 10, 0.5)
    with caplog.at_level(logging.WARNING, logger="probepipe.baselines.logistic"):
        direction = get_estimator("cvlr", starved).fit(acts, labels, items, 0, cv_fold=folds)
    grid = direction.details["cv_grid"]
    assert direction.details["cv_convergence_warnings"] == int(grid["convergence_warnings"].sum()) > 0
    assert "convergence warning" in caplog.text


def _development_inputs(cfg):
    from probepipe.extract.cache import cache_paths, read_row_ids
    from probepipe.extract.selection import cache_name
    from probepipe.splits import splits_path

    root = repo_root()
    cache, _ = cache_paths(cfg, root, "tinyllama", cache_name(cfg, "mwe", str(cfg.extract.dev_subset)))
    splits = splits_path(cfg, root, "mwe", int(cfg.seeds.experiments[0]))
    manifest = root / str(cfg.data.manifest_dirname) / "mwe" / str(cfg.data.rows_filename)
    if not (cache.is_file() and splits.is_file() and manifest.is_file()):
        pytest.skip("needs the TinyLlama development cache and the mwe split file")
    rows = pd.read_parquet(manifest, columns=["row_id", "item_id", "concept", "label"])
    table = pd.DataFrame({"row_id": read_row_ids(cache)}).merge(rows, on="row_id", how="left")
    split = pd.read_parquet(splits, columns=["row_id", "split", "cv_fold"])
    return cache, table.merge(split, on="row_id", how="left")


def test_e_no_convergence_warnings_on_the_development_cache(cfg) -> None:
    from probepipe.extract.cache import read_layer
    from probepipe.splits import copied_layer

    cache, table = _development_inputs(cfg)
    layer = copied_layer(cfg, int(cfg.models.tinyllama.blocks))
    acts = read_layer(cache, layer, list(table["row_id"]))
    fit = table[table["split"] == str(cfg.splits.names.fit)]
    for concept, rows in fit.groupby("concept", sort=True):
        direction = get_estimator("cvlr", cfg).fit(
            acts[rows.index.to_numpy()],
            rows["label"].to_numpy(),
            rows["item_id"].to_numpy(),
            11,
            cv_fold=rows["cv_fold"].to_numpy(),
        )
        assert direction.details["cv_convergence_warnings"] == 0, concept
        assert direction.details["refit_convergence_warnings"] == 0, concept


def test_f_penalty_and_l1_ratio_are_never_passed() -> None:
    pattern = re.compile(r"\b(penalty|l1_ratio)\s*=")
    for path in sorted((repo_root() / "src" / "probepipe").rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            assert not pattern.search(line), f"{path}:{number}: {line.strip()}"


def test_cv_grid_has_44_points_and_one_choice(cfg) -> None:
    acts, labels, items, folds = _separable(np.random.default_rng(5), 100, 10, 0.5)
    direction = get_estimator("cvlr", cfg).fit(acts, labels, items, 0, cv_fold=folds)
    grid = direction.details["cv_grid"]
    assert list(grid.columns) == list(CV_GRID_COLUMNS)
    assert len(grid) == 44 and grid["chosen"].sum() == 1
    chosen = grid[grid["chosen"]].iloc[0]
    assert chosen["lambda"] == direction.lam and chosen["scaling"] == direction.details["scaling"]
    assert chosen["mean_auroc"] == grid["mean_auroc"].max()
    np.testing.assert_allclose(grid["C"], 1 / grid["lambda"])


def test_ties_go_to_the_larger_lambda(cfg) -> None:
    # Easily separable: every grid point scores CV AUROC 1.0, so the largest λ wins.
    acts, labels, items, folds = _items_far_apart(np.random.default_rng(6))
    direction = get_estimator("cvlr", cfg).fit(acts, labels, items, 0, cv_fold=folds)
    assert direction.details["cv_grid"]["mean_auroc"].eq(1.0).all()
    assert direction.lam == max(float(value) for value in cfg.directions.cvlr.lambdas)
    assert direction.details["scaling"] == str(cfg.directions.cvlr.scalings[0])


def _items_far_apart(rng):
    labels, items, folds = _items(100)
    acts = rng.normal(size=(labels.size, 5))
    acts[:, 0] += 20 * (2 * labels - 1)
    return acts.astype(np.float32), labels, items, folds


def test_raw_scaling_sets_identity_scale_tensors(cfg) -> None:
    acts, labels, items, _ = _separable(np.random.default_rng(7), 100, 10, 0.5)
    direction = CopiedLogistic(cfg, lam=1.0).fit(acts, labels, items, 0)
    np.testing.assert_array_equal(direction.scale_mean, 0)
    np.testing.assert_array_equal(direction.scale_std, 1)
    np.testing.assert_allclose(direction.beta, direction.details["model"].coef_[0])


def test_copylr_uses_the_copied_lambda_with_raw_scaling(cfg, tmp_path) -> None:
    acts, labels, items, _ = _separable(np.random.default_rng(8), 100, 10, 0.5)
    record = tmp_path / "lambda_copied.json"
    record.write_text(json.dumps({"lambda": 0.3, "dataset": "halud", "scaling": "raw"}), encoding="utf-8")
    pointed = _with(cfg, {"directions": {"copylr": {"lambda_file": str(record)}}})
    direction = get_estimator("copylr", pointed).fit(acts, labels, items, 0)
    assert direction.estimator == "copylr" and direction.lam == 0.3
    assert direction.details["scaling"] == "raw" and "cv_grid" not in direction.details
    assert direction.details["model"].C == pytest.approx(1 / 0.3)


def test_copylr_refuses_a_missing_or_mismatched_file(cfg, tmp_path) -> None:
    acts, labels, items, _ = _separable(np.random.default_rng(9), 50, 4, 0.5)
    missing = _with(cfg, {"directions": {"copylr": {"lambda_file": str(tmp_path / "absent.json")}}})
    with pytest.raises(DirectionError, match="does not exist yet"):
        get_estimator("copylr", missing).fit(acts, labels, items, 0)
    record = tmp_path / "zscored.json"
    record.write_text(json.dumps({"lambda": 0.3, "scaling": "zscore"}), encoding="utf-8")
    zscored = _with(cfg, {"directions": {"copylr": {"lambda_file": str(record)}}})
    with pytest.raises(DirectionError, match="zscore"):
        get_estimator("copylr", zscored).fit(acts, labels, items, 0)
    with pytest.raises(DirectionError, match="positive"):
        CopiedLogistic(cfg, lam=0.0).fit(acts, labels, items, 0)


def test_both_baselines_are_registered_and_flag_their_fold_needs(cfg) -> None:
    assert isinstance(get_estimator("cvlr", cfg), CrossValidatedLogistic)
    assert isinstance(get_estimator("copylr", cfg), CopiedLogistic)
    assert get_estimator("cvlr", cfg).needs_cv_fold and not get_estimator("copylr", cfg).needs_cv_fold
    assert not getattr(get_estimator("mm", cfg), "needs_cv_fold", False)


def test_cv_grid_and_model_files_beside_the_probe(cfg, tmp_path) -> None:
    acts, labels, items, folds = _separable(np.random.default_rng(10), 100, 10, 0.5)
    direction = get_estimator("cvlr", cfg).fit(acts, labels, items, 0, cv_fold=folds)
    probe = tmp_path / "run" / "agreeableness_cvlr_L12_s11.safetensors"
    grid_file = write_cv_grid(direction, probe, cfg)
    model_file = save_model(direction, probe, cfg)
    assert grid_file == cv_grid_path(probe, cfg) == probe.with_name("agreeableness_cvlr_L12_s11_cvgrid.parquet")
    assert model_file == model_path(probe, cfg) == probe.with_name("agreeableness_cvlr_L12_s11.skops")
    pd.testing.assert_frame_equal(pd.read_parquet(grid_file), direction.details["cv_grid"])
    loaded = load_model(model_file)
    np.testing.assert_array_equal(loaded.coef_, direction.details["model"].coef_)
    copied = CopiedLogistic(cfg, lam=1.0).fit(acts, labels, items, 0)
    with pytest.raises(DirectionError, match="no CV grid"):
        write_cv_grid(copied, probe, cfg)


@pytest.mark.gpu
def test_full_grid_time_at_d1536_n1000(cfg) -> None:
    acts, labels, items, folds = _noise(np.random.default_rng(11), 500, 1536)
    started = time.perf_counter()
    direction = get_estimator("cvlr", cfg).fit(acts, labels, items, 11, cv_fold=folds)
    elapsed = time.perf_counter() - started
    print(f"cvlr full grid, D = 1536, n = 1000: {elapsed:.1f} s (fit_seconds {direction.fit_seconds:.1f})")
    assert direction.fit_seconds <= elapsed
