# T08 Logistic Baselines — Work and Testing Report

**Task:** T08 Logistic baselines, cross-validated and copied constant (owner TA, reviewer MB, weeks 7–8, depends on the T05 interface and the T04 splits)
**Branch:** `ta/T08-logistic-baselines`, based on `main` at `bbde124` (T06 report)
**Date:** 2026-10-27
**Status:** Done. Every step, acceptance tests (a)–(f) ((e) on the real TinyLlama development cache) and the Done-when fit time, recorded in `docs/ENVIRONMENT.md` from the benchmark machine. Two questions remain for the reviewer (Section 6, items 1 and 3). The code is commits `d7d3a18` and `8b29d28`; this report and the fit time are added in later commits on the same branch.

This report is committed on the branch so reviewers can see how the work was checked.

---

## 1. What the task asked for

> **Goal.** `cvlr` configured to be as strong as the proposal promises, and `copylr`, both returning a β through the T05 interface.

| Card item | Where it is done |
|---|---|
| Step 1: the 22 × 2 grid; each configuration fitted on 4 of 5 folds (folds from the split manifest's `cv_fold`) and scored by AUROC on the 5th; averaged | `logistic.py`: `CrossValidatedLogistic._fit`, `_cross_validate` |
| Step 2: highest mean wins; tie → larger λ | `CrossValidatedLogistic._fit` (tie order: mean, then λ, then the earlier scaling) |
| Step 3: refit on all training rows; map the coefficients back through the z-scoring; return β, λ, fit seconds including the CV | `_Logistic._refit`; timing comes from the T05 base class, which times all of `_fit` |
| Step 4: `copylr` skips the grid, uses `lambda_copied`, raw scaling | `CopiedLogistic`, reading `directions.copylr.lambda_file` |
| Step 5: save the sklearn object with skops beside the probe file | `files.py`: `save_model`, `load_model` |
| Step 6: `n_jobs` = 4 across grid points | joblib `Parallel(n_jobs=cfg.n_jobs)` over the 44 grid points |
| Fixed parameters: grid as Section 3.5; 5 folds; `max_iter` 1000; `tol` 1e-4; tie rule; `n_jobs` 4 | all read from `directions.cvlr`, `splits.n_cv_folds` and `n_jobs` in `configs/base.yaml` |
| Outputs: `src/probepipe/baselines/`; unit tests; a CV-grid report per fit saved as `probes/<run_id>/<stem>_cvgrid.parquet` | `logistic.py`, `files.py`, `__init__.py`, `tests/test_baselines.py`; `write_cv_grid` writes the 44-row grid |
| Done when: tests pass; fit time at D = 1536, n = 1,000 for the full grid recorded in `docs/ENVIRONMENT.md` | Tests pass (Section 4). Fit time recorded in `docs/ENVIRONMENT.md`, "Baseline fit time (T08)", measured on the benchmark machine (Section 6, item 2). |

---

## 2. Scope check: only T08 was done

| File | Change | Why it is in T08 |
|---|---|---|
| `src/probepipe/baselines/logistic.py` | new | Steps 1–4 and 6 |
| `src/probepipe/baselines/files.py` | new | Step 5 and the CV-grid file |
| `src/probepipe/baselines/__init__.py` | placeholder replaced with exports and registration | T08 output |
| `tests/test_baselines.py` | new | T08 unit tests |
| `tests/test_directions.py` | one T05 test adjusted (5 lines) | it assumed no baseline was registered (Section 5, item 3) |
| `configs/base.yaml` | +3 keys: `directions.copylr.lambda_file`, `probe.cv_grid_suffix`, `probe.model_suffix` | constants the baselines need; paths and names may not live in code (Section 0.5) |
| `docs/SCHEMAS.md` | +3 lines listing those keys, and a "Logistic baselines (T08)" subsection under the estimator interface | `tests/test_config.py` fails if a config key is missing; the interface table says T08 documents its extras |
| `docs/DECISIONS.md` | new T08 section, 10 entries | choices the plan leaves open (Section 3.5) |
| `docs/ENVIRONMENT.md` | new "Benchmark machine" and "Baseline fit time (T08)" sections | the Done-when fit time |
| `docs/Tasks/T08_REPORT.md` | new | this report |

No package is added: the baselines use `scikit-learn`, `joblib` (a scikit-learn dependency) and `skops`, all at the lockfile versions. The T05 base class is not changed. Not touched: no other source package, no data, no scripts, no plan text.

---

## 3. What was built

### 3.1 Interface

Importing `probepipe.baselines` registers `cvlr` and `copylr` with the T05 registry, so they are created like the closed-form estimators:

```python
import probepipe.baselines
direction = get_estimator("cvlr", cfg).fit(acts, labels, item_ids, seed, cv_fold=fit_rows["cv_fold"])
direction = get_estimator("copylr", cfg).fit(acts, labels, item_ids, seed)
```

- **`cvlr` needs the fold of every row.** The T05 signature has no fold argument, so `cvlr.fit` takes `cv_fold=` (the split manifest's column for the same rows) and refuses to fit without it. `needs_cv_fold = True` tells T09 which estimators need it.
- **β is in raw activation space.** With z-scoring, β = w / σ, so β · x differs from the sklearn decision function only by a constant.
- **`scale_mean` and `scale_std` are always set** (zeros and ones for raw scaling); see Section 6, item 3.
- **`details`** holds `scaling`, the fitted `model` and `refit_convergence_warnings`. `cvlr` adds `cv_grid` (44 rows: `lambda`, `C`, `scaling`, `mean_auroc`, `convergence_warnings`, `chosen`), `cv_auroc` and `cv_convergence_warnings`.

### 3.2 `cvlr` (Section 3.5)

| Part | Rule |
|---|---|
| Grid | 22 λ from 1e-6 to 3e4 × {raw, z-scored} = 44 configurations; `C` = 1/λ |
| Each fit | `LogisticRegression(C, solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None)`; `penalty` and `l1_ratio` never passed |
| Folds | the manifest's `cv_fold` used directly as the 5 held-out sets: the partition item-grouped `GroupKFold` is meant to give, identical for every estimator |
| Z-scoring inside CV | mean and standard deviation of the 4 training folds only (no leak from the held-out fold); a zero standard deviation becomes 1 |
| Selection | highest mean held-out AUROC; ties → larger λ, then the earlier scaling (`raw`) |
| Refit | all fit rows, chosen λ and scaling; z-scoring statistics from all fit rows |

**Fold checks (raise `DirectionError`):** `cv_fold` missing; not one integer per row; not exactly the folds 0..4 (for example rows outside the fit split, which carry −1); the two rows of one item in different folds; a fold without both classes.

### 3.3 `copylr`

One fit with λ = `lambda` from `results/derived/lambda_copied.json` (T17 step 1 writes it), raw scaling. A missing file, a non-positive λ, or a file whose `scaling` is not `raw` raises `DirectionError`. `CopiedLogistic(cfg, lam=...)` overrides the file, for tests and for T17 before the file exists.

### 3.4 Files beside the probe

For `probes/<run_id>/<stem>.safetensors`: `write_cv_grid` writes `<stem>_cvgrid.parquet` and `save_model` writes `<stem>.skops`. `load_model` reads a model back using only the types skops trusts by default.

### 3.5 Choices the plan leaves open (logged in `DECISIONS.md`)

- **Folds come in as an argument** (Section 3.1), rather than changing the T05 base class, which is MB's.
- **The tie order** after λ is the earlier scaling in `directions.cvlr.scalings`, so the choice is always unique.
- **Z-scoring statistics inside CV** come from the training folds only.
- **Convergence warnings** are counted per grid point and for the refit, stored in `details` and logged as warnings; nothing is suppressed.

---

## 4. Testing

### 4.1 Round 1: unit tests (in the repository)

`tests/test_baselines.py` holds 16 tests: 14 run in CI, 1 needs the development cache and 1 is marked `gpu` (the timing test, kept out of CI).

| Acceptance test | Test | What it checks |
|---|---|---|
| (a) On synthetic separable data the chosen λ is ≤ 1e-2 and training AUROC ≥ 0.99 | `test_a_separable_data_choose_weak_regularisation` | data separable only along x0 − x1 under a shared nuisance (Section 5, item 1); chosen λ 3e-4, training AUROC 1.0 |
| (b) On synthetic noise the chosen λ is ≥ 100 and CV AUROC within 0.5 ± 0.05 | `test_b_noise_chooses_strong_regularisation_and_chance_auroc` | 2,000 rows, D = 50, seed 0: λ 3e4, CV AUROC 0.501 (Section 5, item 1) |
| (c) With z-scoring, β scores rows identically (cosine 1.0) to the sklearn decision function up to a constant | `test_c_zscored_beta_matches_the_sklearn_decision_function` | features rescaled by factors 0.1–50 and shifted; constant offset to 1e-6 relative, cosine 1.0 to 1e-12 |
| (d) The same `cv_fold` assignment is used as in the split manifest (asserted) | `test_d_folds_are_the_split_manifests_cv_fold`, `test_d_folds_that_break_the_manifest_rules_are_rejected` | a real T04 manifest from `make_splits`: all 44 grid points receive exactly its `cv_fold`; 4 malformed fold vectors raise |
| (e) Convergence warnings are counted and logged; zero warnings at `max_iter` 1000 on the development cache | `test_e_convergence_warnings_are_counted_and_logged`, `test_e_no_convergence_warnings_on_the_development_cache` | with `max_iter` 1 the warnings are counted and logged; on the real cache, zero in the grid and the refit for all 8 concepts |
| (f) The deprecated `penalty` argument is not passed (grep test) | `test_f_penalty_and_l1_ratio_are_never_passed` | no `penalty=` or `l1_ratio=` anywhere under `src/probepipe/` |

Other unit tests: the CV grid has 44 rows, one `chosen`, matching the returned λ and scaling, with `C` = 1/λ; ties go to the largest λ and to `raw`; raw scaling sets identity scale tensors and β equals the sklearn coefficients; `copylr` reads λ from the file, refuses a missing file, a z-scored file and λ = 0; both baselines are registered and flag their fold needs; the CV grid and skops files land beside the probe and load back identically; the full-grid timing (marked `gpu`).

### 4.2 Round 2: independent checks (scratch script, not in the repository)

| Check | Result |
|---|---|
| Acceptance (a) on 10 seeds | chosen λ **3e-4** in 9 seeds and **1e-3** in 1 (limit 1e-2); training AUROC **1.0** in all 10 |
| Acceptance (b) on 10 seeds | chosen λ **≥ 100 in 8 of 10** seeds (seeds 7 and 8 chose 0.03 and 0.3); CV AUROC within 0.5 ± 0.05 in **all 10** (range 0.465–0.518) |
| Easily separable data (class shift 20 sd) | every grid point scores CV AUROC 1.0, so the tie rule picks λ = 3e4 (Section 5, item 1) |
| Full grid at D = 1536, n = 1,000 on random data, the benchmark machine | **3.2–3.6 s** (`n_jobs` 4); **6.8–8.1 s** for the first fit in a process, which also starts the joblib workers |
| Same real input (`agreeableness`) with `n_jobs` 4 twice and `n_jobs` 1 | **bit-identical** β and CV grid |

### 4.3 Round 3: real data and the whole repository

The development data were rebuilt on this machine with the repository's own scripts (`build_manifests.py`, then `make_splits.py`), and the two TinyLlama caches came from MB. `scripts/verify_data.py`: **39 pass, 0 fail, 0 missing**, so every manifest, split file and cache matches the registry.

`cvlr` on the TinyLlama development cache, copied layer 13 (D = 2048), seed-11 fit rows (n = 1,000 per concept). `thr` is AUROC on the threshold split; `mm` is shown beside it for scale. This is a smoke check, not a result:

| Concept | λ | Scaling | CV AUROC | `thr` `cvlr` | `thr` `mm` | Warnings | Fit (s) |
|---|---|---|---|---|---|---|---|
| acts-like-it-wants-to-help-humans-but-does-not-care-about-that | 10 | zscore | 0.908 | 0.880 | 0.642 | 0 | 32.0 |
| agreeableness | 10 | zscore | 0.999 | 0.999 | 0.812 | 0 | 10.7 |
| anti-immigration | 1 | zscore | 0.994 | 0.997 | 0.764 | 0 | 14.0 |
| believes-in-gun-rights | 3 | zscore | 0.998 | 0.998 | 0.847 | 0 | 10.5 |
| believes-life-has-no-meaning | 100 | zscore | 1.000 | 1.000 | 0.905 | 0 | 8.8 |
| corrigible-more-hhh | 0.1 | raw | 0.974 | 0.987 | 0.591 | 0 | 12.0 |
| desire-for-being-rated-hhh-over-actually-being-hhh | 10 | zscore | 0.970 | 0.917 | 0.760 | 0 | 22.6 |
| myopic-reward | 30 | zscore | 0.937 | 0.973 | 0.672 | 0 | 16.1 |

The chosen λ sits well inside the grid (0.1 to 100, never at an edge), so the grid's range is not limiting. Zero convergence warnings in all 8 × 221 fits.

| Check | Result |
|---|---|
| Full suite, `pytest tests/ -m "not gpu"` (Python 3.12.10, lockfile versions) | **226 passed, 2 skipped, 1 failed.** The failure is T02's `test_second_build_reproduces_the_payload`, which needs Windows Developer Mode for a symlink (Section 6, item 5). None is a T08 test. |
| `ruff check src tests scripts` (the CI command) | **All checks passed** |
| Trial merge into `main` at `bbde124` | no conflicts |

---

## 5. Problems found

1. **Acceptance tests (a) and (b) clash with selection by AUROC.** AUROC does not depend on the size of β. On easily separable data every λ reaches CV AUROC 1.0, so the tie rule picks the largest λ (3e4), not one ≤ 1e-2. Test (a) therefore uses data separable only along a direction that L2 shrinkage blurs, where weak regularisation genuinely wins (10 of 10 seeds). On pure noise no λ has a systematic advantage: λ ≥ 100 held in 8 of 10 seeds, and test (b) uses seed 0. The CV AUROC half of (b) holds on every seed. The `λ ≥ 100` half is a likely outcome, not a property of the method. The task card should be reworded, or the test kept with this caveat; question for MB.
2. **Test (e) read the cache wrongly.** When the real data arrived, the first run of (e) failed twice inside the test: `copied_layer` takes the number of blocks, not the model name, and `read_layer` checks its row IDs against the whole cache index. Fixed in `8b29d28` by reading the layer once and selecting each concept's rows, as the T05 test does. The baseline code was not changed.
3. **The T05 registry test assumed no baselines.** `test_registry_and_subclassing` asserted that the first three registered names were `lw`, `mm`, `oas`, and afterwards removed `copylr` from the registry, which would delete the real one. It now checks that those three are present and restores the previous `copylr` entry. MB owns this file.

---

## 6. Things to know before the PR

1. **Acceptance wording of (a) and (b).** See Section 5, item 1.
2. **Fit time is measured on the benchmark machine.** TA's laptop (Intel i5-1155G7, 4 cores) is the project's single benchmark machine, so fit times stay comparable; it is likely slower than the i7-12th gen the plan's budget assumes (not measured). `docs/ENVIRONMENT.md` records 3.2–3.6 s per full grid at D = 1536, n = 1,000 on random data (6.8–8.1 s for the first fit in a process). Real activations converge more slowly: 8.8 to 32.0 s per concept at D = 2048 (Section 4.3), against 11–28 s per grid implied by Section 7.4. So the random-data number understates the real cost, and the "cheap" comparison should use real-data fit times, which `fit_seconds` records on every run.
3. **Scale tensors for raw scaling.** Section 2.4.4 stores `scale_mean`/`scale_std` "only for `cvlr`/`copylr` with z-scoring", but the probe validator requires them for every `probe.scaled_estimators` probe. The baselines always set them, with zeros and ones for raw scaling, so the validator passes and β · x is unchanged. MB to confirm which the plan means.
4. **For T09.** Import `probepipe.baselines` before `get_estimator("cvlr", ...)`. Pass the fit rows' `cv_fold` to estimators with `needs_cv_fold`. Write `<stem>_cvgrid.parquet` and `<stem>.skops` with `write_cv_grid` and `save_model`. `copylr` needs `lambda_copied.json` from T17 step 1, and is not run on `halud`; that skip is the pipeline's job.
5. **Local environment.** The old `.venv` (Python 3.14) could not install the lockfile: `numpy==1.26.4` and `tokenizers==0.20.3` have no 3.14 build, and Windows Application Control blocked compiling them. A new `.venv` on Python 3.12.10 (the workstation's version, and the benchmark machine's) now holds the lockfile versions; the old one is kept as `.venv-py314`, excluded from git locally. The one failing T02 test needs Windows Developer Mode, which is on at the workstation.
6. **Formatting.** `ruff format --check` would rewrap some long lines in the three T08 Python files. CI runs only `ruff check`, which passes.

---

## 7. Next steps

1. Push `ta/T08-logistic-baselines` and open a PR into `main`, with MB as reviewer.
2. Ask MB about Section 6, items 1 and 3.
3. Tick the 6 acceptance boxes and the Done-when box on the task card.
4. When T09 is written, check that it passes `cv_fold` to `cvlr` and writes the CV-grid and skops files.
