# Task T05 report: closed-form direction estimators

Owner: MB · Reviewer: TA · Branch: `T05-closed-form-estimators` · Week 7 · Date: 2026-10-27

**Status.** Every step and acceptance test of the T05 card is done and passes. The estimator interface is documented in `docs/SCHEMAS.md`, and T08 can subclass it. This task also settles the reproducibility rule left open by T03 (Section 7), with an experiment on the development cache.

---

## 1. What the task asked for

> **Goal.** `mm`, `lw`, `oas` exactly as Section 3.5, with a common interface used by the baselines of T08.

| Card item | Where it is done |
|---|---|
| Output: `src/probepipe/directions/` with the three estimators and the shared interface (fit → β, μ₊, μ₋, λ, fit seconds) | `base.py` (interface), `closed_form.py` (estimators), `__init__.py` (registry) |
| Output: unit tests | `tests/test_directions.py` (9 tests) |
| Step 1: interface; inputs float32 activations, int labels, item IDs, seed | `DirectionEstimator.fit(acts, labels, item_ids, seed) -> Direction` |
| Step 2: `mm` | `MassMean`: β = μ₊ − μ₋ |
| Step 3: class-centred residuals, `LedoitWolf(assume_centered=True)`, Cholesky solve, λ = shrinkage | `LedoitWolfLDA` |
| Step 4: `oas` the same with `OAS` | `OASLDA` |
| Step 5: time every fit | `Direction.fit_seconds` (wall time after the input checks) |
| Step 6: if Cholesky fails, add 1e-6 × trace/D to the diagonal once and log a warning | `_cholesky_solve`; `directions.cholesky_jitter` |
| Fixed: `assume_centered` true; jitter 1e-6; float64 covariance | read from `directions.lw/oas.assume_centered`, `directions.cholesky_jitter`, `directions.covariance_dtype` |
| Done when: interface documented in `docs/SCHEMAS.md` | new section "Direction estimator interface (T05)" |
| Done when: T08 can subclass it | `register_estimator`; a test subclasses it the way T08 will |

---

## 2. How it works

- **One entry point.** `get_estimator(name, cfg)` returns a configured estimator. `name` must be in `directions.names`; `cvlr` and `copylr` raise "not implemented yet" until T08 registers them.
- **Base class.** `DirectionEstimator.fit` does everything shared:
  - checks the inputs: float32 `(n, D)`, labels in {0, 1} with both classes present, one label and item ID per row, finite values;
  - casts to float64 (`directions.covariance_dtype`);
  - computes μ₊ and μ₋;
  - calls the subclass's `_fit`;
  - checks that β is finite and of length D;
  - times the fit and returns a frozen `Direction`.
- **`mm`.** β = μ₊ − μ₋. λ is NaN, because `mm` has no constant.
- **`lw` / `oas`.**
  - Residuals r = x − μ_{y(x)}.
  - Fit `LedoitWolf` or `OAS` with `assume_centered=True` on r.
  - Solve Σ̂ β = μ₊ − μ₋ with `scipy.linalg.cho_factor` / `cho_solve`. There is no explicit inverse.
  - λ is the estimator's `shrinkage_`.
- **Jitter.** If the factorisation fails, `cholesky_jitter` × trace(Σ̂)/D is added to the diagonal once, a warning is logged and `Direction.jittered` is set. If it fails again, the fit raises. It never happened in any test or real fit: shrinkage keeps Σ̂ positive definite.
- **Scores.** `Direction.score(x)` = x · β in float64, with no intercept (Section 3.5); the threshold rule supplies the cut.
- **For the probe file** (T09, Section 2.4.4), `Direction` carries everything the file needs: `beta`, `mu_pos`, `mu_neg`, `lam` → `lambda`, `n_train` → `n_train_rows`. It also has `scale_mean`/`scale_std` slots for T08's z-scored `cvlr`.

### For T08 (TA)

```python
from probepipe.directions import DirectionEstimator, FitParts, register_estimator

class CrossValidatedLogistic(DirectionEstimator):
    name = "cvlr"
    def _fit(self, x, labels, item_ids, seed, mu_pos, mu_neg) -> FitParts:
        ...  # grid, refit, map back through the scaling
        return FitParts(beta=beta, lam=chosen_lambda, scale_mean=..., scale_std=..., details={"cv_grid": grid})

register_estimator(CrossValidatedLogistic)
```

The base class does the input checks, class means and timing. Because `fit_seconds` is measured around `_fit`, it includes the CV grid, as T08 step 3 asks.

---

## 3. Code

| File | Contents |
|---|---|
| `src/probepipe/directions/base.py` | `Direction`, `FitParts`, `DirectionEstimator`, `DirectionError` |
| `src/probepipe/directions/closed_form.py` | `MassMean`, `LedoitWolfLDA`, `OASLDA`, `_cholesky_solve` |
| `src/probepipe/directions/__init__.py` | `get_estimator`, `register_estimator`, `available_estimators` |
| `tests/test_directions.py` | acceptance tests (a)–(d) and the interface tests |
| `configs/base.yaml`, `docs/SCHEMAS.md` | new key `directions.cholesky_jitter: 1.0e-06` |
| `docs/SCHEMAS.md` | the interface section |

---

## 4. Acceptance tests

| Test | How it is checked | Result |
|---|---|---|
| (a) synthetic Gaussians, shared covariance, D = 50, n = 2,000: `lw` and `oas` recover the Fisher direction with cosine ≥ 0.99; `mm` recovers the mean difference exactly | correlated covariance A Aᵀ/D + 0.5 I, true Fisher direction Σ⁻¹(μ₊ − μ₋); `mm` compared with `np.array_equal` | pass |
| (b) n < D (n = 100, D = 500): `lw` returns a finite β and λ ∈ (0, 1] | also checked for `oas`, and that no jitter was needed | pass |
| (c) TinyLlama development cache: each estimator's thr AUROC > 0.5 on the 2 development concepts | copied layer 13, split seed 11, fit on the fit split, AUROC on the thr split | pass; values below |
| (d) `lw` fit at D = 1536, n = 1,000 under 5 s on the workstation CPU | random data; marked `gpu` (workstation only) | pass, 1.5 s |

Test (c), layer 13 of TinyLlama, 1,000 fit rows and 400 thr rows per concept:

| Concept | `mm` AUROC | `lw` AUROC (λ) | `oas` AUROC (λ) |
|---|---|---|---|
| `agreeableness` | 0.8124 | 0.9966 (0.0001) | 0.9990 (0.0021) |
| `anti-immigration` | 0.7641 | 0.9874 (0.0002) | 0.9949 (0.0022) |

These are smoke values, not results (TinyLlama never enters results). The whitened estimators beat `mm` by a wide margin, which is what the method expects. λ is small because LLM activations are far from spherical: a few outlier dimensions carry most of the variance, so the Ledoit–Wolf target (a scaled identity) is far from the sample covariance and the optimal shrinkage is light.

Other tests:

- `lw` equals sklearn's `LedoitWolf` with a direct solve, to 1e-8.
- The jitter path: a forced Cholesky failure adds exactly `cholesky_jitter` × trace/D once, sets `jittered` and logs the warning; a second failure raises.
- Input checks: non-float32 input, one class, labels outside {0, 1}, mismatched lengths and NaN are each rejected.
- Result fields, dtypes and scores are checked for all three estimators.
- The registry: unknown names are refused, `cvlr` is refused until T08, and a subclass registered like T08's works.

### Fit times (workstation CPU, n = 1,000, best of 2)

| D | Model it matches | `mm` | `lw` | `oas` |
|---|---|---|---|---|
| 896 | `qwen0.5b` | 0.003 s | 0.57 s | 0.56 s |
| 1536 | `qwen1.5b` (main) | 0.006 s | 1.53 s | 1.40 s |
| 2048 | `tinyllama` | 0.008 s | 2.44 s | 2.26 s |
| 3584 | `qwen7b` | 0.013 s | 6.40 s | 5.83 s |
| 4096 | `llama8b` | 0.015 s | 9.06 s | 8.22 s |

The 5 s guard of test (d) holds at the main model's size. At D = 3584 and 4096 a fit takes 6 to 9 s; there is no limit there, but it matters for the E4 and E5 budgets (Section 7.4). The cost is the D × D covariance and its Cholesky factorisation, which grow with D² and D³.

---

## 5. The reproducibility rule (Section 3.10), settled by measurement

T03 left one point open. The plan defined a reproducible cache as cosine ≥ 0.999 **and** max abs ≤ 2e-2 when the same rows are re-extracted, and the absolute limit cannot hold when the batches differ. T05's estimators made it possible to measure what actually matters: how much the probes move.

### Experiment

- **Re-extraction.** All 16,000 rows of `data/cache/tinyllama/mwe_dev.h5` were extracted again under three other batchings: batch 16 with 1,000-row windows; batch 32 with 2,048-row windows sorted ascending instead of descending; batch 64 with 4,096-row windows.
- **Activations.** Each copy was compared with the stored cache at every (row, layer).
- **Probes.** `mm`, `lw` and `oas` were fitted on the fit split (seed 11) of each copy, at layers 1, 13 (copied) and 22, for all 8 concepts, and scored on the thr split: 144 fits per batching.

`scripts/measure_extraction_noise.py` reproduces this experiment (the defaults are these three batchings and layers).

### Activations

| Batching | Rows bit-identical | Max abs | Min cosine | Max error / dimension's SD | Max relative L2 |
|---|---|---|---|---|---|
| batch 16, window 1,000 | 2,504 / 16,000 | 0.625 | 0.99939 | 0.571 | 3.5% |
| batch 32, window 2,048, ascending | 14,472 / 16,000 | 0.750 | 0.99962 | 0.398 | 2.8% |
| batch 64, window 4,096 | 4,218 / 16,000 | 0.625 | 0.99931 | 0.508 | 3.7% |

- Rows whose batch did not change are bit-identical. The others differ by a few bf16 steps.
- Cosine passes 0.999 everywhere. The absolute difference fails 2e-2 everywhere, because the bf16 step at |x| ≈ 20 is 0.125.
- Measured against each dimension's own spread, no element moves by more than 0.57 standard deviations.

### The new rule

| Case | Rule | Observed | Where it applies |
|---|---|---|---|
| Same batches | max abs ≤ 2e-2 per (row, layer) | exactly 0 | resume, offloading (Section 0.11 check 6, T18 (c)), a full re-extraction with the canonical settings |
| Different batches | cosine ≥ 0.999 **and** every element within 1.0 SD of its dimension (`reproducibility.scaled_error_max`) | cosine ≥ 0.99931, scaled error ≤ 0.57 | Section 8.3 step 3, `scripts/check_reproducibility.py` |

- **Why a scaled error replaces the absolute limit.** bf16's step grows with magnitude. LLM activations have outlier dimensions far larger than the rest, so a one-step change there exceeds any fixed absolute limit while being negligible next to that dimension's spread.
- **Why cosine is kept but is not enough.** The outlier dimensions dominate cosine, so it would hide an error in the small dimensions a whitened probe relies on. A unit test builds exactly that case (a 3-SD error in one small dimension, cosine still above 0.999) and checks that the rule fails it.
- **Margin.** The 1.0 limit is almost twice the worst value observed (0.57).

`scripts/check_reproducibility.py` is the Section 8.3 step 3 check. It re-extracts a random 64-row sample on its own, so its batches differ, compares it with the cache and exits 1 on failure. On the development cache it gives cosine 0.99968 and scaled error 0.32, a **pass**. The old absolute rule would have failed (0.375).

### Probes: extraction noise reaches the 0.02 margin

Worst over the three batchings:

| Estimator | max \|ΔAUROC\| at layer 1 / 13 / 22 | mean \|ΔAUROC\| | min cosine between the two β at layer 1 / 13 / 22 |
|---|---|---|---|
| `mm` | 0.002 / 0.012 / 0.007 | ≤ 0.003 | 0.96 / 0.999 / 0.999 |
| `lw` | 0.022 / 0.018 / 0.014 | 0.001–0.009 | 0.55 / 0.64 / 0.69 |
| `oas` | 0.022 / 0.009 / 0.008 | 0.001–0.006 | 0.54 / 0.85 / 0.85 |

The batch-32 ascending variant changed only 10% of rows and gives values about a third of these.

- **What this means.** A 2–3% change in the activations, smaller than any change of model or data, rotates the `lw` and `oas` directions to a cosine as low as 0.54 and moves their AUROC by up to 0.022. The cause is the shrinkage. With 1,000 rows and D = 2,048, `lw` chooses λ ≈ 1e-4, so Σ̂ is barely regularised, and the solve amplifies small perturbations along the low-variance directions. `mm` has no inverse and stays stable.
- **What it does not mean.** The results are still reproducible. Every experiment reads the same pinned cache (the data registry), and the canonical settings re-extract bit-identically. This is a statement about variance, not about a bug.
- **Why it matters for the research.** E1 and E3 call two estimators a "match" when their concept-mean AUROC differs by at most 0.02. For the whitened estimators, extraction noise alone reaches that size on single concepts. The concept mean will move much less, because the per-concept changes have both signs.
- **What happens next.** This is now Section 9.1.14 of the plan. T12 measures the same noise floor on the main model with `scripts/measure_extraction_noise.py --model qwen1.5b --cache mwe --concepts held_out`, and E1 and E3 report it beside every "match" claim.
- **Caveat.** It was measured on TinyLlama only; `qwen1.5b` has D = 1,536 and may behave differently.

---

## 6. Test suite and lint

| Suite | Result |
|---|---|
| `ruff check src tests scripts` | clean |
| `pytest tests/ -m "not gpu"` | 198 passed |
| `pytest tests/ -m gpu` | 9 passed (T03 (a)–(f) and T05 (d)) |
| `python scripts/verify_data.py` | 39 pass, 0 fail, 0 missing |

New in this task: `tests/test_directions.py` (9 tests) and `tests/test_reproducibility.py` (3 tests: identical rows; bf16-sized noise passing only the different-batch rule; a small-dimension error that cosine misses but the rule catches).

---

## 7. Open points

1. **Extraction noise on the main model** (Section 9.1.14). T12 must measure it. If the noise floor on `qwen1.5b` comes close to 0.02 at the concept-mean level, the team should decide whether E1/E3's "match" margin is read against it, or whether results are averaged over two extractions.
2. **`lw` and `oas` shrink very little.** This follows from Section 3.5, which fixes the estimators; it is not a bug (the implementation matches sklearn's to 1e-8). It does make the whitened directions unstable, which is worth a sentence in the method discussion. Stronger shrinkage would be a change of method and is not made here.
3. **The temporary `mm` in T04** (`probepipe.splits.s0.mm_direction`) can now be replaced by `get_estimator("mm", cfg)`. Both compute the same thing. T04's code was left untouched.
4. **Fit time at D = 3,584 and 4,096** is 6 to 9 s per `lw`/`oas` fit, which should go into the E4/E5 budget estimate (Section 7.4).

---

## 8. Files changed

| File | Change |
|---|---|
| `src/probepipe/directions/{base,closed_form,__init__}.py` | new: the interface and the three estimators |
| `src/probepipe/extract/reproducibility.py` | new: `compare_rows` and the two rules |
| `scripts/check_reproducibility.py` | new: the Section 8.3 step 3 check |
| `scripts/measure_extraction_noise.py` | new: the noise-floor measurement (Section 9.1.14, for T12) |
| `tests/test_directions.py`, `tests/test_reproducibility.py` | new |
| `configs/base.yaml`, `docs/SCHEMAS.md` | `directions.cholesky_jitter`, `reproducibility.scaled_error_max`, `reproducibility.check_rows`; the interface section |
| `docs/IMPLEMENTATION_PLAN.md` | Section 3.10 rule 3, Section 0.11 check 6, T18 (c), Section 8.3 step 3, T12 acceptance and done-when, new Section 9.1.14; this morning's row renumbered to 9.1.13 |
| `docs/DECISIONS.md` | T05 entry; correction of this morning's 9.1.12 reference |
| `README.md` | `scripts/` row |
| `docs/Tasks/T05_REPORT.md` | this report |
