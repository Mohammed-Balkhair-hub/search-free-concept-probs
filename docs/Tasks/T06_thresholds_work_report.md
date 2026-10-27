# T06 Threshold Rules — Work and Testing Report

**Task:** T06 Threshold rules (owner TA, reviewer SA, weeks 7–8, depends on T01 and T05)
**Branch:** `ta/T06-threshold-rules`, based on `main` at `0b6c280` (T05)
**Date:** 2026-10-27
**Status:** Every step and acceptance test is done, and all T06 tests pass. The code is commit `9464f0e`; this report is added in a second commit on the same branch.

This report is committed on the branch so reviewers can see how the work was checked.

---

## 1. What the task asked for

> **Goal.** The four rules of Section 3.6 under both objectives, taking only a score vector and labels.

| Card item | Where it is done |
|---|---|
| Step 1: `gauss` both objectives (root between the means via `brentq` on the log-density difference; midpoint fallback) | `rules.py`: `_gauss_target`, `_gauss_balanced` |
| Step 2: `pct` both objectives | `rules.py`: `_pct_target`, `_pct_balanced` |
| Step 3: `platt` balanced (1-D logistic, `C` = 1e6) | `rules.py`: `_platt_balanced` |
| Step 4: `iso` balanced | `rules.py`: `_iso_balanced` |
| Step 5: NaN for the undefined combinations, never raise on them | `platt` and `iso` under `target_fpr` map to `_undefined` |
| Step 6: one function that applies all rules and returns the `(R,)` vector in the fixed order | `all_thresholds(scores, labels, objective, cfg)` |
| Fixed parameters: `target_fpr` 0.02; `platt_C` 1e6; `iso_out_of_bounds` clip; rule order `gauss, pct, platt, iso` | all read from the `thresholds` group of `configs/base.yaml` |
| Outputs: `src/probepipe/thresholds/`, unit tests | `rules.py`, `__init__.py`, `tests/test_thresholds.py` |
| Done when: tests pass; T09 consumes the all-rules function | Tests pass (Section 5). The T09 half can only be confirmed when T09 is written. |

---

## 2. Scope check: only T06 was done

| File | Change | Why it is in T06 |
|---|---|---|
| `src/probepipe/thresholds/rules.py` | new | Steps 1–6 |
| `src/probepipe/thresholds/__init__.py` | placeholder replaced with exports | T06 output |
| `tests/test_thresholds.py` | new | T06 unit tests |
| `configs/base.yaml` | +3 keys: `thresholds.objectives`, `thresholds.gauss_std_ddof`, `thresholds.iso_probability` | constants the rules need; numbers and names may not live in code (Section 0.5) |
| `docs/SCHEMAS.md` | +3 lines listing those keys | `tests/test_config.py` fails if a config key is missing from `SCHEMAS.md` |
| `docs/DECISIONS.md` | new T06 section, 6 entries | choices the plan leaves open (Section 6) |
| `docs/Tasks/T06_thresholds_work_report.md` | new | this report |

No package is added: the rules use `scipy` and `scikit-learn`, which T07 already declared at the lockfile versions. Not touched: no other source package, no data, no scripts, no plan text, no other task's files.

---

## 3. What was built

### 3.1 Interface

- `set_threshold(rule, objective, scores, labels, cfg)` returns one θ (float).
- `all_thresholds(scores, labels, objective, cfg)` returns a float64 `(R,)` vector in `thresholds.rule_order` (`gauss, pct, platt, iso`). T09 casts it to float32 for the probe file (Section 2.4.4).
- `rule_order(cfg)` returns that order; `TARGET_FPR` and `BALANCED` name the objectives; `ThresholdError` is raised for malformed input.

A row is predicted positive when s > θ, the same strict rule as the metrics module (T07), so a row exactly at θ is negative.

### 3.2 The rules (Section 3.6)

| Rule | `target_fpr` (α = 0.02) | `balanced` |
|---|---|---|
| `gauss` | θ = μ_neg + σ_neg · Φ⁻¹(1 − α), `scipy.stats.norm.ppf` | the equal-density point of the two class Gaussians between the class means, found by `scipy.optimize.brentq` on the log-density difference; midpoint of the means if there is no crossing |
| `pct` | the empirical (1 − α) quantile of the negative scores, `numpy.quantile(method="linear")` | the midpoint of the class medians |
| `platt` | NaN | 1-D `LogisticRegression(C=1e6)` of label on s; θ where the fitted probability is 0.5 |
| `iso` | NaN | `IsotonicRegression(out_of_bounds="clip")` of label on s; θ = the smallest s whose fitted probability is ≥ 0.5 |

### 3.3 Input checks and fallbacks

**Raise `ThresholdError`:** an unknown rule or objective; scores and labels not 1-D or of different length; non-finite scores; labels outside {0, 1}; no negative rows; no positive rows under `balanced`. `target_fpr` needs only negatives.

**Fixed fallbacks, never searched, each logged as a warning:**

| Situation | Result |
|---|---|
| `gauss` balanced: equal means, a class with zero spread, or no crossing between the means | midpoint of the class means (the card's rule) |
| `iso` balanced: no fitted probability reaches 0.5 | the maximum score (the card's Risks row) |
| `platt` balanced: every score equal, or a fitted slope of zero | NaN |

### 3.4 Choices the plan leaves open (logged in `DECISIONS.md`)

- **σ uses `ddof` 0** (`thresholds.gauss_std_ddof`), the maximum-likelihood spread of a fitted Gaussian. At 200 negatives, `ddof` 1 would make σ about 0.25% larger.
- **`platt` is fitted on standardised scores**, and θ is mapped back to the raw scale. The scale of β differs by orders of magnitude between estimators, and an unscaled 1-D fit then puts θ at a different point depending on that scale. With `C` = 1e6 the fit is effectively unregularised, so nothing else changes; a test checks that θ moves exactly with an affine change of the scores.
- **`iso_probability` is its own key** (0.5), separate from `platt_probability`, so each rule's cut is named once.

---

## 4. Testing

### 4.1 Round 1: unit tests (in the repository)

`tests/test_thresholds.py` holds 24 test cases, counting each parametrised case separately.

| Acceptance test | Test | What it checks |
|---|---|---|
| (a) On two well-separated Gaussians (n = 10,000 each), `gauss` and `pct` under `target_fpr` give achieved FPR on a fresh sample within 0.02 ± 0.005 | `test_a_target_fpr_rules_hit_the_target_on_a_fresh_sample` | classes N(±2, 1); θ set on one sample, FPR measured on a second |
| (b) Under `balanced`, all four rules give balanced accuracy within 0.01 of each other | `test_b_balanced_rules_agree_in_balanced_accuracy` | classes N(±1, 1), n = 10,000 each |
| (c) `pct` with 150 negatives returns the 3rd-highest negative score (between the 3rd and 4th); the test documents the exact value | `test_c_pct_with_150_negatives_cuts_between_the_3rd_and_4th_highest` | negatives 0 … 149: position 149 × 0.98 = 146.02, so θ = 146.02, and exactly the top 3 negatives are flagged (FPR 3 / 150 = 0.02) |
| (d) `pct` on s and on exp(s) classifies identically | `test_d_pct_target_is_invariant_to_a_monotone_transform` | same predictions row by row |
| (e) NaN, not an exception, for `platt`/`iso` under `target_fpr` | `test_e_platt_and_iso_are_nan_under_target_fpr` | both through `set_threshold` and in the `all_thresholds` vector |

Other unit tests: the fixed rule order and float64 `(4,)` shape under both objectives; `gauss` target against the closed form; `gauss` balanced at the equal-density point, at the midpoint for equal spreads, and its fallback with the logged warning; `pct` balanced as the midpoint of the medians; `platt` invariant to the score scale and near 0 on symmetric classes; `iso` at the smallest score reaching 0.5 and its fallback with the logged warning; constant scores never raise; 7 malformed inputs raise `ThresholdError`; `target_fpr` works with negatives only.

### 4.2 Round 2: independent checks (scratch script, not in the repository)

| Check | Result |
|---|---|
| Acceptance (a) repeated on 20 random seeds | worst \|FPR − 0.02\| = **0.0029** (limit 0.005) |
| Acceptance (b) repeated on 20 random seeds | worst balanced-accuracy spread = **0.0021** (limit 0.01) |
| Scores multiplied by 1e-6 and by 1e6 | θ / scale identical for every rule and both objectives; no warnings |
| Perfectly separable classes (scores in [5, 6] and [−6, −5]) | `gauss`, `pct`, `platt` cut inside the gap; no convergence warning; `iso` see Section 6, item 1 |
| A threshold split of the plan's size (200 negatives), `target_fpr` | finite θ for `gauss` and `pct`, NaN for `platt` and `iso` |

### 4.3 Round 3: whole repository

| Check | Result |
|---|---|
| `pytest tests/test_thresholds.py tests/test_literals.py tests/test_config.py` | **30 passed** |
| Full suite, `pytest tests/ -m "not gpu" --continue-on-collection-errors` | **138 passed, 11 skipped; 3 failed and 3 not collected.** All six need `tqdm` or `transformers`, which are not in the local `.venv` (Section 6, item 4). None is a T06 test. |
| `ruff check src tests scripts` (the CI command) | **All checks passed** |
| Trial merge into `main` at `0b6c280` | no conflicts |

---

## 5. Problems found

None that change a value. The checks in Section 4.2 found only the `iso` boundary behaviour in Section 6, item 1, which follows the plan as written.

---

## 6. Things to know before the PR

1. **`iso` on separable classes.** Section 3.6 sets θ to the smallest score whose fitted probability is ≥ 0.5. When the classes do not overlap, that is the lowest positive score, and with the strict s > θ rule that one positive is predicted negative. On a 200 + 200 threshold split this costs about 0.0025 balanced accuracy, below the 0.01 that E2 treats as a difference. The plan was followed as written; raise it with SA if E2 should use a cut between the classes instead.
2. **Formatting.** `ruff format --check` would rewrap two long lines in `rules.py`. CI runs only `ruff check`, which passes.
3. **T09 half of "Done when".** T09 must call `all_thresholds`; this can only be confirmed when T09 is written.
4. **Tests that could not run locally.** `tqdm` and `transformers` are missing from the local `.venv` (Python 3.14.6; the pinned `numpy==1.26.4` has no 3.14 wheel, and Windows Application Control blocked a source build). This affects T02, T03, T04 and T05 tests, not T06. CI installs from the lockfile and runs them.

---

## 7. Next steps

1. Push `ta/T06-threshold-rules` and merge into `main`.
2. Ask SA (the T06 reviewer) to look at the merged code and at Section 6, item 1.
3. Tick the 5 acceptance boxes on the task card.
4. When T09 is written, check that it calls `all_thresholds`.
