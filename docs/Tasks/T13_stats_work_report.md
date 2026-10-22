# T13 Statistics Module — Work and Testing Report

**Task:** T13 Statistics module (owner TA, reviewer MB, week 8, depends on T07)
**Branch:** `ta/T13-statistics`, based on `main` at `2ac2b46` (T03), the latest `main` on GitHub when the work was done
**Date:** 2026-10-22
**Status:** Every step and acceptance test is done, and all T13 tests pass. Not committed yet; the PR is not open.

This report is committed on the branch so reviewers can see how the work was checked.

---

## 1. What the task asked for

> **Goal.** Every analysis of Section 3.8 as a function over a metrics table, so that no experiment analysis script computes statistics by hand.

| Card item | Where it is done |
|---|---|
| Step 1: paired Wilcoxon over concepts with the fixed arguments; returns statistic, p, n, median difference, bootstrap CI | `inference.py`: `paired_wilcoxon` (vectors) and `compare` (metrics table) |
| Step 2: Holm over a list of p-values | `inference.py`: `holm`, and `family` for one results table |
| Step 3: bootstrap mean CI | `inference.py`: `bootstrap_ci`, `bootstrap_mean_ci`, `concept_mean_ci` |
| Step 4: two-way η² decomposition for a balanced concept × layer rule × estimator table | `variance.py`: `eta_squared` |
| Step 5: the E3 match / trail / inconclusive classifier | `match.py`: `classify_match` |
| Step 6: table formatter that always prints effect size, CI, n and corrected p together | `table.py`: `format_table` |
| Section 3.8, "Reporting of seeds": every table reports mean ± SD across seeds | `select.py`: `seed_values`; `inference.py`: `seed_spread`, attached by `compare` and `concept_mean_ci`; `table.py` prints it on every row (added in the review, Section 4.2) |
| Fixed parameters: Section 3.8 | all read from the `statistics` and `seeds` groups of `configs/base.yaml` |
| Outputs: `src/probepipe/stats/`, unit tests, `docs/STATS.md` | 6 source files, `tests/test_stats.py`, `docs/STATS.md` |
| Done when: tests pass; T14 analysis uses only these functions | Tests pass (Section 5). The T14 half can only be confirmed when T14's analysis is written. |

---

## 2. Scope check: only T13 was done

Every changed file:

| File | Change | Why it is in T13 |
|---|---|---|
| `src/probepipe/stats/__init__.py` | placeholder replaced with exports | T13 output |
| `src/probepipe/stats/select.py` | new | reads per-concept values from a metrics table, with the safety checks of Section 3.1 |
| `src/probepipe/stats/inference.py` | new | Steps 1–3 |
| `src/probepipe/stats/variance.py` | new | Step 4 |
| `src/probepipe/stats/match.py` | new | Step 5 |
| `src/probepipe/stats/table.py` | new | Step 6 |
| `tests/test_stats.py` | new | T13 unit tests |
| `docs/STATS.md` | new | T13 output: every function's inputs and the exact scipy and statsmodels calls, in prose |
| `configs/base.yaml` | +1 line: `statistics.table_significant_digits: 3` | Step 6 needs a number of digits for printed tables. `3` is not on the allow-list for numbers in code (`tests/test_literals.py`), so it lives in the config (plan Section 8.2, item 2). |
| `docs/SCHEMAS.md` | +1 line listing that key | `tests/test_config.py::test_constants_match_schemas` fails if a config key is missing from `SCHEMAS.md` |
| `pyproject.toml` | +1 dependency: `statsmodels==0.15.0` | Step 2 requires `multipletests`. The version is already in `env/requirements.lock.txt`, so this is not a new package (Section 8.2, item 3). |
| `env/requirements-local.txt` | `statsmodels==0.15.0` and its dependency `patsy==1.0.3` | keeps the local install in line with `pyproject.toml`; same versions as the lockfile |
| `docs/DECISIONS.md` | new T13 section, 6 entries | choices the plan leaves open (Section 6) |
| `docs/Tasks/T13_stats_work_report.md` | new | this report |

Not touched: no other source package, no data, no scripts, no plan text, no other task's files.

---

## 3. What was built

Every function works on a long-format metrics table (Section 2.4.5) or on plain vectors. The full description, with every argument passed to scipy and statsmodels, is in `docs/STATS.md`.

### 3.1 `select.py`: reading values from a metrics table

`concept_values(frame, metric, where)` keeps the rows of one metric that match a filter dictionary, then averages over seeds to one value per concept. It refuses inputs that would otherwise give a wrong number without any warning:

| Refused input | Why |
|---|---|
| filter matches no rows | a typo in a filter would otherwise give an empty result |
| NaN in `value` | pandas' mean would skip it silently |
| more than one row per (concept, seed) | the filter is missing a column, such as `eval_split`, and unrelated settings would be averaged together |
| concepts with different sets of seeds | a run is missing, and one concept would be averaged over fewer seeds |
| a column the analysis needs is absent | reported by name instead of a raw `KeyError` |

`seed_values(frame, metric, where)` applies the same checks and averages over concepts instead, giving one value per seed.

### 3.2 `inference.py`: Wilcoxon, Holm, bootstrap, spread across seeds

| Function | What it does |
|---|---|
| `paired_wilcoxon(a, b)` | `scipy.stats.wilcoxon` on `a − b` with `zero_method="pratt"`, `alternative="two-sided"`, `method="auto"`. Returns a `PairedResult`: `statistic`, `p`, `n`, `mean_diff`, `median_diff`, `ci_low`, `ci_high` (bootstrap 95% CI of the median difference). |
| `compare(frame, metric, where_a, where_b)` | builds both per-concept vectors with `concept_values`, checks they cover the same concepts and seeds, calls `paired_wilcoxon`, and attaches the spread across seeds of the concept-mean difference |
| `seed_spread(per_seed)` | mean and sample SD (`ddof=1`) of one value per seed, as a `SeedSpread` (`mean`, `sd`, `n_seeds`); needs at least two seeds |
| `holm(pvalues)` | `statsmodels.stats.multitest.multipletests(p, alpha=0.05, method="holm")`; returns adjusted p-values and reject flags in input order |
| `family(results)` | one results table = one Holm family: takes `{name: PairedResult}` and returns a table with the seed spread, `p_holm` and `reject` added |
| `bootstrap_ci(values, statistic)` | percentile bootstrap, 10,000 resamples, a fresh `default_rng(0)` on every call, 2.5 and 97.5 percentiles |
| `bootstrap_mean_ci(values)`, `concept_mean_ci(frame, metric, where)` | mean with its CI, from a vector or from one setting of a metrics table; the table version also attaches the spread across seeds |

### 3.3 `variance.py`: η² decomposition (E1)

`eta_squared(frame, metric, factors=("layer_rule", "estimator"))` averages over seeds to one value per (concept, layer rule, estimator) cell and checks the design is balanced. It then computes the two-way sums of squares with concept as a blocking factor, from cell means, and returns η² for `layer_rule`, `estimator`, `layer_rule:estimator`, `concept` and `residual`. The five sum to 1. The number of estimator levels comes from the table, so it works for the 3 estimators of Section 3.8 and the 4 of T14.

### 3.4 `match.py`: the E3 rule

`classify_match(mean_diff, p_holm)`, where `mean_diff` is the closed-form estimator minus `cvlr`:

- **match:** |mean_diff| ≤ 0.02 and p_holm ≥ 0.05
- **trails:** mean_diff < −0.02 and p_holm < 0.05
- **inconclusive:** anything else

### 3.5 `table.py`: results tables

`format_table(family_table)` prints a Markdown table with comparison, n, median difference [95% CI], mean difference ± SD over seeds (with the seed count), p and Holm p, to 3 significant digits. It raises if any of these is missing or NaN, or a row has fewer than two seeds, so a p-value is never printed without its effect size, CI, seed spread and n. Table rows therefore come from `compare` on a metrics table, not from bare vectors.

---

## 4. Problems found during testing and fixed

### 4.1 Edge-case testing

Edge-case testing (round 2, Section 5.2) found four problems in the first version:

| Input | Before the fix | Now |
|---|---|---|
| η² on a table where every value is 0.7 | returned layer = 4.0 and residual = −4.0. Rounding in the grand mean left a tiny non-zero SS_total, so the "all equal" check (`SS_total == 0`) missed it and the ratios were noise. | `ValueError`, checked on the cell values themselves |
| one concept missing one seed | averaged the seeds it had, so that concept used 2 seeds and the others 3, with no warning | `ValueError: ... do not all have the same seeds; a run is missing` (both `compare` and `eta_squared`) |
| a comparison name containing `\|` | broke the Markdown table by adding a column | the `\|` is escaped |
| η² on a table without a factor column | raw pandas `KeyError` | `ValueError: table is missing columns: layer_rule` |

A regression test covers each fix.

### 4.2 Review against Section 3.8 (round 4, Section 5.4)

The review found one row of Section 3.8 with no function: **"Reporting of seeds: every table reports mean ± standard deviation across seeds in addition to the across-concept statistic."** T13's goal is every analysis of Section 3.8 as a function, so without it T14 to T22 would have computed the seed SD by hand. Added:

- `seed_values` (one across-concept mean per seed) and `seed_spread` (mean and sample SD across seeds);
- `compare` and `concept_mean_ci` attach the spread to their results; `compare` also refuses two settings with different seeds;
- `family` carries the spread into the table, and `format_table` prints it on every row and refuses a row without it.

The choice of the sample SD (`ddof=1`) and of what is averaged per seed is logged in `DECISIONS.md`. Six unit tests cover the addition.

---

## 5. Testing

### 5.1 Round 1: unit tests (in the repository)

`tests/test_stats.py` holds 34 test cases, counting each parametrised case separately (28 from the first version, 6 added in the review).

| Acceptance test | Test | What it checks |
|---|---|---|
| (a) Wilcoxon on a textbook example reproduces the published p-value | `test_wilcoxon_reproduces_textbook_p_value` | Hollander and Wolfe (1973), pp. 29f, Hamilton depression scale, 9 patients. Published T+ = 40, exact one-sided P = 0.0195, so two-sided p = 0.0390625. The same data is the example in R's `wilcox.test` documentation. |
| (b) `method="approx"` is never used | `test_method_approx_is_never_used` | parses every file under `src/` and fails on any `"approx"` string; also checks the config value |
| (c) Holm on (0.01, 0.02, 0.03), α = 0.05 | `test_holm_reproduces_known_adjusted_values` | adjusted values (0.03, 0.04, 0.04), all rejected; the derivation is in a comment |
| (d) η² when only the estimator varies | `test_eta_squared_only_estimator_varies` | estimator η² = 1.0, the other four 0 |
| (e) bootstrap CI contains the sample mean | `test_bootstrap_ci_contains_sample_mean` | 40 values; also checks the mean and n |

Other unit tests: zero differences kept under `pratt`; unpaired and NaN input rejected; `compare` averages seeds and pairs by concept; ambiguous filters, different concepts and missing seeds refused; Holm keeps input order; the bootstrap is reproducible; `concept_mean_ci` from a table; η² components sum to 1 on noisy data; unbalanced tables, equal cells and missing columns refused; the E3 rule at 7 points including both boundaries; the table header, row format, Holm values and `|` escaping; missing or NaN table pieces refused. Added in the review: `compare` refuses settings with different seeds; `seed_spread` gives the mean and sample SD and refuses one seed; `compare` and `concept_mean_ci` report the right spread; a single-seed result has no spread and cannot be tabled; a result from bare vectors cannot be tabled. The table tests now build their rows with `compare` on a metrics table holding the textbook data, so they check the seed column too.

### 5.2 Round 2: edge-case testing (scratch script, not in the repository)

A separate script tried about 50 inputs the unit tests did not cover:
- Wilcoxon with n = 1, all differences zero, all differences equal, empty, 2-D, infinite and integer input, and both scipy paths (exact at n = 40 without ties, asymptotic at n = 60 with ties);
- unknown filter columns and metrics, NaN values, integer `value` columns, a concept with fewer seeds, a setting compared with itself, a filter value of the wrong type;
- Holm with an empty list, p > 1, negative p, NaN, one p-value, p = 0 and p = 1;
- bootstrap with n = 1, all-equal values, empty and NaN input, a statistic without an `axis` argument;
- η² with one level of a factor, all cells equal, only concept / layer / interaction / seed varying, a duplicate row, one concept, a missing column;
- the E3 rule at exactly ±0.02, at p exactly 0.05, with NaN and infinite differences;
- table formatting with tiny p-values, negative effects, a `|` in a name, and an empty table.

That run found the problems in Section 4. Behaviour that was checked and left as it is is listed in Section 6.

### 5.3 Round 3: second, independent check in a clean copy

To make sure the result does not depend on anything in the working folder that would not be committed:

1. Only the files git would commit (tracked plus new, non-ignored) were copied into a fresh folder outside the repository, with no `__pycache__` or caches.
2. Python was pointed at that copy; the script confirmed `probepipe` loaded from it.
3. In that copy:

| Check | Result |
|---|---|
| Full suite, `pytest tests/ -m "not gpu"`, no cache | **89 passed, 11 skipped, 2 failed.** Both failures come from this machine's environment, not T13 (Section 6, item 6). |
| T13 tests on their own, in reverse order | **28 passed** |
| `ruff check src tests scripts` (the CI command) | **All checks passed** |
| `ruff format --check` on the T13 files | formatted (after one `ruff format` run on `tests/test_stats.py`, layout only) |
| Independent check script (10 checks) | **ALL PASS (10/10)** |

The independent script re-derived each acceptance result **by a different method** than the unit tests:
- (a) a second textbook data set, Darwin's *Zea mays* differences from Fisher (1935): p = 0.041259765625, equal to a brute-force count over all 2¹⁵ sign assignments. Also 20 random vectors of 12 against the same brute force: maximum difference 0.
- (b) a plain text search for `approx` in every source file: no hits.
- (c) Holm on 50 random families against a hand-written step-down formula: maximum difference 0.
- (d) η² on a noisy 10 × 2 × 4 table with 3 seeds against an ANOVA built separately from least-squares fits of nested models: maximum difference 2.2e-15. Only-estimator-varies with 4 levels: estimator 1.0, the rest 0.
- (e) the bootstrap CI equals a hand-written resampling with the same generator, exactly; the CI contains the mean on 100 random data sets of sizes 5 to 100.
- The E3 rule on a grid of 5 cases.

### 5.4 Round 4: review against the plan (2026-10-22)

The whole task card, Section 3.8 and the Section 8.2 review checklist were read against the code, and the results were re-derived once more by a separate script (scratch, not in the repository), in the working folder:

| Check | Result |
|---|---|
| Wilcoxon: Hollander and Wolfe, and 15 random vectors of 13, against brute force over all sign flips | identical |
| `method="auto"` at n = 40 | equals `method="exact"` without ties; equals `"asymptotic"` with ties and a zero |
| Holm on 50 random families against a hand-written step-down | identical |
| η² on a noisy 10 × 2 × 4 table, 3 seeds, against nested least-squares fits | max difference 3e-15; sum = 1 |
| Bootstrap against hand resampling with the same generator | identical |
| `compare` on a table against hand-averaged vectors | identical |
| Seed spread against a hand per-seed difference of concept means | identical |
| `pytest tests/test_stats.py` | **34 passed** |
| Full suite, `pytest tests/ -m "not gpu"` | **95 passed, 11 skipped, 2 failed.** The same two environment failures as in Section 5.3 (Section 6, item 6). |
| `ruff check src tests scripts`; `ruff format --check` on the T13 files | all pass |

This review found the gap in Section 4.2 and nothing else that changes a number.

---

## 6. Things to know before the PR

1. **E3 rule gap (logged in `DECISIONS.md`).** Section 3.8 defines only match, trails and inconclusive. A closed-form estimator that **beats** `cvlr` by more than 0.02 with p < 0.05 therefore comes out as "inconclusive". The plan was followed as written; raise it with MB if a fourth label such as "leads" is wanted.
2. **E3 boundary is exact.** A difference of exactly 0.02 is a match, but a difference that is 0.02 only after rounding (for example 0.92 − 0.90 = 0.0200000000000000018 in floating point) is "inconclusive". With seed- and concept-averaged AUROCs, landing exactly on the boundary is very unlikely; no tolerance was added, because that would be a new constant the plan does not give.
3. **Bootstrap seed (logged in `DECISIONS.md`).** The generator is `default_rng(0)`, as Section 3.8 says. Section 3.10's seed-plus-offset rule (`numpy_offsets.bootstrap` = 2000) is not applied, because these intervals are over concepts after averaging seeds, so there is no single run seed.
4. **Wilcoxon with all differences zero.** scipy returns p = 1.0 and prints a `RuntimeWarning` (division by zero in its normal approximation). The result is correct; the warning is left alone. It only appears when two settings give identical values on every concept.
5. **Python version.** The local `.venv` is Python 3.14.6; CI and the README use 3.12. Python 3.12 is not installed on this machine, so the 3.12 run happens first in CI. Nothing in the code is version-specific.
6. **Tests that could not run locally.** None of these involve T13 code; CI installs from the lockfile and runs all of them.
   - `tests/test_imports.py::test_packages_import`: imports `probepipe.extract` (T03), which needs `tqdm` and `h5py`. `tqdm` is not in the local `.venv`. During this work, Windows Application Control on this machine also blocked DLLs from `h5py`, scikit-learn (`murmurhash`) and the `statsmodels.robust` module, but not every time: in the clean-copy run, the h5py and T07 tests passed. T13 uses `statsmodels.stats.multitest`, which was never blocked.
   - `tests/test_data_manifests.py::test_second_build_reproduces_the_payload` (T02): needs `transformers`, which is not in the local `.venv` because the pinned `numpy==1.26.4` has no Python 3.14 wheel.
7. **Section 3.8 vs T14.** Section 3.8 describes the E1 table as 40 × 2 × 3 estimators, while T14 lists four (`mm`, `lw`, `oas`, `cvlr`). `eta_squared` reads the levels from the table, so it serves either.
8. **Tables need at least two seeds.** `format_table` refuses a row without a seed spread, so any table of p-values must come from `compare` on data with two or more seeds. Every experiment uses 3 seeds (E6 uses 10), so this only blocks debug runs with one seed; the test itself still runs on one seed.
9. **Writing tables to files.** Tables contain `±`. On this Windows machine `open(path, "w")` defaults to cp1252, so analysis scripts must pass `encoding="utf-8"` (noted in `docs/STATS.md`).
10. **Config comments (Section 8.2, item 2).** The checklist asks for a comment naming the plan section next to every new constant in `configs/`. `base.yaml` has no comments at all and is rewritten by `scripts/sync_base_config.py`, so `statistics.table_significant_digits` follows the file as it is; the key is listed in `docs/SCHEMAS.md` and explained in `DECISIONS.md`.

---

## 7. Next steps

1. Commit with messages starting `T13:` and push `ta/T13-statistics`.
2. Open the PR into `main` with MB as reviewer, and SA as well because `docs/SCHEMAS.md` is a shared schema file (plan Section 0.3). Paste the Section 1 table and the Section 5.3 results into the description.
3. Tick the 5 acceptance boxes on the task card.
4. When T14's analysis is written, check that it calls only these functions (the second half of "Done when").
