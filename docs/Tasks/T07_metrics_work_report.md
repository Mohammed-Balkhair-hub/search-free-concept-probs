# T07 Metrics Module — Work and Testing Report

**Task:** T07 Metrics module (owner TA, reviewer MB, weeks 6–7, depends on T01)
**Branch:** `T07` (first named `ta/T07-metrics`; based on `main` at `94ffbac`, with `main` at `ca70392` (T02) merged in)
**Date:** 2026-10-10 (updated 2026-10-12)
**Status:** Every step and acceptance test is done, and all tests pass. Committed as `56ec6e3`; `main` merged in as `c9d2038`; pushed to `origin/T07`. The PR is not open yet.

This report is committed on the branch so reviewers can see how the work was checked.

---

## 1. What the task asked for

> **Goal.** Every metric of Section 3.7, computed one way, with the long-format writer of Section 2.4.5.

| Card item | Where it is done |
|---|---|
| Step 1: `auroc` via `roc_auc_score`; `roc_curve` helper with `drop_intermediate=False` | `src/probepipe/metrics/core.py` |
| Step 2: `recall_at_target`, `achieved_fpr`, `balanced_acc`, `thr_negatives` with strict `>` | `src/probepipe/metrics/core.py` |
| Step 3: `selectivity` and `auroc_shuffled` (median of shuffled AUROCs) | `src/probepipe/metrics/core.py` |
| Step 4: writer that takes setting and metric dictionaries, appends to `metrics.parquet`, validates on close | `src/probepipe/metrics/writer.py` (`MetricsWriter`) |
| Fixed parameter: strict `>` | `_rate_above` uses `scores > theta` |
| Fixed parameter: median for shuffled repetitions | `auroc_shuffled` uses `np.median` |
| Fixed parameter: 6 significant digits on export | `export_csv` reads `metrics.export_significant_digits: 6` from `configs/base.yaml` |
| Outputs: `src/probepipe/metrics/`, the writer, unit tests | `core.py`, `writer.py`, `__init__.py`, `tests/test_metrics.py`, `tests/test_metrics_writer.py` |
| Done when: tests pass and T04 can use `auroc` | 47/47 tests pass; T04 use checked directly (Section 5.3) |

---

## 2. Scope check: only T07 was done

Every changed file:

| File | Change | Why it is in T07 |
|---|---|---|
| `src/probepipe/metrics/core.py` | new | T07 output (Steps 1–3) |
| `src/probepipe/metrics/writer.py` | new | T07 output (Step 4, plus the 6-digit export) |
| `src/probepipe/metrics/__init__.py` | placeholder replaced with exports | T07 output |
| `tests/test_metrics.py` | new | T07 output (unit tests) |
| `tests/test_metrics_writer.py` | new | T07 output (unit tests) |
| `configs/base.yaml` | +1 line: `metrics.export_significant_digits: 6` | Needed for the "6 significant digits" fixed parameter. `6` is not on the allow-list for numbers in code (`tests/test_literals.py` allows only 0, 1, 2, 0.5, −1), so the value must live in the config (plan Section 8.2, item 2). |
| `docs/SCHEMAS.md` | +1 line listing that key | Needed because `tests/test_config.py::test_constants_match_schemas` fails if a config key is missing from `SCHEMAS.md` (plan Section 8.2, item 10). |
| `pyproject.toml` | +2 dependencies: `scikit-learn==1.9.1`, `scipy==1.17.1` | Needed because Step 1 requires `roc_auc_score`. Both versions are already in `env/requirements.lock.txt`, so this is not a new package (Section 8.2, item 3). |
| `env/requirements-local.txt` | same two lines | Keeps the local install (README) in line with `pyproject.toml`; same versions as the lockfile. |
| `docs/T07_metrics_work_report.md` | new | This report. |

Not touched: no other source package, no data, no scripts, no plan text, no other task's files.

---

## 3. What was built

### 3.1 `core.py`: the Section 3.7 metrics, computed in one place

Shared rules: labels must be 0 or 1, and scores are cast to float64 (Section 3.10). A row counts as positive only when **score > θ**, so a row exactly at θ counts as negative. A NaN θ (a threshold rule that is undefined for the objective, Section 3.6) gives a NaN metric, not an error.

| Function | Definition |
|---|---|
| `auroc(labels, scores)` | `roc_auc_score`; equals P(s_p > s_n) + ½ P(s_p = s_n) |
| `roc_curve(labels, scores)` | `(fpr, tpr, thresholds)` with `drop_intermediate=False`; length = distinct scores + 1 |
| `recall_at_target(labels, scores, theta)` | share of positives with score > θ |
| `achieved_fpr(labels, scores, theta)` | share of negatives with score > θ |
| `balanced_acc(labels, scores, theta)` | ½ (recall + specificity) at θ |
| `thr_negatives(labels)` | number of negatives in the split θ was set on |
| `is_certifiable(n_neg, minimum)` | `n_neg >= minimum`; the caller passes `splits.certifiable_thr_negatives` (150) |
| `auroc_shuffled(shuffled_aurocs)` | median of the shuffled-label AUROCs |
| `selectivity(real_auroc, shuffled_aurocs)` | real AUROC − median shuffled AUROC |

Input checks: inputs must be 1-D and the same length, labels must be 0 or 1, and scores must be finite. Where a metric needs both classes, both must be present. The function raises `ValueError` with a clear message otherwise.

`surface_auroc`, `lambda_used`, `fit_seconds` and `n_train_rows` have no functions of their own. They are values that later tasks produce (`surface_auroc` is just `auroc` on the surface-feature classifier). The writer accepts all eleven Section 3.7 names.

### 3.2 `writer.py`: the long-format writer (Section 2.4.5)

- `MetricsWriter(path)` is used as a context manager. `add(setting, metrics)` adds one row per metric; every row shares the setting columns.
- **Checks when a row is added** (raise `SchemaError`):
  - a missing or extra setting column;
  - a metric name not in the Section 3.7 list;
  - a value that the dtype cast would change silently. Integer columns must be whole numbers that fit their type (`layer` int16; `n_train`, `seed`, `n_pos_eval`, `n_neg_eval` int32). `lambda` and metric values must be real numbers. Text columns must be strings.
- **On close:** the writer combines the existing file (if any) with the new rows and writes them to `metrics.partial.parquet`. It runs `validate_metrics` on that partial file and only then moves it into place with `os.replace`. A file that fails the schema never replaces a good one.
- If the `with` block raises, nothing is written, and a later `close()` raises `RuntimeError` instead of pretending it succeeded.
- `export_csv(frame, path)` writes the 2.4.5 columns in order as UTF-8 with LF line endings and 6 significant digits (Section 2.4.7).

---

## 4. Problems found during testing and fixed

Edge-case testing (round 2, Section 5.2) found that the first version of the writer **silently changed bad values instead of rejecting them**. The rows then still passed the 2.4.5 validator, so wrong numbers could have entered the results:

| Input | Written before the fix | Now |
|---|---|---|
| `layer=16.7` | `16` (truncated) | `SchemaError` |
| `layer=40000` | `-25536` (int16 overflow) | `SchemaError` |
| `seed="11"` | `11` (string turned into a number) | `SchemaError` |
| `concept=None` | null in a text column | `SchemaError` |
| metric value `"0.9"` | `0.9` | `SchemaError` |
| `n_train=NaN` | pandas `IntCastingNaNError` | `SchemaError` |
| `close()` after an aborted `with` block | returned the path though no file was written | `RuntimeError` |
| `thr_negatives` given a 2-D array | counted it anyway | `ValueError` |

NumPy numbers (`np.int64(16)`, `np.float64(0.9)`) are still accepted, since that is what the fitting code will pass. A regression test covers each fix.

---

## 5. Testing

### 5.1 Round 1: unit tests (in the repository)

`tests/test_metrics.py` and `tests/test_metrics_writer.py` hold 29 test cases, counting each parametrised case separately.

| Acceptance test | Test | What it checks |
|---|---|---|
| (a) Hand-computed AUROC on 6 rows with one tie | `test_auroc_matches_hand_count_with_one_tie` | Scores `[0.9, 0.6, 0.4 \| 0.6, 0.3, 0.1]`. The 9 pairs are counted in a comment: 7.5 / 9 = 5/6. |
| (b) Value exactly at θ counts as negative | `test_value_at_theta_counts_as_negative` | Both `achieved_fpr` and `recall_at_target` with a negative and a positive sitting on θ |
| (c) Writer output passes the validator; unknown metric rejected | `test_writer_output_passes_validator`, `test_unknown_metric_name_is_rejected` | Also: missing or extra setting columns, appending a second batch, duplicate (setting, metric) rows, a failing file not written, no write when the block raises |
| (d) `roc_curve` length = distinct scores + 1 | `test_roc_curve_keeps_every_operating_point` | Also checks the first point is (0, 0) at +∞ and the last is (1, 1) |

Other unit tests: AUROC extremes (1.0 and 0.5 when all scores are tied); input rejection; `balanced_acc`; NaN θ gives NaN; `thr_negatives` and `is_certifiable` at exactly 150 and 149; shuffled median and selectivity; 6-digit CSV export with LF endings; AUROC against a brute-force pair count on 500 random rows with many ties; the type checks from Section 4; NumPy numbers accepted.

### 5.2 Round 2: edge-case testing (scratch script, not in the repository)

A separate script tried inputs the unit tests did not cover:
- floats, strings, `None`, NaN, overflowing integers and booleans in every column type;
- a writer closed with no rows;
- duplicate rows inside one writer;
- NaN, very small and very large values in the CSV export;
- boolean labels;
- θ = ±∞ and θ = `None`;
- empty and 2-D label arrays;
- `roc_curve` with every score tied;
- AUROC against a brute-force count on 1,000 random rows (difference 0.0).

That run found the issues in Section 4. After the fixes, every bad input is rejected with `SchemaError`.

### 5.3 Round 3: second, independent check in a clean copy

To make sure the result does not depend on anything in the working folder that would not be committed:

1. Only the files git would commit (tracked plus new, non-ignored) were copied into a fresh folder outside the repository, with no `__pycache__`, `.pytest_cache`, data or caches.
2. Python was pointed at that copy; the script confirmed `probepipe` loaded from it.
3. In that copy:

| Check | Result |
|---|---|
| Full suite, `pytest tests/ -m "not gpu"`, no cache | **47 passed** |
| T07 test files on their own, in reverse order | **29 passed** |
| `ruff check src tests scripts` (the CI command) | **All checks passed** |
| `ruff format --check` on the T07 files | already formatted |
| Independent check script (16 checks) | **ALL PASS** |

The independent script re-derived each acceptance test **from scratch with different data** than the unit tests:
- (a) a new 6-row example with one tie, counted pair by pair;
- (b) θ-boundary behaviour for `achieved_fpr`, `recall_at_target` and `balanced_acc`;
- (c) unknown metric rejected;
- (d) `roc_curve` length for four tie patterns (no ties, all tied, two pairs tied, one tie);
- median with an even number of repetitions; selectivity; CSV export header order, LF endings and 6-digit values.

**"T04 can use `auroc`"** was checked directly:
- An S0-style prompt-only case (both rows of every item have the same score) gives AUROC exactly 0.5, which is what T04's acceptance test (e) expects.
- An `experiment = S0` row (`threshold_rule = none`, `objective = none`, `estimator = mm`, `lambda = NaN`, `eval_split = thr`) is written through `MetricsWriter` and passes `validate_metrics`.

---

## 6. Things to know before the PR

1. **Merge conflict with T02 (resolved).** T02 was merged into `main` first (`ca70392`) and also appended lines to `env/requirements-local.txt` and to the `dependencies` list in `pyproject.toml`. `main` was merged into `T07` in `c9d2038`, keeping both sets of lines (T02's first, then T07's). `configs/base.yaml` and `docs/SCHEMAS.md` merged cleanly, and `metrics.export_significant_digits` is still in both. After the merge, `ruff check src tests scripts` passes, and `pytest tests/ -m "not gpu"` gives 60 passed and 9 skipped. Three tests could not run locally; see item 7.
2. **Python version.** The local `.venv` is Python 3.14.6; CI (`windows-latest`) and the README use 3.12. Python 3.12 is not installed on this machine, so the 3.12 run happens first in CI. Nothing in the code is version-specific.
3. **Writer with no rows.** Closing a writer that never had rows added still creates an empty but valid `metrics.parquet`. That is harmless; it is left as is.
4. **Private import.** `writer.py` imports `_COLUMNS` from `probepipe/schemas/metrics.py` so the column list exists in one place only. It works; making it public would be cleaner, but that file belongs to T01, so it was not changed.
5. **Plan typo (not changed).** The glossary in `IMPLEMENTATION_PLAN.md` says the 150-negative rule is in "Section 3.2"; it is actually in Section 3.4. The code's docstring cites 3.4.
6. **Formatting in T01 files (not changed).** `ruff format --check` flags `src/probepipe/logging/run.py` and `src/probepipe/schemas/splits.py`. Both are T01 files, and CI does not run the format check.
7. **Tests that could not run locally after the merge.** None of these involve T07 code; CI installs from the lockfile and runs all of them.
   - `tests/test_hdf5.py` (2 tests): Windows Application Control on this machine now blocks an h5py DLL (`h5z`). It passed on 2026-10-10.
   - `tests/test_data_manifests.py::test_second_build_reproduces_the_payload` (T02): needs `transformers`, which is not installed in the local `.venv`. Installing the T02 packages from `env/requirements-local.txt` failed because the pinned `numpy==1.26.4` has no Python 3.14 wheel, and Application Control blocked the source build. The `.venv` currently has numpy 2.5.3.

---

## 7. Next steps

1. ~~Commit with messages starting `T07:`~~ Done (`56ec6e3`, `c9d2038`).
2. ~~Push~~ Done (`origin/T07`). Open the PR into `main` with MB as reviewer, and SA as well because `docs/SCHEMAS.md` is a shared schema file (plan Section 0.3). Paste the Section 1 table and the Section 5.3 results into the description.
3. Tick the 4 acceptance boxes on the task card.
4. Before T03 work, fix the local environment (item 7): unblock h5py, and install a Python version that matches the lockfile.
