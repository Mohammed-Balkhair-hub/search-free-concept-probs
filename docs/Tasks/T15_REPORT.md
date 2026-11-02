# Task T15 report: E2 threshold rules and the calibration trap

Implemented by: SA (the plan lists "MB runs; TA analyses", reviewer SA; the team moved it to SA) · Reviewer: TA · Branch: `sa/T15-thresholds` (merged into `main`) · Week 9 · Date: 2026-11-02

**Status.**
- **Steps.** Steps 1–4 are done, and step 5 is drafted for TA.
- **Probes.** All 960 E1 probes were reloaded without refitting and rescored. Every one reproduced its stored θ exactly.
- **Outputs.** The E2 metrics, the tables, the trap figure and `docs/analysis/E2.md` are written.
- **Acceptance tests.**
  - **(b) and (c): pass.**
  - **(a): passes for `pct`, the pipeline's rule. It misses for `gauss`** on `mm`, `lw` and `oas`. As the plan requires, the threshold module was checked first. It is correct, and the miss comes from the probe scores not being Normal (§6).
- **Done when.** "`docs/analysis/E2.md` merged": E2.md is written and committed on this branch, and waits for TA's review and the merge.

---

## 1. What the task asked for

| Card item | Where it is done |
|---|---|
| Input: E1 probe files; `configs/experiments/E2.yaml` | `probes/20261029-034653-T14-qwen1.5b-mwe-s11/` (960 files); plan settings in `experiment_plans.E2` of `base.yaml` (E2.yaml only names the experiment, as for E1) |
| Output: metrics with `experiment = E2` | `results/runs/20261102-201931-T15-qwen1.5b-mwe-s11/metrics.parquet`, 25,920 rows (960 probes × 27) |
| Output: `fig_E2_trap.pdf` | `report/figures/draft/fig_E2_trap.pdf` (and `.png`): achieved FPR on test per estimator, θ on thr vs fit, one panel per rule (`gauss`, `pct`), target line at 0.02 |
| Output: `docs/analysis/E2.md` | written (draft for TA), numbers from `results/derived/E2_tables.md` |
| Step 1: load each E1 probe, no refitting | `load_probe`; β is never refitted. Each probe is refused unless its stored θ is reproduced exactly (§3) |
| Step 2: score all splits | `select_parts` (T09) gives the probe's own fit/thr/test rows; scores s = β·x in float64 with the stored float32 β |
| Step 3: θ by every rule on thr; `gauss` and `pct` on fit | 10 specs in `experiment_plans.E2.thresholds`, θ from T06's `all_thresholds` |
| Step 4: evaluate on test | `recall_at_target`, `achieved_fpr`, `thr_negatives` (target FPR); `balanced_acc`, `thr_negatives` (balanced); plus test `auroc` |
| Step 5 (TA): medians, Wilcoxon fit − thr, strength Wilcoxon, balanced-accuracy differences with Holm | `scripts/analyse_E2.py`, using only `probepipe.stats`; drafted in E2.md for TA |
| Fixed: target FPR 0.02; rules of Section 3.6 | `thresholds.target_fpr`; E2 refuses to start if `experiment_plans.E2.target_fpr` or `rules` differ |

## 2. Files

| File | Purpose |
|---|---|
| `configs/base.yaml` | `experiment_plans.E2`: source run and plan, 960 expected probes, the 10 threshold specs, eval split, analysis constants |
| `docs/SCHEMAS.md` | the 14 new keys in the constants list |
| `src/probepipe/experiments/e2.py` | `E2Plan`, `e2_probe_files`, `layer_rules`, `setting_of`, `check_probe`, `evaluate_probe` |
| `scripts/run_e2.py` | the run: every probe, the registry checks, metrics via T07's `MetricsWriter`; fails unless all 960 are reloaded |
| `scripts/analyse_E2.py` | the analysis: tables, tests, figure, acceptance tests |
| `scripts/check_e2_gauss.py` | the threshold-module check that acceptance (a) asks for |
| `tests/experiments/test_e2_run.py` | 8 tests: E2 reproduces T09 exactly; tampered probes refused; NaN pattern |
| `tests/experiments/test_e2_analysis.py` | 5 tests: the analysis on a synthetic table with a built-in trap; (a), (b), (c) flagged |
| `results/derived/E2_tables.md` | every number E2.md quotes (generated) |
| `report/figures/draft/fig_E2_trap.pdf`, `.png` | the trap figure (generated) |
| `docs/analysis/E2.md` | the analysis draft for TA |
| `docs/DECISIONS.md` | 2026-11-02 (Task T15, SA) entry |
| `docs/Tasks/T15_REPORT.md` | this report |

Commits (oldest first):

| Commit | Message |
|---|---|
| `0e90edb` | add the E2 plan settings |
| `a4e8a25` | score the E1 probes under every E2 threshold rule |
| `da0a2df` | add the E2 analysis, the gauss check, and their tests |
| `8460856` | E2 results tables and the trap figure draft |
| `efd6690` | write the E2 analysis draft and log the T15 decisions |
| (this commit) | add task report |

## 3. How it works, and why the numbers can be trusted

For each probe file, `evaluate_probe`:
1. **Checks the metadata.** It must name the source run, `qwen1.5b`/`mwe`, the cache's `model_revision`, the hash of the split manifest of its seed, the Section 3.6 rule order, and θ on `thr` under `target_fpr`.
2. **Selects the rows.** It uses the same rows as E1: T09's `select_parts`, with the first n/2 fit items by `fit_rank`. The fit-row count must equal the probe's `n_train_rows`.
3. **Rescores.** It scores fit, thr and test with the stored β.
4. **Reproduces θ.** The probe's stored θ (all four rules) must be recomputed **exactly**, or the probe is refused.
5. **Sets the E2 thresholds.** It sets θ for the 10 specs and computes the test metrics. A rule with no θ gives NaN.

`run_e2.py` also passes the data registry for the cache, the manifest and the split files.

Evidence:
- **θ reproduction.** **960 of 960 probes reproduced their stored θ** in the full run.
- **Test AUROC.** The rescored test AUROC reproduces all 8 cell means of T14's `results/derived/E1_tables.md`:

  | Cell | Published | Rescored |
  |---|---|---|
  | copied `mm` | 0.7185 | 0.718456 |
  | copied `lw` | 0.9285 | 0.928541 |
  | copied `oas` | 0.9433 | 0.943317 |
  | copied `cvlr` | 0.9611 | 0.961076 |
  | swept `mm` | 0.8288 | 0.828845 |
  | swept `lw` | 0.9677 | 0.967680 |
  | swept `oas` | 0.9766 | 0.976556 |
  | swept `cvlr` | 0.9864 | 0.986444 |

- **Agreement with T09.** On a synthetic repository, every E2 value that T09's runner also computes is identical (`test_e2_reproduces_t09_exactly`, 252 values: 12 probes × 21).

## 4. Results (swept layer; details in E2.md)

| Estimator | `pct`: FPR, θ on thr (median) | `pct`: FPR, θ on fit (median) | Inflation ratio | Wilcoxon fit − thr, p_Holm |
|---|---|---|---|---|
| `mm` | 0.022 | 0.024 | 0.97 | 0.55 (no trap) |
| `lw` | 0.026 | 0.372 | 12.8 | 7.3e-12 |
| `oas` | 0.028 | 0.217 | 7.7 | 1.1e-7 |
| `cvlr` | 0.027 | 0.052 | 2.2 | 1.1e-7 |

- **The trap is large for the shrinkage-LDA probes.** A θ set on fit lets 21–35% of test negatives through instead of 2%.
- **Inflation does not grow monotonically with strength.**
  - `cvlr` inflates more than `mm`: median difference −0.026 for `mm` − `cvlr`, p_Holm 7.1e-8.
  - `lw` inflates far more than `cvlr`: median difference +0.325, p_Holm 7.1e-8.
  - The ordering follows each estimator's in-sample overfit. Median λ is 2.6e-4 for `lw` and 2.3e-3 for `oas`, against 3 for `cvlr`.
- **Certification (`pct`, θ on thr).** Median FPR is 0.022–0.028, near the finite-sample expectation of about 0.0248 at 200 negatives. Out of 40 concepts, 12–16 per estimator miss 0.02 ± 0.01, almost all above.
- **Balanced accuracy.** Across `lw`, `oas` and `cvlr` the rules differ by ≤ 0.002, which is immaterial. For `mm`, `iso` is +0.08 better, because the midpoint rules collapse on weak `mm` seeds.

## 5. Acceptance tests

| Test | Result |
|---|---|
| (a) θ on thr: median achieved FPR within 0.02 ± 0.01 for every estimator | **`pct`: pass** (0.0222, 0.0264, 0.0278, 0.0272). **`gauss`: miss** for `mm` 0.0078, `lw` 0.0333, `oas` 0.0372; `cvlr` 0.0233 passes. Module checked (§6) |
| (b) every E1 probe reloaded (960 files) | **pass**: 960 of 960, each with its θ reproduced; 960 probe blocks of 27 rows in the metrics |
| (c) NaN only for `platt`/`iso` under `target_fpr` | **pass**: 3,840 NaN = 960 × {`platt`, `iso`} × {`recall_at_target`, `achieved_fpr`}, and no others |

## 6. The threshold-module check for acceptance (a)

`python scripts/check_e2_gauss.py`:
1. **Formula.** max |module θ − Section 3.6 θ| = **0** over 200 synthetic score sets. On Gaussian negatives the module achieves **0.0210** FPR on fresh negatives (target 0.02).
2. **Data.** These are the thr negative scores at the swept layer, seed 11, median over 40 concepts:

   | Estimator | Skew | Excess kurtosis | `gauss` FPR on the thr rows themselves |
   |---|---|---|---|
   | `mm` | 0.04 | −0.18 | 0.0175 |
   | `lw` | 0.35 | 1.04 | 0.0300 |
   | `oas` | 0.45 | 1.18 | 0.0300 |
   | `cvlr` | 0.11 | 0.64 | 0.0250 |

**The module is correct. The miss is the Normal assumption failing on skewed, heavy-tailed scores.** It is already present on the rows θ is set on, so it does not come from the test evaluation. `pct`, which makes no distribution assumption, passes. This is a finding of E2, not a defect.

## 7. Test suite and lint

- `ruff check src tests scripts`: `All checks passed!`
- `pytest tests/ -m "not gpu"`: **315 passed, 2 skipped, 2 deselected** (145.8 s).
  - The skips are T03's extractor tests, because `torch` is not installed on this Mac.
  - The deselected tests are GPU-marked.
  - The 13 new tests are in `tests/experiments/` and run in CI, since they use T09's synthetic repository and need no real data.
- `scripts/verify_data.py`: **46 pass, 0 fail, 3 missing.** The missing files are the `qwen0.5b` caches and the `qwen1.5b` MWE prompt-only cache; T15 uses none of them.

## 8. Decisions

These are logged in `docs/DECISIONS.md` under 2026-11-02:
- **All 960 probes.** All 960 probes are rescored, because (b) asks for 960. The analysis uses the swept layer, as the card's inputs say, and the copied layer is a secondary table.
- **Ten threshold specs.** These include `platt`/`iso` under `target_fpr` only to record their NaN for (c).
- **Evaluation and cross-check.** Evaluation is on `test` only, plus test `auroc` as the E1 cross-check.
- **No refit, enforced.** Metadata, row count and exact θ reproduction are checked before a probe is used.
- **(a) by rule.** It is a hard failure for `pct`; a `gauss` miss is reported once the module is checked.
- **Holm families.**
  - The trap: 4 estimators, per rule.
  - Strength: 2 pairs, per rule.
  - Balanced accuracy: 6 rule pairs, per estimator.

## 9. Issues and notes

1. **The E1 probes were not in git.** They are git-ignored, so T15 could only start once MB's `probes/20261029-034653-T14-qwen1.5b-mwe-s11/` was copied over. The download also held two folders T15 ignores: `20261029-034501-T14-…` (8 probes, an aborted start) and `20261028-204645-T09-tinyllama-…`. T14's `results/runs/…` folder was not included. The θ reproduction and the `E1_tables.md` cross-check replace a direct comparison with it.
2. **The local `halud` manifest was stale.** It predated T12's trailing-whitespace fix and failed the registry. It was rebuilt with `build_manifests.py --datasets halud --keep-hashes` and now matches (`525c0c26085ad99b`). E2 does not use it.
3. **Plan wording (for MB).** T15's inputs say "at the swept layer", but (b) counts 960 files, which covers both layers. The card could say "960 files, analysis at the swept layer".
4. **The strength hypothesis.** "Inflation grows with estimator strength" holds for `mm` vs `cvlr`, not for `lw` vs `cvlr`. TA should phrase the H-statement as overfit-driven (E2.md §2).
5. **`gauss` is not a certifying rule here.** The report should say so; `pct` is the pipeline's rule.
6. **Ownership.** The plan names MB (run) and TA (analysis). SA implemented both on agreement; TA reviews E2.md and owns its final paragraph.

7. **The run was regenerated.** The first E2 run's folder, `20261102-192323-T15-qwen1.5b-mwe-s11`, was lost when the local `results/` folder was replaced with MB's copy during T16 (`results/runs/` is git-ignored). E2 was rerun as `20261102-201931-T15-qwen1.5b-mwe-s11`. Again 960 of 960 probes reproduced their θ, and the regenerated `E2_tables.md` is identical to the committed one except for its run-ID line. The figure is unchanged: the PNG is byte-identical, and the PDF differs only in its embedded creation date. So E2 is reproducible from the probes alone.

## 10. How to rerun

```bash
python scripts/verify_data.py                         # cache, manifests and splits match the registry
# E1 probes in probes/20261029-034653-T14-qwen1.5b-mwe-s11/ (960 .safetensors)
python scripts/run_e2.py                              # E2 metrics; prints the run ID (140 s here)
python scripts/analyse_E2.py --run <run_id>           # tables, figure, acceptance tests
python scripts/check_e2_gauss.py                      # the threshold-module check for (a)
pytest tests/experiments                              # 13 tests, no real data needed
```
