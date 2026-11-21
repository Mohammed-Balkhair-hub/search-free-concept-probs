# Task T22 report: E6 cross-dataset transfer

**Card:** MB runs, TA analyses, SA reviews. **Implemented and run by:** SA. **Branch:** `sa/T22-e6-transfer`. **Date:** 2026-11-21.

**Status.** Code, tests, the run, the tables, the figure and the analysis draft are done. Acceptance tests (a) and (b) pass. Test (c) misses on 2 of 96 values by at most 1.7e-5, because E3 and E6 ran on different machines.

**Still open:**
- MB reruns `python scripts/run_e6.py --canonical` on the E3 workstation, where test (c) should pass exactly. The analysis is then regenerated from his run with `python scripts/analyse_E6.py --run <run_id>`.
- TA owns `docs/analysis/E6.md` (step 3) and the final figure.

## 1. Result

Run `20261121-141712-T22-qwen1.5b-tqa-s11`: 80 probes (2 pairs × 4 estimators × 10 seeds), 640 metrics rows, 3 min 17 s on CPU.

| Pair | Transferred test AUROC (in-distribution) | Smallest loss | Achieved FPR on the target (target 0.02) |
|---|---|---|---|
| `tqa` → `halud` | 0.51–0.56 (0.82–0.93) | `mm` 0.267 | 0.002–0.048 |
| `halud` → `tqa` | 0.53–0.68 (0.79–0.92) | `oas` 0.181 | 0.026–0.302 |

- **Transfer fails from TruthfulQA to HaluEval-D.** The probes fall to near chance.
- **It partly survives the other way.** The whitened and tuned estimators keep 0.65–0.68.
- **The best in-distribution estimator (`cvlr`) loses the most on `tqa` → `halud`.**
- **A threshold set on the source misses the target FPR by up to 15 times** (`cvlr`, `halud` → `tqa`: 0.30).
- **No estimator degrades least on both pairs.** 11 of the 12 Holm-corrected comparisons of losses are significant.

Details are in `docs/analysis/E6.md` and `results/derived/E6_tables.md`.

## 2. What the task asked for

| Card item | Where it is done |
|---|---|
| Step 1: pairs; the MWE concept chosen by name before any E6 run | No MWE concept name indicates truthfulness or honesty, so MWE is excluded. Recorded in `docs/DECISIONS.md` (2026-11-21) and plan issue 9.1.17, in commit `7c29588` (recorded as `7c69f9c` in the run metadata, before the branch history was rewritten), before the run. |
| Step 2: fit on the source fit split (n = 1,000; 818 for `tqa`), θ `pct` / target FPR on the source `thr`, evaluate on the target test split and the source test split | `probepipe.experiments.e6.evaluate_pair`; `scripts/run_e6.py` |
| Step 3: loss per estimator with a CI over seeds; achieved FPR on the target; Wilcoxon over seeds, Holm | `scripts/analyse_E6.py` (draft for TA) |
| Outputs: metrics with `experiment = E6` and `fit_dataset` ≠ `dataset` | `results/runs/20261121-141712-…/metrics.parquet` (schema-validated) |
| Output: `fig_E6_transfer.pdf` | `report/figures/draft/fig_E6_transfer.pdf` (`.png`): AUROC and achieved FPR, in-distribution vs transferred, per estimator |
| Output: `docs/analysis/E6.md` | draft |

## 3. Files

| File | Purpose |
|---|---|
| `configs/base.yaml`, `docs/SCHEMAS.md` | `experiment_plans.E6`: pairs, estimators, layer rule, n per source, threshold, evaluation split, metrics, E3 reference runs and seeds, tolerance |
| `src/probepipe/experiments/e6.py` | `E6Plan`, `evaluate_pair`, `require_certifiable`, `check_reference`. It reuses T09's `select_parts`, `fit_direction` and stored β, and the T06 thresholds. |
| `scripts/run_e6.py` | The run. It checks (a), writes the E3 comparison (`e3_reference_check.csv`) and fails on (c). |
| `scripts/analyse_E6.py` | Tables, figure, acceptance report |
| `tests/experiments/test_e6_run.py` | 6 tests on the synthetic repository (listed below) |
| `docs/DECISIONS.md`, `docs/IMPLEMENTATION_PLAN.md` (9.1.17), `docs/analysis/E6.md` | decisions, Section 9 record, analysis draft |

The 6 tests check that:
- the rows are in-distribution or transferred;
- the in-distribution rows equal T09's runner;
- the transferred rows use the source θ;
- the E3 check passes on identical values and refuses a 1e-4 change;
- the 150-negative rule holds;
- the real plan's pairs are right and the MWE exclusion is enforced.

## 4. Acceptance tests

| Test | Result |
|---|---|
| (a) `fit_dataset` ≠ `dataset` in every transferred row; source `thr` negatives ≥ 150 | **pass**: only the two planned pairs. Negatives are 163 (`tqa`) and 2,000 (`halud`), checked for every probe before fitting. |
| (b) ten seeds per setting | **pass** |
| (c) in-distribution rows equal E3's n = 1,000 (818) values for seeds 11, 22 and 33 within 1e-6 | **miss on 2 of 96 values.** `halud` `cvlr` test AUROC: seed 11 is 0.920504 against 0.920487 (difference 1.7e-5); seed 22 differs by 5.1e-6. |

On test (c):
- **The other 94 values are identical:** every `mm`, `lw` and `oas` value, `cvlr` on `tqa`, and `cvlr`'s recall, FPR and λ on `halud`.
- **Refitting the seed-11 probe twice on SA's machine gives 0.920504 both times.**
- **The cause is the machine.** E3 ran on MB's Windows workstation with the same pinned versions (numpy 1.26.4, scikit-learn 1.9.1, scipy 1.17.1) and chose the same λ. The final L-BFGS refit (tolerance 1e-4) ends at slightly different weights under a different CPU math library.
- **The tolerance is not changed.** MB's rerun on the E3 machine settles the test, as agreed with SA.

## 5. Test suite and lint

- `ruff check src tests scripts`: all checks passed.
- `pytest tests/ -m "not gpu"`: **349 passed, 2 skipped, 2 deselected** (192.6 s); the 2 skips are T03's extractor tests (no `torch` on this Mac).

## 6. Decisions (`docs/DECISIONS.md`, 2026-11-21, T22)

1. MWE is excluded (the name rule finds no concept).
2. n = 818 for `tqa` (the card's 816 comes from an older plan copy).
3. The swept layer 18 is used, as in E3.
4. E6 has its own module, because the T09 runner refuses `fit_dataset` ≠ `dataset`. No gates run in E6.
5. The rows layout: the source test split and the target test split, each with `auroc` plus `pct` recall, FPR and thr negatives.
6. SA ran T22 instead of MB.

## 7. Issues and notes

1. **Test (c) and the machine.** See §4. MB's rerun is the remaining step, and the analysis then switches to his run ID.
2. **Loss and transferred AUROC answer different questions.** On `tqa` → `halud`, `mm` has the smallest loss only because it starts lowest. The analysis therefore reports both.
3. **The CIs are over seeds.** The seeds re-split the same items, so the CIs show split variability, not dataset variability. There are two datasets with one concept each, so there is no test across datasets.

## 8. How to rerun

```bash
python scripts/verify_data.py                     # the tqa and halud caches and the 10-seed splits pass the registry
# E3 runs 20261103-012407-…-tqa-s11 and 20261103-012900-…-halud-s11 in results/runs/
python scripts/run_e6.py --canonical              # about 3–4 min on CPU
python scripts/analyse_E6.py --run <run_id>
pytest tests/experiments/test_e6_run.py
```
