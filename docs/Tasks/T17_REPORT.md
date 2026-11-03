# Task T17 report: E3 sample-size sweep and copied-constant baseline

**Owner:** MB runs, TA analyses. **Reviewer:** SA. **Branch:** `T17-e3-nsweep`, merged to `main`.

**Status:** step 1, the runs and the analysis draft are done; every acceptance test passes. **Still open:**
- TA reviews λ = 30 (step 1).
- TA owns `docs/analysis/E3.md` (§7, the paragraph on H2 and H3) and the final figure.

## 1. Result

**Step 1: copied constant.** `cvlr` on `halud`, n = 1,000, seed 11, layer 18, raw scaling.
- Chosen λ = 30 (CV AUROC 0.936), an interior maximum of the 22-value grid.
- Run `20261103-010028-T17-qwen1.5b-halud-s11`; written to `results/derived/lambda_copied.json` and checked by `validate_lambda_copied`.

**Step 2: runs.** All three are canonical.

| Run | Settings | Wall time | Git |
|---|---|---|---|
| `20261103-013400-T17-qwen1.5b-mwe-s11` | 3,000 | 3 h 46 min | `db70eda` |
| `20261103-012407-T17-qwen1.5b-tqa-s11` | 75 | 4 min 41 s | `2531484` |
| `20261103-012900-T17-qwen1.5b-halud-s11` | 60 | 4 min 41 s | `db70eda` |

`db70eda` adds only the analysis script and its test on top of `2531484`, so the pipeline code is the same for all three runs.

**Step 3: analysis.** Closed-form variant `oas` against `cvlr`:

| | `mwe` (40 concepts) | `tqa` | `halud` |
|---|---|---|---|
| Smallest n with a match | **50** (inconclusive at n ≥ 100) | not tested (one concept) | not tested (one concept) |
| Gap `cvlr` − `oas`, n = 50 / 100 | 0.0004 / 0.0059 | 0.049 / 0.047 | 0.027 / 0.035 |
| Gap at the largest n | 0.0099 | 0.068 (n = 818) | 0.078 |
| Copied-constant cost, n = 50 → 1000 | 0.031 → 0.007, significant at every n | −0.020 → −0.001 (none) | not run |
| Fit-time ratio `cvlr` / `oas`, n = 50 → 1000 | 0.72 → 3.3 | 0.90 → 5.1 | 1.03 → 5.8 |
| Achieved test FPR at n = 50 (target 0.02) | 0.024–0.025 | 0.034–0.037 | 0.015–0.016 |

- **The n ≥ 100 classes on `mwe` are inconclusive, not trails.** The gap is 0.006–0.012: inside the 0.02 margin, but significant.
- **Without the 3 short concepts** (issue 9.1.13), the classes are the same.

Full numbers are in `results/derived/E3_tables.md`; the draft analysis is in `docs/analysis/E3.md`; the figure is `report/figures/draft/fig_E3_nsweep.pdf`.

## 2. What the task asked for

| Plan item | Result |
|---|---|
| (1) λ from `cvlr` on `halud`, n 1,000, seed 11, swept layer, raw scaling | `scripts/choose_lambda_copied.py`; `lambda_copied.json` (λ = 30); schema in `docs/SCHEMAS.md` §2.4.8 |
| (2) {`mwe`, `tqa`, `halud`} × n grid × 5 estimators × 3 seeds; `copylr` skipped on `halud`; `tqa` last point 818; short MWE concepts use all fit rows | plans `E3_mwe`, `E3_tqa`, `E3_halud` in `base.yaml`. `Plan` gains `n_grid` and loops over it. 3,135 settings, plus 5 shuffled refits each. |
| (3) match/trail/inconclusive per dataset and n; copied-constant cost with CI; fit seconds; recall at target FPR with achieved FPR | `scripts/analyse_E3.py`, using only `probepipe.stats`. The classification is made on `mwe` only (issue 1). |
| `fig_E3_nsweep.pdf`: AUROC vs n, one panel per dataset, bands | `report/figures/draft/`. 95% CI over concepts on `mwe`; ± SD over seeds on `tqa` and `halud`. |
| `docs/analysis/E3.md` | draft; TA writes §7 |

## 3. Acceptance tests

| Test | Result |
|---|---|
| (a) `lambda_copied.json` exists and every `copylr` row's `lambda` column refers to it | pass |
| (b) nested training sets: the n = 50 fit items are a subset of the n = 100 items, and so on, for every seed | pass. Checked from the split manifests by `fit_rank`, and on the synthetic repository in `tests/pipeline/test_e3_plans.py`. |
| (c) setting count = (40 + 1 + 1) × 5 × 5 × 3, minus `copylr` on `halud`, with `tqa` relabelled; no missing settings | pass: 3,000 + 75 + 60 = 3,135 |
| (d) `copylr` λ equals the file's value in every row | pass (30.0) |

`analyse_E3.py` checks all four and exits with an error if any fails.

## 4. Findings for the team

1. **Issue: the match rule cannot be applied to `tqa` and `halud`.**
   - Section 3.8 is a Wilcoxon test over concepts, and these two datasets have one concept each.
   - Following the plan unchanged, they are reported as mean ± SD over 3 seeds, with no class.
   - On both, `oas` is below `cvlr` at every n and in every seed, by 0.03–0.08. So "trails" is likely, but it is not tested.
   - The team should decide how H2 treats them (for example, a test over items, or more seeds). This needs a `DECISION`; nothing has been changed.
2. **Whether the closed form matches `cvlr` depends on the dataset.** On `mwe`, the gap stays at or below 0.012. On `halud`, it grows with n, from 0.027 to 0.078. At target FPR on `halud`, `oas` recall is 0.19 against 0.54 for `cvlr`.
3. **The closed-form advantage is at small n.** At n ≤ 100, `cvlr` is not slower than `oas` (`oas` costs about 1 s at any n with D = 1536). At n = 1,000, it is 3–6 times slower.
4. **The copied λ is cheap.**
   - It costs under 0.01 AUROC on `mwe` from n = 250, and nothing on `tqa`.
   - Its fit is 7–40 times faster than `oas` or `cvlr`.
   - Its worst point is n = 50 on `mwe` (−0.031).
5. **`mm` is seed-sensitive again.** On `mwe` at n = 1,000, its concept means are 0.920, 0.786 and 0.780 (same pattern as T14).
6. **Gates on `mwe` reject 55 settings (signal) and 28 (random label).** Most are `mm`. The others are `copylr` 7, `cvlr` 2 and `oas` 1. Shuffled AUROC lies in [0.366, 0.642].

## 5. Code changes

- `src/probepipe/schemas/lambda_copied.py` and `scripts/choose_lambda_copied.py`: step 1 and its validator.
  - The validator checks the source values against `directions.copylr`, checks the λ table, and checks that the best λ (ties go to the larger λ) is the chosen one.
- `src/probepipe/pipeline/settings.py`: `Plan.n_grid` and `Plan.n_targets()`.
  - `check` refuses a plan with both `n_grid` and `n_train`, and refuses repeated values.
- `configs/base.yaml` and `docs/SCHEMAS.md`: the plans `E3_mwe`, `E3_tqa` and `E3_halud`, and the `lambda_copied.json` table.
- `scripts/analyse_E3.py`: the analysis, the tables and the figure.
- Tests (all new):
  - `tests/test_lambda_copied.py`
  - `tests/pipeline/test_e3_plans.py`
  - `tests/experiments/test_e3_analysis.py`

| Check | Result |
|---|---|
| `ruff check` | clean |
| `pytest -m "not gpu"` | 353 passed |

## 6. To reproduce

```bash
python scripts/choose_lambda_copied.py
python scripts/run_pipeline.py --plan E3_tqa --canonical
python scripts/run_pipeline.py --plan E3_halud --canonical
python scripts/run_pipeline.py --plan E3_mwe --canonical
python scripts/analyse_E3.py --run 20261103-013400-T17-qwen1.5b-mwe-s11 --run 20261103-012407-T17-qwen1.5b-tqa-s11 --run 20261103-012900-T17-qwen1.5b-halud-s11
```

## 7. For the team

1. **TA:** review λ = 30 (`lambda_copied.json`). Then finish `docs/analysis/E3.md` §7 and the final figure.
2. **Team:** issue 1, how H2 treats the single-concept datasets.
3. **SA:** review the runs and the gate rejections (`E3_tables.md`).
4. **Drive:** the run directories and probes are not in git. Upload `results/runs/<id>/` and `probes/<id>/` for the three canonical runs (`…013400…mwe`, `…012407…tqa`, `…012900…halud`) and the step 1 run `…010028…halud`. Do not upload the non-canonical trial `20261103-011533-T17-qwen1.5b-mwe-s11`.
