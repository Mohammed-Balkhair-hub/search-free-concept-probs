# Task T14 report: E1 factorial with random-label control

**Owner:** MB runs, TA analyses and draws. **Reviewer:** SA. **Branch:** `T14-e1-factorial`, merged to `main`.

**Status:** run and analysis draft done; every acceptance test passes. **Still open:** TA owns `docs/analysis/E1.md` (§7, the paragraph on H1) and the figure. Discussion is at the week-9 sync.

## 1. Result

The run is `20261029-034653-T14-qwen1.5b-mwe-s11` (canonical, git `eae8c5f`). It ran 960 settings in 2 h 01 min on CPU.

Concept-mean test AUROC per cell:

| Layer | `mm` | `lw` | `oas` | `cvlr` |
|---|---|---|---|---|
| Copied (16) | 0.719 | 0.929 | 0.943 | 0.961 |
| Swept (18) | 0.829 | 0.968 | 0.977 | 0.986 |

- **η²:** layer rule 0.054, estimator 0.525, interaction 0.023, concept 0.201, residual 0.198. The sum is 1 to 1e-9.
- **Gap** (`mm` at the copied layer → `cvlr` at the swept layer): 0.268.
  - Changing only the estimator closes 91% of it; changing only the layer closes 41%.
  - These are not additive, because the layer helps `mm` most.
- **Closed form vs `cvlr` at the swept layer:** `oas` trails by a median of 0.0013 (mean 0.0099), `lw` by a median of 0.0065 (mean 0.019). Both are significant after Holm.
- **Selectivity ≈ AUROC − 0.5 in every cell.** All 4,800 shuffled refits lie in [0.369, 0.617].
- **Gates:** 13 concepts are rejected in at least one cell. These rejections come almost entirely from `mm` (12 concepts at the copied layer, 4 at the swept layer). The closed-form estimators and `cvlr` lose 1 concept each, at the copied layer only.

Full numbers are in `results/derived/E1_tables.md`; the draft analysis is in `docs/analysis/E1.md`.

## 2. What the task asked for

| Plan item | Result |
|---|---|
| (1) 960 real-label settings + 5 shuffled refits each, n 1,000, `pct` on `thr`, target FPR | plan `E1` in `base.yaml`; swept layer 18 from `layer_choice.json` (T11) |
| (2) η², 6 estimator pairs at the swept layer and 4 layer comparisons with Holm, selectivity per cell | `scripts/analyse_E1.py`, using only `probepipe.stats` |
| (3) `docs/analysis/E1.md` | draft; TA writes §7 |
| `tab_E1.tex` and `fig_E1_factorial.pdf` drafts | `report/tables/`, `report/figures/draft/` |

## 3. Acceptance tests

| Test | Result |
|---|---|
| (a) 960 real-label settings with every metric; no NaN except where defined | pass. 10 of the 11 metric names are present: `balanced_acc` belongs to the `balanced` objective (E2), not E1's target-FPR objective. The only NaN is `lambda_used` for `mm`, which has no λ. |
| (b) every shuffled `auroc` in [0.35, 0.65] | pass (min 0.369, max 0.617) |
| (c) η² sums to 1 ± 1e-6 | pass |
| (d) analysis reads only result files | pass. `analyse_E1.py` reads `metrics.parquet`, plus `gate.parquet` for the rejection count. It never reads a cache or a probe; `tests/pipeline/test_e1_analysis.py` runs it on synthetic tables alone. |

## 4. Findings for the team

1. **`mm` is seed-sensitive.** Its concept-mean AUROC at the swept layer is 0.920, 0.787 and 0.780 for seeds 11, 22 and 33 (SD 0.08). The other estimators vary by at most 0.002. The mean of `mm` over three seeds is therefore uncertain, and so is its share of the gap.
2. **The mean and median differences disagree.** For closed form vs `cvlr`, a few concepts with large gaps carry the mean. T17 (E3) should report both.
3. **`cvlr` costs about 5 times as much as `oas`:** median 6.7 s against 1.3 s per fit. The plan's budget held (Section 7.4), so no `DECISION` on shuffled repetitions was needed.
4. **T15 can start.** It reuses this run's probe files: `probes/20261029-034653-T14-qwen1.5b-mwe-s11/`.

## 5. Code changes

- `scripts/analyse_E1.py`: the analysis, the table and the figure. It checks (a), (b) and (c) and exits with an error if any fails.
- `tests/pipeline/test_e1_analysis.py`: 3 tests on synthetic metrics, including a missing metric and a planted leak.

| Check | Result |
|---|---|
| `ruff check` | clean |
| `pytest -m "not gpu"` | 312 passed |

## 6. To reproduce

```bash
python scripts/run_pipeline.py --plan E1 --canonical
python scripts/analyse_E1.py --run 20261029-034653-T14-qwen1.5b-mwe-s11
```

## 7. For the team

1. **TA:** finish `docs/analysis/E1.md` §7 and the final figure.
2. **SA:** review the run and the gate rejections (§1, and `E1_tables.md`).
3. **Drive:** the run directory and the probes are not in git. They are `results/runs/20261029-034653-T14-qwen1.5b-mwe-s11/` and `probes/20261029-034653-T14-qwen1.5b-mwe-s11/`; upload them so T15 can run elsewhere.
