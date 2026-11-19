# Task T21 report: E4 model sizes

**Owner:** MB runs, TA analyses. **Reviewer:** SA. **Branch:** `T21-e4-model-sizes`, merged to `main`.

**Status:** runs and the analysis draft are done; every acceptance test passes. **Still open:** TA owns `docs/analysis/E4.md` and the final figure (step 2).

## 1. Result

| | `qwen0.5b` | `qwen1.5b` (E1) | `qwen7b` |
|---|---|---|---|
| η² estimator / layer rule | 0.623 / 0.004 | 0.525 / 0.054 | 0.411 / 0.005 |
| Gap `mm` copied → `cvlr` swept | 0.263 | 0.268 | 0.146 |
| Fraction closed by estimator / layer alone | 95% / 12% | 91% / 41% | 98% / 24% |
| `oas` − `cvlr`, swept layer (mean / median) | −0.012 / −0.002 | −0.010 / −0.001 | −0.009 / −0.001 |
| Match class (Section 3.8) | inconclusive | inconclusive | inconclusive |
| Copied-layer loss, `oas` / `mm` | 0.011 / 0.032 | 0.033 / 0.110 | 0.005 / 0.035 |

- **H1 holds at every size:** the estimator closes 91–98% of the gap; the layer explains little.
- **H2:** `oas` is within the 0.02 margin of `cvlr` at every size but significantly below it ("inconclusive" under the Section 3.8 rule). The proposal's success criterion (within 0.02 at n = 1,000) is met at all three sizes.
- **H3 (layer):** the copied layer costs every estimator, `mm` most; the cost is largest on `qwen1.5b`, matching E5.
- **Gates** reject almost only `mm`; none of `lw`, `oas`, `cvlr` at the swept layer on any model. Shuffled-label AUROC is 0.50 everywhere.

Details: `docs/analysis/E4.md`; numbers: `results/derived/E4_tables.md`.

## 2. What the task asked for

| Plan item | Result |
|---|---|
| (1) E1 setting list on `qwen0.5b` and `qwen7b`; shuffled repetitions 5 / 2 | plans `E4_qwen0.5b`, `E4_qwen7b` in `configs/base.yaml` |
| (2) η², gap, match/trail, copied-layer loss per model | `scripts/analyse_E4.py` → `E4_tables.md`; draft in `docs/analysis/E4.md` |
| `qwen1.5b` rows referenced, not recomputed | read from E1's run `20261029-034653-T14-qwen1.5b-mwe-s11` (`experiment_plans.E2.source_run`) |
| `fig_E4_scale.pdf` (η² per model; AUROC per estimator per model) | `report/figures/draft/fig_E4_scale.pdf` (and `.png`) |

## 3. Runs

Both canonical runs started from a clean tree at commit `fba4dcc` (the plans commit), on CPU, in parallel (OpenBLAS uses at most 2 threads per process; speed only).

| Run | Plan | Settings | Wall time |
|---|---|---|---|
| `20261119-041831-T21-qwen0.5b-mwe-s11` | `E4_qwen0.5b` | 960 (+ 4,800 shuffled) | 1 h 15 min |
| `20261119-041828-T21-qwen7b-mwe-s11` | `E4_qwen7b` | 960 (+ 1,920 shuffled) | 6 h 43 min |

`20261119-041509-T21-qwen7b-mwe-s11` is a 4-setting timing trial. It is **not** canonical; do not use it.

## 4. Acceptance tests

| Test | How | Result |
|---|---|---|
| (a) same 960 real-label settings per model | E1's `check_settings` on each run, plus shuffled repetitions = plan value on all 960 | pass |
| (b) shuffled AUROCs in [0.35, 0.65] | E1's `check_leaks` | pass (0.368–0.619) |
| (c) `qwen7b` layer equals `layer_choice.json` | `check_layers`: swept = file, copied = round(0.57 L), on all three models | pass |

## 5. Files changed

| File | Change |
|---|---|
| `configs/base.yaml`, `docs/SCHEMAS.md` | plans `E4_qwen0.5b`, `E4_qwen7b` |
| `scripts/analyse_E4.py` | new: analysis and acceptance tests (reuses `analyse_E1.py`) |
| `results/derived/E4_tables.md`, `report/figures/draft/fig_E4_scale.*` | generated |
| `docs/analysis/E4.md` | analysis draft for TA |
| `docs/DECISIONS.md` | T21 entry |

No source module changed.

## 6. Drive

Run directories are not in git. Upload `results/runs/<id>/` for the two canonical runs above.
