# Task T20 report: E5 layer sweeps across datasets and models

**Owner:** MB runs, TA analyses. **Reviewer:** SA. **Branch:** `T20-layer-sweeps`, merged to `main`.

**Status:** runs, `layer_choice.json` and the analysis draft are done; every acceptance test passes. **Still open:** TA owns `docs/analysis/E5.md` and the final figure (step 4).

## 1. Result

| | Best layer / L | Relative depth |
|---|---|---|
| `qwen1.5b` on `mwe` / `tqa` / `halud` | 18 / 16 / 16 of 28 | 0.64 / 0.57 / 0.57 |
| `qwen0.5b` / `qwen1.5b` / `qwen7b` / `llama8b` (`mwe` held-out) | 16/24, 18/28, **18/28**, **12/32** | 0.67, 0.64, 0.64, 0.375 |

- **Dataset vs model.** The best relative depth spreads by 0.07 across datasets and by 0.29 across models. The model spread comes from Llama alone: the three Qwen sizes spread by 0.02.
- **Middle layer.** Using the middle layer instead of the best loses 0.02–0.06 AUROC on Qwen (0.058 on `mwe`, 40 concepts) and nothing on Llama.
- **Copied layer.** The copied layer (0.57 L) loses 0.036 on `mwe` and 0 on `tqa` and `halud`.
- **One layer per model is enough.** On `qwen1.5b`:
  - the swept layer 18 costs 0.005 ± 0.027 on `tqa` and −0.001 ± 0.003 on `halud`;
  - across the 40 MWE concepts, a per-concept layer would gain 0.0014 [−0.0003, 0.0033] on average;
  - 31 of 40 concepts are within 0.005 of their own best at layer 18.
- **For T21.** The `qwen7b` swept layer is **18** (copied 16, near tie, variant `oas`).

Details: `docs/analysis/E5.md`; numbers: `results/derived/E5_tables.md`.

## 2. What the task asked for

| Plan item | Result |
|---|---|
| (1) T11 sweep for each model that lacks it; extend `layer_choice.json` | `S1_qwen7b`, `S1_llama8b`; `choose_layer.py` adds both entries; `check_layer_choice.py` passes for all four models |
| (2) dataset axis: per-concept and per-dataset best layer on `thr`, relative depth | plans `E5_mwe` (40 concepts), `E5_tqa`, `E5_halud`; T11's held-out sweep reused |
| (3) model axis: best relative depth per model | the four S1 runs named in `layer_choice.json` |
| (4) spreads, middle-layer loss, copied-layer loss, per-concept agreement | `scripts/analyse_E5.py` → `E5_tables.md`; draft in `docs/analysis/E5.md` |
| `fig_E5_layers.pdf` (two panels) | `report/figures/draft/fig_E5_layers.pdf` (and `.png`) |

## 3. Runs

All five are canonical and started from a clean tree at commit `66323c0` (the plans commit), on CPU. They ran in parallel because this OpenBLAS build uses at most 2 threads per process; that changes speed only.

| Run | Plan | Settings | Wall time |
|---|---|---|---|
| `20261115-225455-T20-qwen7b-mwe-s11` | `S1_qwen7b` | 1,512 | 4 h 48 min |
| `20261115-225451-T20-llama8b-mwe-s11` | `S1_llama8b` | 1,728 | 7 h 47 min |
| `20261115-231509-T20-qwen1.5b-mwe-s11` | `E5_mwe` | 10,080 | 4 h 11 min |
| `20261115-225501-T20-qwen1.5b-tqa-s11` | `E5_tqa` | 252 | 5 min |
| `20261115-230123-T20-qwen1.5b-halud-s11` | `E5_halud` | 252 | 14 min |

`20261115-224726-T20-llama8b-mwe-s11` is an 18-setting timing trial. It is **not** canonical; do not use it. A first `E5_halud` attempt refused to start because an untracked file made the tree dirty, and it left no run folder.

Fit times are `lw` ≈ 20 s and `oas` ≈ 20 s per setting at D = 4,096 (Llama), about 10 s at D = 3,584.

## 4. Acceptance tests

| Test | How | Result |
|---|---|---|
| (a) `test` split never read | S1/E5 plans evaluate on `thr` only (`Plan.check` refuses otherwise); `analyse_E5.py` checks that no row of any run used has `eval_split = test` | pass |
| (b) all layers 1 … L present per (model, dataset) | `analyse_E5.py`: every layer, the three estimators, equal row counts per cell, concepts equal to the plan | pass |
| (c) `qwen1.5b` held-out rows equal T11's | read from T11's run `20261029-011957-…` (named in `layer_choice.json`), not recomputed; its per-layer means reproduce the file's values to 1e-12 | pass |

`check_layer_choice.py` (T11's independent re-derivation) passes for all four models.

## 5. Files changed

| File | Change |
|---|---|
| `configs/base.yaml`, `docs/SCHEMAS.md` | plans `S1_qwen7b`, `S1_llama8b`, `E5_mwe`, `E5_tqa`, `E5_halud` |
| `results/derived/layer_choice.json` | `qwen7b` and `llama8b` entries |
| `scripts/analyse_E5.py` | new: analysis and acceptance tests |
| `results/derived/E5_tables.md`, `report/figures/draft/fig_E5_layers.*` | generated |
| `docs/analysis/E5.md` | analysis draft for TA |
| `docs/DECISIONS.md` | T20 entry |

No source module changed.

## 6. Drive

Run directories are not in git. Upload `results/runs/<id>/` for the five canonical runs above.
