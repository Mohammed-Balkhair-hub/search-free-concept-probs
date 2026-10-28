# Task T11 report: layer sweep S1 on the held-out concepts (main model and 0.5B)

**Owner:** MB. **Reviewer:** SA. **Branch:** `T11-layer-sweep`, merged to `main`.

**Status:** done. Every acceptance test passes.

## 1. Result

| Model | L | Swept layer | Relative depth | Copied layer | Variant | Near tie | Best layer (mean) | Swept layer (mean) |
|---|---|---|---|---|---|---|---|---|
| `qwen1.5b` | 28 | **18** | 0.64 | 16 | `oas` | yes | 20 (0.9747) | 0.9733 |
| `qwen0.5b` | 24 | **16** | 0.67 | 14 | `oas` | yes | 17 (0.9568) | 0.9554 |

"Mean" is the Section 3.9 value: the mean of `lw` and `oas` thr AUROC, averaged over the 6 held-out concepts and seeds 11, 22 and 33.

- **The curves are flat at the top.** On `qwen1.5b`, layers 18–20 lie within 0.0015 of each other. The T11 risk rule takes the lowest layer within 0.005 of the best, so both choices are near ties (plan issue 9.1.16).
- **`oas` beats `lw` at every layer of both models.** At the swept layers the margin is 0.015 on `qwen1.5b` and 0.009 on `qwen0.5b`. `oas` is also the less noisy of the two under re-batching (T12 noise floor, layers 10–20: max 0.011 against 0.025). It becomes `pipeline.estimator` by a separate one-line commit, for TA and SA to review.
- **`mm` peaks later and lower.** It peaks at about 0.84 at layer 20 on `qwen1.5b`, and is reported for information only.
- **Swept and copied layers differ on both models** (18 against 16, and 16 against 14), so E1's layer-rule factor compares two different layers.

Figure draft: `report/figures/draft/fig_S1_sweep.pdf` (and `.png`), for the week-8 sync.

## 2. What the task asked for

| Plan item | Result |
|---|---|
| (1) extract `mwe` for `qwen1.5b` and `qwen0.5b`, plus prompt-only subsets | `qwen1.5b/mwe.h5` (T12); `qwen0.5b/mwe.h5`, 90,800 rows, 4.1 GB, 3.8 min; both `mwe_prompt_only.h5`, 18,400 rows each; zero truncation; registered |
| (2) layers 1 … L × `mm`/`lw`/`oas` × 6 held-out concepts × 3 seeds, fit on fit, AUROC on thr | 1,512 + 1,296 settings, about 30 and 13 min on CPU |
| (3) Section 3.9, `layer_choice.json` with the full per-layer table | `results/derived/layer_choice.json` |
| (4) `closed_form_variant` recorded, then `pipeline.estimator` in `base.yaml` | `oas`; separate one-line commit |
| figure draft `fig_S1_sweep.pdf` | `report/figures/draft/` |

## 3. Acceptance tests

| Test | How | Result |
|---|---|---|
| (a) test split never read | `Plan.check` refuses an S1 plan that evaluates on `test`; `run_setting` refuses such a setting; a plan without `test` no longer reads the test rows at all; `check_layer_choice.py` confirms that no S1 row has `eval_split = test` | pass |
| (b) `layer_choice.json` validates, layer in 1 … L | new `validate_layer_choice` (`probepipe.schemas`) | pass |
| (c) sweep restartable | T09 driver; `test_c_sweep_is_restartable` (4 settings, then a resume that skips them) | pass |
| (d) a separate script reproduces the choice | `scripts/check_layer_choice.py` re-derives layer, variant, near-tie flag and every per-layer mean with its own code (it does not call `select_swept_layer`) | PASS for both models |

## 4. Finding: the reproducibility cosine minimum, lowered to 0.99

- **What failed.** `check_reproducibility.py` failed `qwen0.5b/mwe` with min cosine 0.99717, below 0.998. The scaled error was fine (0.97).
- **Where the drift is.** Per layer on 256 rows, the cosine falls steadily from 0.9998 at layer 10 to 0.9970 at layer 20 and 0.9937 at layer 24, while the scaled error stays at most 1.18 SD. In this narrow model (D = 896) the bf16 batching noise accumulates with depth. On `qwen1.5b` it was confined to the final norm.
- **Which rule catches a misaligned row.** I compared each sampled row with a *different* row of the same cache:
  - **Cosine:** up to 0.9997 on both Qwen models, because shared outlier dimensions dominate it. Cosine can't separate a misaligned row from noise, and T12's note that it could was wrong.
  - **Scaled error:** above 3.0 SD on some layer for every sampled row, against at most 1.22 for batching noise. The 1.5 limit separates them.
- **Change.** `reproducibility.cosine_min` goes from 0.998 to 0.99 and is now a coarse check only. Scaled error ≤ 1.5 SD is unchanged, and it is the deciding rule (plan Section 3.10, `docs/DECISIONS.md`).
- **Result.** All four `mwe` caches pass:

  | Cache | Min cosine | Max scaled error |
  |---|---|---|
  | `qwen0.5b/mwe` | 0.99717 | 0.97 |
  | `qwen0.5b/mwe_prompt_only` | 0.99785 | 0.99 |
  | `qwen1.5b/mwe` | 0.99954 | 1.04 |
  | `qwen1.5b/mwe_prompt_only` | 0.99965 | 1.15 |

- **T18.** It should run the same per-layer check on `qwen7b` and `llama8b`.

## 5. Other checks

- **S0** on both `mwe` prompt-only caches: 0.500000 on all 46 concepts.
- **Runs:** `20261029-013124-T11-qwen1.5b-mwe-s11` and `20261029-013133-T11-qwen0.5b-mwe-s11`.

## 6. Code changes

- `pipeline/settings.py`: plans may set `gates: false` and `write_probes: false`. `S1` never evaluates on `test`.
- `pipeline/runner.py`: `select_parts(..., with_test)`; S1 + `test` raises.
- `pipeline/layers.py`:
  - The JSON entry adds `n_blocks`, `relative_depth` and `seeds`.
  - An incomplete sweep is refused.
  - `write_layer_choice(merge=True)`.
- `schemas/layer_choice.py`: the validator; the schema is in `docs/SCHEMAS.md`.
- `configs/base.yaml`: plans `S1_qwen1.5b` and `S1_qwen0.5b`; `cosine_min` 0.99.
- Scripts:
  - `scripts/choose_layer.py`: writes the derived file.
  - `scripts/check_layer_choice.py`: test (d).
  - `scripts/plot_layer_sweep.py`: the figure.
- Tests:
  - `tests/pipeline/test_layer_sweep.py`: 6 tests.
  - The GPU tests (c) and (d) now cover `qwen0.5b/mwe` and the `mwe` prompt-only caches.

| Check | Result |
|---|---|
| `ruff check src tests scripts` | clean |
| `pytest -m "not gpu"` | 309 passed |
| `pytest -m gpu` | 30 passed, none skipped |
| `scripts/verify_data.py` | 49 pass, 0 fail, 0 missing |

## 7. To reproduce

```bash
python scripts/extract.py --model qwen0.5b --dataset mwe
python scripts/extract.py --model qwen1.5b --dataset mwe --prompt-only
python scripts/extract.py --model qwen0.5b --dataset mwe --prompt-only
python scripts/run_pipeline.py --plan S1_qwen1.5b
python scripts/run_pipeline.py --plan S1_qwen0.5b
python scripts/choose_layer.py --run <qwen1.5b run_id> --run <qwen0.5b run_id>
python scripts/check_layer_choice.py
python scripts/plot_layer_sweep.py
```

## 8. For the team

1. **TA and SA: review the one-line commit `pipeline.estimator: oas`** (plan T11 step 4).
2. **SA: review** the reproducibility change (§4) and the S1 plan keys.
3. **T14 (E1) can start.** It reads layer 18 for `qwen1.5b` from `layer_choice.json`.
4. **Drive.** Upload `data/cache/qwen0.5b/` (about 4.9 GB) and `data/cache/qwen1.5b/mwe_prompt_only.h5` (1.6 GB). `layer_choice.json` is in git.
