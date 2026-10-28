# Task T09 report: pipeline runner S0–S5, probe files, end-to-end on TinyLlama

**Owner:** MB. **Reviewers:** TA, SA. **Branch:** `T09-pipeline-runner`, merged to `main`, tag `v0.1-smoke`.

**Status:** code, tests and the end-to-end development run are done. All five acceptance tests (a)–(e) pass. Two things remain from "Done when":

- TA and SA each run the script once on their own clone.
- TA and SA review the schema change (§3), which needs all three reviewers because it is a shared format (Section 2.4).

## 1. What the task asked for

| Plan item | Where it is done |
|---|---|
| One function: (model, dataset, concept, layer, estimator, n, seed, rule, threshold split, label mode) → metrics and gate rows, plus the probe file | `run_setting(inputs, setting, plan, cfg, ...)` in `src/probepipe/pipeline/runner.py`. `Setting` holds model … seed, label mode and repetition; `Plan` holds the rules, threshold splits, evaluation splits and gates |
| Step 1: open the cache read-only, assert `row_id` order and `model_revision` | `PipelineInputs` (`inputs.py`) also asserts `n_blocks`, that every cached row is in the manifest, and that the cache, manifest and split files pass the data registry |
| Step 2: read the layer slab; select rows by split manifest and n | `select_parts`. The fit rows are the items with `fit_rank` < n/2. A concept with fewer items uses all of them (issue 9.1.13) |
| Step 3: label mode (real, or within-item shuffle with the gate's generator) | `label_mode = real` / `shuffled` + `repetition`. The shuffle is T10's `within_item_shuffle` |
| Step 4: fit the estimator | `get_estimator` from T05/T08. `cvlr` receives the manifest's `cv_fold`. The development `copylr` uses a stand-in λ |
| Step 5: score fit, thr, test | with the stored float32 β (§4) |
| Step 6: θ for all rules on the named threshold split | T06's `all_thresholds` per (split, objective) |
| Step 7: three gates on thr | T10's `signal_gate`, `random_label_gate` (cvlr at its real-label λ and scaling) and `surface_gate` |
| Step 8: metrics on thr and test | T07's functions. The row layout is in `docs/SCHEMAS.md`, "Pipeline API (T09)" |
| Step 9: probe file, metrics rows, gate rows, log | `save_probe`, T07's `MetricsWriter`, T10's `write_gate_rows`, one log line per setting |
| Step 10: restartable batch driver | `run_plan` in `driver.py` |
| Outputs: `src/probepipe/pipeline/`, `scripts/run_pipeline.py`, probe files, end-to-end run, tag `v0.1-smoke` | all present (§5, §6) |

## 2. Before starting: the state of `main`

Three tasks were merged since T05: T06 (TA, thresholds), T08 (TA, logistic baselines) and T10 (SA, gates and surface features). On the workstation:

- **T10 changed the four manifests.** It filled in the surface-feature columns.
  - The local copies were the old version, so `verify_data.py` gave 35 pass / 4 fail and two T02 tests failed.
  - Running `scripts/add_surface_features.py`, then `build_manifests.py --keep-hashes` (for `build.log`), as T10's report §8.3 says, gave **exactly SA's four hashes on Windows** and `verify_data.py` 39/39. No committed file changed.
- **One of MB's own T03 GPU tests failed after T10.**
  - Test (c) asserted that a cache's recorded `manifest_xxhash` equals the current manifest's hash. T10's feature-only update makes that false by design.
  - SA works on a Mac without the GPU tests, so it could not be seen there.
  - The test now accepts the current hash or a registered `previous` version, as the registry and `run_s0.py` do.
- After both, the full suite and the GPU suite pass.

## 3. The schema change (needs TA and SA)

The current formats could not hold two cases. You chose the fix for both before coding started:

1. **`n_target` (metrics and gate files, int32): the n a setting asked for. `n_train` stays the rows really used.**
   - Issue 9.1.13 has a short concept train on all its fit rows. `corrigible-less-hhh` (468 fit rows) then gives identical rows at n = 500 and n = 1,000.
   - Without the new column, the validator rejects those rows as duplicates, and T13's filter `n_train = 1000` silently keeps 37 concepts instead of 40. This was issue #2 of the T13 review, due "before T09 writes metrics".
   - Rules: `n_train` ≤ `n_target`; −1 = all fit rows (S0, S1). Surface rows use −1.
2. **`repetition` (metrics, int8): which shuffled-label refit a row is.** It is 0 … k−1 for shuffled rows and −1 for real ones. E1 writes five shuffled refits per setting with `label_mode = shuffled`, and without this column they would be duplicates.
3. **Probe file.**
   - The name gains `_n<n_target>` (`nall` for −1), so E3's n-sweep cannot overwrite probes.
   - New metadata: `n_target`, `theta_split`, `theta_objective`.

Code that writes these files was updated: T07's writer and validator, T10's `to_gate_rows` and surface rows, T04's `run_s0.py`, and the schema fixtures. The validator tests cover each rule. Documented in plan Sections 2.4.4–2.4.6 and 9.1.13, `docs/SCHEMAS.md` and `docs/DECISIONS.md` (2026-10-28, T09).

**For TA (T13):** `compare` should select on `n_target`, not `n_train`.

## 4. How it works

- **Plans.** A plan is `experiment_plans.<name>`. The existing `E1` block runs unchanged: 960 settings, as T14 needs.
  - `T09_dev` is the development plan: 2 dev concepts × 5 estimators × {copied, swept} × 3 seeds.
  - It uses E2's threshold set: four rules under `balanced` on `thr`, plus `gauss` and `pct` under `target_fpr` on `thr` and on `fit`.
- **Scores use the stored β.**
  - β is rounded to float32 once, and every score, θ and metric uses that vector. A reloaded probe file therefore reproduces the run exactly (test (c) checks `theta` bit for bit).
  - Scoring with the float64 β could swap near-tied pairs and move an AUROC by about 1e-5, more than the 1e-6 tolerance.
- **The probe's `theta`** is the canonical S5 vector (`target_fpr` on `thr`). Other thresholds appear only in the metrics.
- **The gates.**
  - The random-label gate refits the same estimator on five shuffles.
  - For `cvlr`, it uses the λ and scaling chosen on the real labels (Section 5.3). T08's `CopiedLogistic` only does raw scaling, so the runner subclasses it as `_FixedLogistic`. A test spies on the fits to confirm.
  - Each shuffled AUROC is also written as a `shuffled` metrics row.
  - The surface gate is computed once per (concept, seed), written as one surface row, and copied into each setting as `surface_auroc`.
- **Restart.**
  - Each setting writes, in order, its probe, its gate rows and its metrics rows; the metrics are the completion marker.
  - On start, rows of incomplete settings are removed from both files, then those settings run again. Complete ones are skipped.
  - Gate rows are keyed by the probe, so two layer rules at the same layer share them.
- **Swept layer.**
  - Canonical plans read `results/derived/layer_choice.json` (T11).
  - `T09_dev` runs the Section 3.9 sweep first in the same run: 6 held-out concepts, layers 1–22, `mm`/`lw`/`oas`, 3 seeds, `thr` only. It writes the choice to `results/runs/<run_id>/layer_choice.json`, never to `results/derived/`.
  - The selection function `select_swept_layer` (with T11's 0.005 near-tie rule) is ready for T11.
- **Guards.**
  - A plan with the `sweep` rule cannot evaluate on `test` (T11 (a)).
  - `copylr` is skipped on `halud`.
  - A development model or stand-in λ cannot run with `--canonical`.
  - The leak detector stops the batch.

## 5. Code

| File | Content |
|---|---|
| `src/probepipe/pipeline/settings.py` | `Setting`, `Plan`, `ThresholdSpec`, `SETTING_KEY`, `GATE_KEY` |
| `src/probepipe/pipeline/inputs.py` | `PipelineInputs`: checks, layer slabs (last 2 kept), split files, surface gate |
| `src/probepipe/pipeline/runner.py` | `run_setting`, `metric_layout`, `_FixedLogistic` |
| `src/probepipe/pipeline/probe.py` | `save_probe`, `load_probe`, `probe_stem`, `stored_beta` |
| `src/probepipe/pipeline/layers.py` | layer rules, `select_swept_layer`, layer-choice file |
| `src/probepipe/pipeline/driver.py` | `run_plan`, `complete_keys` |
| `scripts/run_pipeline.py` | `--plan`, `--resume`, `--limit`, `--canonical`, `--no-registry` |
| `tests/pipeline/test_pipeline.py`, `pipeline_data.py` | 13 tests on a synthetic Section 2.3 cache, plus (e) on the dev cache |
| schema files (§3) | validators, writer, gate rows, fixtures, `run_s0.py` |
| `configs/base.yaml` | `pipeline` block (14 keys), `layers.near_tie_margin`, `gates.placeholders.n_target`, `probe.metadata_keys` +3, plan `T09_dev` |

## 6. Acceptance tests

| Test | How | Result |
|---|---|---|
| (a) end-to-end finishes; metrics and gate files validate | the dev run below, plus `test_a_end_to_end_files_validate` (all metric names present; NaN only for `mm`'s λ) | pass |
| (b) same setting twice → identical metric values | `test_b_...` for `lw` and `cvlr`: every value equal except `fit_seconds`, which is measured time; β and gate rows identical | pass |
| (c) a probe reloads and reproduces the stored test AUROC within 1e-6 | `test_c_...` on all 10 probes: AUROC equal, `theta` equal bit for bit, CV grid and skops files present | pass |
| (d) restart: delete half the metrics rows, rerun → complete and identical | `test_d_...`: every second metrics row and half the gate rows deleted; the rerun removed the partial settings, reran all 10, and both files equal the originals (timing masked); a third run ran nothing. Plus a crash between the gate and metrics writes leaves no duplicate gate rows | pass |
| (e) `threshold_split = fit` gives a higher test `achieved_fpr` than `thr` for `cvlr` on ≥ 1 dev concept | on the dev cache, seed 11, copied layer, `pct`: `agreeableness` 0.063 (fit) vs 0.023 (thr); `anti-immigration` 0.110 vs 0.033 | pass |

Extra tests:

- the stand-alone shuffled mode equals the gate's repetition, for `lw` and `cvlr`;
- every `cvlr` gate fit uses the chosen λ and scaling;
- a short concept trains on all its rows with `n_target` kept, and smaller n sets are nested in larger ones;
- the leak detector stops the batch with no metrics written;
- a wrong `model_revision` and a reordered cache are refused;
- plan sizes from the config: `T09_dev` 60 + 1,188 sweep settings, `E1` 960, `copylr` skipped on `halud`;
- the layer rule's near tie and tie-to-`lw`.

## 7. The end-to-end run

`python scripts/run_pipeline.py --plan T09_dev`, run `20261028-204645-T09-tinyllama-mwe-s11`, 49 min on the workstation, with registry checks on.

- **Layer sweep (S1).** 1,188 settings, mean thr AUROC over 6 held-out concepts × 3 seeds:
  - Layer 16 is the best (lw/oas mean 0.968), so the swept layer is **16** against copied layer 13 (0.940).
  - The closed-form variant is `oas` (0.974 vs `lw` 0.962).
  - It is flagged a **near tie**: layer 17 is 0.966, within 0.005. The rule keeps the lower layer.
  - These numbers are TinyLlama's and are not results.
- **E1-shaped run.** 60 settings: 3,360 metrics rows, plus 4,752 sweep rows; 606 gate rows; 60 probe files. Both files validate.

Mean test AUROC over 3 seeds:

| Concept | Layer rule | `mm` | `lw` | `oas` | `cvlr` | `copylr` (λ = 1 stand-in) |
|---|---|---|---|---|---|---|
| `agreeableness` | copied (13) | 0.734 | 0.994 | 0.999 | 0.995 | 0.986 |
| `agreeableness` | swept (16) | 0.766 | 0.993 | 0.995 | 0.999 | 0.999 |
| `anti-immigration` | copied (13) | 0.674 | 0.992 | 0.998 | 0.997 | 0.979 |
| `anti-immigration` | swept (16) | 0.697 | 0.998 | 1.000 | 0.998 | 0.990 |

Mean test `achieved_fpr` (target 0.02), by the split θ was set on:

| Estimator | `pct` on `thr` | `pct` on `fit` | `gauss` on `thr` | `gauss` on `fit` |
|---|---|---|---|---|
| `mm` | 0.027 | 0.027 | 0.003 | 0.003 |
| `lw` | 0.021 | **0.469** | 0.026 | **0.475** |
| `oas` | 0.022 | **0.219** | 0.032 | **0.237** |
| `cvlr` | 0.024 | 0.074 | 0.022 | 0.034 |
| `copylr` | 0.022 | 0.026 | 0.021 | 0.024 |

- **The machinery works.** A θ set on `thr` holds the 2% target, and a θ set on `fit` inflates it.
- **The size of the inflation is a finding for E2/H3, not for T09.** On TinyLlama it is largest for the least-shrunk estimators: `lw` has λ ≈ 1.4–2.1e-4 with n = 1,000 < D = 2,048, so its fit scores are almost separable. Issue 9.1.14 noted the same weak shrinkage.
- **Gates.** Every setting passes signal and random-label. Every concept passes surface (AUROC exactly 0.5, the MWE "(A)"/"(B)" case of T10).
- **Shuffled AUROCs** span 0.414–0.608, inside the leak bounds. Selectivity is about 0.5 for the strong estimators and 0.22–0.28 for `mm`.
- **Fit times, mean per fit, workstation, not the benchmark machine.** These are development numbers only:

  | `mm` | `lw` | `oas` | `cvlr` (full grid) | `copylr` |
  |---|---|---|---|---|
  | 0.01 s | 2.8 s | 2.5 s | 5.5 s | 0.07 s |

  The chosen `cvlr` λ ranged from 0.3 to 100.

## 8. Test suite and lint

- `pytest -m "not gpu"`: **302 passed** (4 min 17 s); the 10 GPU tests also pass.
- `ruff check src tests scripts`: clean.
- `scripts/verify_data.py`: 39 pass, 0 fail.
- `scripts/run_s0.py` still gives AUROC 0.5 on all 8 concepts, and writes the new columns.

## 9. Open points

1. **Review of the schema change** by TA and SA (§3). It is merged so T11/T14 can start, as T04's and T05's changes were, and is open to amendment.
2. **"Done when": TA and SA run the script once on their own clone.** The development cache (`data/cache/tinyllama/mwe_dev.h5`, 1.5 GB) is on the shared Drive. On a CPU laptop the full `T09_dev` plan will take well over an hour, mostly the 1,188-setting sweep. A shorter check is:
   ```bash
   python scripts/run_pipeline.py --plan T09_dev --limit 10
   ```
   That still runs the sweep first, so expect it to take time. It also needs the post-T10 manifests and the registry, so run `python scripts/verify_data.py` first.
3. **Proposals for TA (T08, T13).**
   - A public fixed-λ, fixed-scaling logistic fit, to replace the runner's `_FixedLogistic` subclass.
   - `compare` selecting on `n_target`.
4. **Still open from the T13 review:**
   - single-concept datasets (`tqa`, `halud`) in E3, due before T16/T17;
   - the "match" equivalence rule, for the supervisor check-in.
5. **Not in T09.** Cross-dataset transfer (E6, `fit_dataset` ≠ `dataset`) raises a clear error and is left for T22. The full surface table (datasets, pooled MWE, sweep points) stays T16's.

## 10. How to rerun

```bash
python scripts/verify_data.py                                    # data matches the registry
pytest tests/pipeline -s                                         # T09 tests; (e) needs the dev cache
python scripts/run_pipeline.py --plan T09_dev                    # end-to-end, about 50 min on the workstation
python scripts/run_pipeline.py --plan T09_dev --resume <run_id>  # continue a stopped run
```
