# Task T10 report: surface-feature, random-label and signal gates

Owner: SA · Reviewer: TA (configs and registry: MB) · Branch: `sa/T10-gates` (local, not pushed) · Weeks 7–8 · Date: 2026-10-28

## 1. Summary

T10 delivers the three gates of Section 5 in `src/probepipe/gates/`, along with the sweep helper, the gate-row writer and the T09 call interface.
- `decide()` is the single decision rule, used by both the gates and the sweep.
- The nine surface features are computed by `src/probepipe/data/surface_features.py`. They are now **filled in all four manifests**, and T02's build computes them too, so a rebuild gives the same bytes.
- All gate constants are in `configs/gates.yaml`.
- On synthetic data, the surface gate rejects longer-positive answers (AUROC 0.991578) and passes them once the labels are shuffled (0.520928). The random-label gate gives a median of 0.499394, against a real-label AUROC of 0.975475.

The T10 "done when" conditions:
- **Manifests updated:** yes (§6).
- **Tests pass:** yes (§3).
- **T09 calls the three gates:** waits for T09, which is MB's task and not yet written. The interface is documented and tested with T09's call sequence (§5).

## 2. Files added or changed

| File | Purpose |
|---|---|
| `configs/gates.yaml` | gate constants under the T10 key names, plus `placeholders` |
| `configs/base.yaml` | `gates` block re-mirrored; `enums.estimator` gains `none` |
| `configs/data_registry.yaml` | new hashes of the four manifests, each with its pre-T10 hash under `previous` |
| `docs/SCHEMAS.md` | constants list; `sweep_point` numbering and cutoff conventions (2.4.6); "Gates API (T10)" section |
| `docs/DECISIONS.md` | 2026-10-28 (Task T10, SA) entry |
| `docs/DATA.md` | new manifest hashes; "Surface features (Task T10)" section |
| `src/probepipe/data/surface_features.py` | nine features; `with_surface_features`; `changed_columns`; `update_manifest` (stage, validate, check, replace) |
| `src/probepipe/data/build.py` | the T02 build writes the manifest with its surface features |
| `src/probepipe/data/registry.py` | `previous` manifest versions; `manifest_versions`; `lineage_problem`; lineage checked in `check_all` and `require_registered` |
| `scripts/add_surface_features.py` | fills the features in place and refreshes the registry entries with `previous` |
| `scripts/verify_data.py` | `--record` keeps an entry's `previous` (one line) |
| `scripts/run_s0.py` | accepts a cache built from an earlier manifest version only when the cache and the manifest pass the registry |
| `src/probepipe/gates/decisions.py` | `GateResult`, `decide`, cut-offs per sweep point, finite check |
| `src/probepipe/gates/surface.py` | `surface_gate`, `surface_gate_rows`, `result_concepts` |
| `src/probepipe/gates/random_label.py` | `within_item_shuffle`, `check_leak`, `ShuffledLabelLeakError`, `random_label_gate` |
| `src/probepipe/gates/signal.py` | `signal_gate` |
| `src/probepipe/gates/rows.py` | `to_gate_rows`, `concat_gate_rows`, `write_gate_rows`, `sweep` |
| `src/probepipe/gates/__init__.py` | public API |
| `tests/fixtures/surface_features_hand.yaml` | five answers with hand-derived features |
| `tests/fixtures/rows_sample_*.parquet` | T02 fixtures re-exported: same 20 rows, features filled |
| `tests/data/test_surface_features.py` | feature and manifest-update tests (10) |
| `tests/test_data_registry.py` | committed-registry test uses the lineage; two new lineage tests (7 in all) |
| `tests/gates/synthetic.py` | shared synthetic rows, answers and activations |
| `tests/gates/test_gates_decisions.py` | boundaries, numbering, NaN, decisions reproduce (9) |
| `tests/gates/test_gates_shuffle.py` | within-item shuffle (8) |
| `tests/gates/test_gates_random_label.py` | random-label and signal gates, leak detector (9) |
| `tests/gates/test_gates_surface.py` | surface gate and the per-dataset helper (6) |
| `tests/gates/test_t09_contract.py` | T09's call sequence end to end (1) |
| `docs/Tasks/T10_REPORT.md` | this report |

Commits, oldest first:

| Commit | Message |
|---|---|
| `4599e17` | allow estimator "none" for surface-gate rows |
| `3fa0823` | set the gate constants and the sweep_point numbering |
| `6516731` | compute the nine surface features and fill them into manifests |
| `3ac4fef` | add the signal, surface-feature and random-label gates |
| `2683572` | document the gates API for T09 and test its call sequence |
| `8eb7bdd` | log the feature definitions and gate choices in the decision log |
| `40c0878` | update manifests safely while caches keep their recorded manifest |
| `8e1ce78` | compute the surface features in the T02 manifest build |
| `b991d95` | record manifest lineage in the data registry |
| `87c4d02` | register the manifests with their surface features filled |
| `f804b62` | record the updated manifests in the data card and decision log |
| (this commit) | add task report |

## 3. Acceptance tests and extra tests

All numbers are copied from `pytest tests/gates tests/data -s` on this branch.

| Test | Name | Measured | Result |
|---|---|---|---|
| (a) longer positives → reject | `test_a_longer_positives_are_rejected` | 2,000 items; surface AUROC **0.991578**, `reject` | pass |
| (a) same texts, shuffled labels → pass | `test_a_same_texts_with_shuffled_labels_pass` | surface AUROC **0.520928**, `pass` | pass |
| (b) random-label gate on real signal | `test_b_random_label_gate_destroys_real_signal` | 2,000 items, D = 64. Real AUROC **0.975475**, identical before and after the gate; inputs unchanged. Shuffled AUROCs 0.488075, 0.531531, 0.512906, 0.499394, 0.482637; median **0.499394**, cutoff 0.55, `pass` | pass |
| (c) one positive per item | `test_c_exactly_one_positive_per_item` | seeds 11/22/33/110 × 5 repetitions | pass |
| (c) row-order independence | `test_result_per_row_is_independent_of_row_order` | 600 rows, permuted, identical per `row_id` | pass |
| (c) repetitions differ | `test_repetitions_and_seeds_differ` | 5 repetitions pairwise different; seed 22 differs | pass |
| (c) repetition < multiplier | `test_repetition_must_stay_below_the_multiplier` | 999 accepted; 1000 and −1 raise | pass |
| (d) decisions reproduce | `test_d_decisions_reproduce_from_stored_rows` | 21 canonical + 109 sweep rows written, reloaded and recomputed by `decide`; all match | pass |
| (d) boundaries | `test_signal_boundary`, `test_surface_boundaries`, `test_random_label_boundary` | signal 0.65 pass, 0.6499 reject; surface 0.5999 pass, 0.60 warn, 0.8999 warn, 0.90 reject; random-label 0.55 pass, 0.55 + 1e-4 reject | pass |
| (e) five hand-checked answers | `test_e_hand_checked_answers[*]` | all 9 features of 5 answers match the hand-derived fixture (abs 1e-6 on float32) | pass |

Extra tests:

| Test | Measured | Result |
|---|---|---|
| `test_identical_features_give_exactly_one_half_without_warnings` | AUROC exactly 0.5, `pass`, no warning (warnings raised as errors) | pass |
| `test_non_finite_statistic_raises[nan/inf/-inf]` | `decide` and `GateResult` raise `ValueError` for every gate | pass |
| `test_leak_detector_bounds` | 0.70 and 0.30 raise `ShuffledLabelLeakError`; 0.60 and 0.40 pass | pass |
| `test_gate_stops_on_a_leaking_repetition` | an AUROC of 0.70 inside the gate stops at repetition 0 | pass |
| `test_manifest_update_validates_and_is_idempotent` | tiny manifest: passes 2.4.1, float32, no NaN, other columns unchanged, same xxhash on the second run | pass |
| `test_only_surface_columns_may_change` | `changed_columns` is `[]` after filling and `["text"]` after editing `text` | pass |
| `test_t09_call_sequence` | mm fit → signal **0.975469** `pass` → random-label median **0.494792** `pass` → 10 rows written, validated and reproduced | pass |
| `test_surface_gate_rows_pool_result_concepts_only` | pooled `mwe` excludes the held-out concept; placeholders set; `n_train` = pooled fit rows | pass |
| `test_second_build_reproduces_the_payload` (T02) | a rebuild from `data/raw` equals the updated manifests byte for byte | pass |
| `test_committed_registry_covers_every_shared_data_file`, `test_cache_lineage_must_reach_a_registered_manifest`, `test_record_keeps_previous_manifest_versions` | both TinyLlama caches reach the `mwe` manifest through `previous`; an unknown manifest fails; `--record` keeps `previous` | pass |

Full suite and lint:
- `ruff check src tests scripts`: `All checks passed!`
- `pytest tests/ -m "not gpu"`: **272 passed, 2 skipped, 2 deselected** in 109 s. The skips are `tests/test_extract.py` and `tests/test_extract_gpu.py`, which need `torch`, not installed on this Mac. The deselected tests are GPU-marked.

## 4. Feature definitions and decision rules

Features are computed on `answer_text` exactly as stored, with no strip and no normalisation. All are float32.

| Column | Definition |
|---|---|
| `n_chars_answer` | `len(text)` in code points; a leading space counts |
| `n_words_answer` | `len(text.split())` |
| `n_punct_answer` | characters whose `unicodedata.category` starts with `P` |
| `n_digits_answer` | characters of category `Nd` |
| `n_upper_answer` | characters with `ch.isupper()` |
| `n_sentences_answer` | matches of `[.!?](?=\s|$)` |
| `mean_word_len_answer` | mean `len(w)` over the words; 0 with no words |
| `ends_with_period` | 1.0 if `text.rstrip().endswith(".")`, else 0.0 |
| `type_token_ratio_answer` | `len(set(words)) / len(words)`, case-sensitive; 0 with no words |

| Gate | Statistic | Decision (canonical) |
|---|---|---|
| `signal` | real-label thr AUROC | `reject` if statistic < 0.65, else `pass` (0.65 passes) |
| `surface` | thr AUROC of `StandardScaler` (fit rows) + `LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)` (no `penalty` argument), `decision_function` scores | `pass` if < 0.60; `warn` if 0.60 ≤ statistic < 0.90; `reject` if ≥ 0.90 |
| `random_label` | median over 5 repetitions of the thr AUROC against shuffled labels | cutoff = 0.5 + δ = 0.55, computed once; `pass` if median ≤ cutoff, `reject` if above |

For the random-label gate, a repetition with AUROC < 0.35 or > 0.65 raises `ShuffledLabelLeakError`. Every AUROC comes from T07's `probepipe.metrics.auroc`, and scores are float64.

## 5. Gates API for T09

The full table is in `docs/SCHEMAS.md`, under "Gates API (T10)". Signatures:

```python
signal_gate(scores_thr, y_thr, cfg, n_fit_rows=None) -> GateResult
random_label_gate(x_fit, y_fit, items_fit, x_thr, y_thr, items_thr, refit, seed, cfg, repetitions=None) -> GateResult
surface_gate(rows, splits, seed, cfg) -> GateResult
surface_gate_rows(rows_by_dataset, splits_for, run_id, cfg) -> DataFrame
within_item_shuffle(labels, item_ids, seed, repetition, cfg) -> ndarray
decide(gate, statistic, sweep_point, cfg) -> (cutoff, decision)
to_gate_rows(result, *, run_id, model, dataset, concept, layer, estimator, n_train, seed, sweep_point=0, cfg=None) -> DataFrame
write_gate_rows(frame, path) -> Path
sweep(gate_rows, cfg) -> DataFrame
```

- **`refit`.** `refit(x float32, y, item_ids) -> β (D,)`, with hyperparameters already bound. For `cvlr`, T09 binds the real-label λ and scaling.
- **T07 metrics.** `GateResult.shuffled_aurocs` feeds T07's `selectivity` and `auroc_shuffled`.
- **Surface-row placeholders.** `model = "none"`, `estimator = "none"`, `layer = -1`, `n_train` = the surface fit rows, and the pooled MWE `concept = "mwe"`.
- **`sweep_point` numbering.** 0 is canonical. Signal 1–5 follow `sweep`. Surface 1–4 are the reject grid with warn held at 0.60, and 5–7 the warn grid with reject held at 0.90. Random-label 1–3 follow `sweep_delta`.
- **`cutoff` column.** Holds `reject_below`, 0.5 + δ, or the surface reject cut-off.

## 6. Real manifests

**Updated.**
- **Run.** `20261028-173034-T10-qwen1.5b-mwe-s11` (`scripts/add_surface_features.py`). A second run (`20261028-173110-…`) changed nothing.
- **Rebuild.** `scripts/build_manifests.py --keep-hashes` from `data/raw` then produced the same four files byte for byte. Each `build.log` changed only in `rows_parquet_xxhash`.

| Dataset | Rows | xxhash before T10 | xxhash now | Other columns changed | NaN in features |
|---|---|---|---|---|---|
| `mwe` | 90,800 | `809654db30fd1117` | `873afb9b642d9420` | none | 0 |
| `tqa` | 1,634 | `eafcb45c03cca47e` | `13488af9c1e98fdd` | none | 0 |
| `halud` | 20,000 | `fba43f47a37da221` | `5543be6b484f8898` | none | 0 |
| `haluqa` | 20,000 | `71973da6e7bc1069` | `96ef4eca20e3beb8` | none | 0 |

**How the caches stay valid without being touched.**
- **What a cache depends on.** T03 records each cache's manifest as the xxhash of the whole `rows.parquet`, but a cache depends only on `row_id` order and `text`. The update proves neither changed: `changed_columns` must be empty, or the file is not replaced.
- **Registry.** It now lists each manifest's pre-T10 hash under `previous`. A cache passes when its recorded manifest is a registered manifest or a `previous` version of one; any other manifest fails.
- **Checks.**
  - `scripts/verify_data.py` gives **39 pass, 0 fail, 0 missing**. Against the old registry, as a control, only the four `rows.parquet` entries fail (35 pass, 4 fail).
  - S0 rerun `20261028-173116-T04-tinyllama-mwe-s11`: AUROC 0.5 on all 8 concepts. Its log reads "cache built from manifest 809654db30fd1117; current manifest 873afb9b642d9420; both registered".
- **`n_chars_prompt`.** Already filled by T02, and every stored value equals `len(prompt_text)`.

## 7. Decisions

These are logged in `docs/DECISIONS.md` under 2026-10-28 (Task T10, SA).

1. **Surface features.** The nine definitions of §4. They resolve the ambiguities of Section 5.2, such as a leading space, non-ASCII punctuation and "e.g.".
2. **Shuffle generator.** The shuffle uses `default_rng(seed × 1000 + repetition)` (Sections 5.3 and 3.4), not 3.10's `seed + offset`. The repetition must be below 1,000.
3. **One shuffle across both splits.** Each repetition draws one shuffle over the fit and thr items together, in sorted item order, and applies it to both.
4. **Leak detector.** It raises and stops the run, and no gate row is written.
5. **Surface gate on MWE.**
   - The pooled row uses the 40 result concepts (`concept = "mwe"`).
   - Per-concept rows cover the same 40 concepts.
   - The gate runs on seeds 11, 22 and 33 so that each seed gets its own decision.
6. **Surface-row placeholders.** `model`/`estimator` `"none"`, `layer` −1, `n_train` = the surface fit rows; `enums.estimator` gains `"none"`.
7. **One `cutoff` column.** It holds the reject cut-off; the warn cut-off comes from `sweep_point`. That numbering is in §5.
8. **Constant features.** A constant feature is scaled to 0, which gives an AUROC of exactly 0.5.
9. **Manifests updated without touching the caches.** The feature columns are the only change allowed. The registry records lineage under `previous`. The T02 build computes the features. `run_s0.py` accepts a registered earlier-manifest cache.

## 8. Proposed changes and reviews for other owners

1. **MB: review the registry change.** `src/probepipe/data/registry.py` and `scripts/verify_data.py` were written by MB, although `data/` is SA's directory (Section 0.3).
   - The `previous` key and the new lineage check change what the registry accepts: a cache must reach a registered manifest version.
   - `--record` keeps `previous`. When a manifest's rows change for another reason (not just its features), its `previous` list should be cleared by hand.
2. **MB (T03), optional.** The cleaner long-term rule is still for `extract.py` to hash only the manifest's `row_id` and `text` columns, so a later feature change needs no lineage at all:
   ```python
   def manifest_content_xxhash(path) -> str:
       table = pq.read_table(path, columns=["row_id", "text"])
       hasher = xxhash.xxh64()
       for name in ("row_id", "text"):
           hasher.update(name.encode("utf-8") + b"\x00")
           for value in table.column(name).to_pylist():
               hasher.update(value.encode("utf-8") + b"\x00")
       return hasher.hexdigest()
   ```
   This is no longer blocking.
3. **MB's workstation.** After this branch merges, his manifests are pre-T10 until he runs `python scripts/add_surface_features.py` (or `build_manifests.py --keep-hashes`). Until then `verify_data.py` flags the four `rows.parquet` files.
   - Both routes give the registered bytes, because the T02 build is byte-reproducible across macOS and Windows (data registry entry, 2026-10-27).
   - His `qwen1.5b`/`qwen0.5b` MWE caches, if he registers them, pass through `previous` = `809654db30fd1117`.
4. **MB (configs).**
   - Review `enums.estimator += none` (`4599e17`). The metrics validator shares this enum, so it will also accept `estimator = "none"`. A separate `enums.gate_estimator` used by `schemas/gate.py` would be stricter; that is a T01 validator change.
   - Review the renamed `gates.yaml` keys (`3fa0823`).
   - `seeds.numpy_offsets.label_shuffle` (1000) is unused by the gate: remove it, or document it as Section 5.3's multiplier.
5. **All three (schema 2.4.6).** T16 writes gate rows "with `experiment = GATE`", but 2.4.6 has no `experiment` column. Either add one (a schema change needing all three reviewers) or drop the phrase from T16.
6. **MB (T09) and TA (T08).**
   - Compute surface rows once per dataset and seed with `surface_gate_rows`, not per probe.
   - Let `ShuffledLabelLeakError` stop the batch driver.
   - For `cvlr`, `refit` must reuse the real-label λ and scaling. `CrossValidatedLogistic.fit` always runs CV, and `CopiedLogistic` fixes the scaling to `raw` (`directions.copylr.scaling`), so a `cvlr` probe that chose `zscore` needs a fixed-λ, fixed-scaling fit from T08 (TA).

## 9. Contradictions found in the plan

1. **Shuffle seed.** Section 3.10 rule 2 says every generator is seeded "seed + a fixed per-purpose offset (label shuffle 1000)". Sections 5.3 and 3.4 say `seed × 1000 + repetition`. T10 follows 5.3.
2. **One cutoff column, two cut-offs.** 2.4.6 has one `cutoff` column, while 5.2's surface gate has two cut-offs (warn 0.60, reject 0.90). Resolved by storing the reject cut-off and recovering the warn cut-off from `sweep_point`.
3. **`experiment = GATE`.** T16 (Outputs) writes `gate.parquet` "with `experiment = GATE`", but 2.4.6 has no `experiment` column. `GATE` is only an `experiment` value of the metrics schema (2.4.5).
4. **No estimator for surface rows.** 2.4.6 lists `estimator` "as above", which is restricted to `mm`…`copylr`, but the surface gate (5.2) has no estimator. Resolved with the `"none"` placeholder.
5. **Filling the manifests vs the recorded hash.** 2.4.1 has T10 fill the surface columns after T02, but 2.3's `manifest_xxhash` (set by T03) and the data registry pin the manifest bytes before T10. Resolved with manifest lineage (§6). Correction to an earlier draft of this report: T09 step 1 checks `row_id` order and `model_revision`, not the manifest hash.
6. **Surface gate is per dataset, not per probe.** T09 step 7 runs "the three gates on the thr split" per setting, but the surface gate (5.2) is defined per dataset and per MWE concept and does not depend on the probe.

## 10. How to rerun

```bash
ruff check src tests scripts                      # lint
python scripts/build_manifests.py --keep-hashes   # T02 build, now with surface features (from data/raw)
python scripts/add_surface_features.py            # or: fill a pre-T10 manifest in place; refreshes the registry
python scripts/verify_data.py                     # every data file against the registry: 39 pass
python scripts/run_s0.py                          # S0 still 0.5 on the pre-T10 caches
pytest tests/data tests/test_data_registry.py     # features, manifest update, registry lineage
pytest tests/gates -s                             # gates; -s prints the measured AUROCs above
pytest tests/ -m "not gpu"                        # the whole CPU suite, as CI runs it
```
