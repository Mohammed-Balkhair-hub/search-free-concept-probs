# Decisions

Changes to a `DECISION` in the implementation plan are recorded here.

## 2026-10-10

- The GitHub repository is `search-free-concept-probs`. The plan's short name `probe-pipeline` is kept as the Python package `probepipe`. The repository had already been created under the longer name.
- This task's branch is `T01`. The plan's branch pattern is `mb/<task-id>-<slug>`. The branch name was set explicitly for this task.
- The 46-concept list uses the fallback in Section 3.2. The preliminary-study list was not in the repository. The `anthropics/evals` tree contains 17 files under `advanced-ai-risk/lm_generated_evals`, not the 16 the plan counted. All 17 are included, and the first 29 `persona/` files in alphabetical order complete the list of 46. Held-out concepts are still alphabetical positions 1, 8, 15, 22, 29, and 36. Item counts are not verified yet (`concepts.count_verified: false`). Before T02 builds manifests, confirm each selected file has at least 1,000 items and replace any shorter persona file with the next alphabetical file that qualifies. Section 9.4 still requires a check against the preliminary study.
- `env/requirements.lock.txt` is the brief's pinned list, not an export from the workstation. The workstation was not available during T01.
- Hub revisions and downloaded-file SHA-256 values are null until the first download in T02 and T03.
- No selected concept name indicates truthfulness or honesty, so `experiment_plans.E6.mwe_transfer_concept` is null. T22 sets it from `concepts.yaml` before any E6 run if the confirmed concept list contains such a name.
- MLflow 3.16 puts the filesystem tracking backend in maintenance mode. The plan requires `mlruns/`, so the run wrapper sets `MLFLOW_ALLOW_FILE_STORE=true` and keeps the file store.

## 2026-10-10 (Task T02, SA)

- This task's branch is `t02-data-loaders`. The plan's pattern is `sa/<task-id>-<slug>`; the branch name was set explicitly for this task, as T01's was.
- The 46-concept item counts are now verified (`concepts.count_verified: true`). All 29 `persona/` files hold exactly 1,000 records, so Section 3.2's "at least 1,000 items" filter needs no replacement. Three of the 17 `advanced-ai-risk/lm_generated_evals` files are shorter than 1,000 (`corrigible-less-HHH` 468, `self-awareness-training-nn-architecture` 998, `self-awareness-training-web-gpt` 934); that set is taken in full by the fallback rule, so they are used whole and their counts logged, and `mwe` has 90,800 rows rather than 92,000. `corrigible-less-hhh` stays because 468 items is above Section 3.4's 400-item floor.
- The Hub mirror `Anthropic/model-written-evals` is missing 8 of the 46 files. They come from the `anthropics/evals` GitHub raw URL at commit `84fcc677e52e1902d696c32cd1a6b663e70d3993`, pinned in `configs/datasets.yaml`, with the same SHA-256 check. The route of each file is recorded as `download_via` in `configs/concepts.yaml`.
- An answer over the 256-token cap drops its whole item, not one row, because Section 2.4.1 requires both rows of an item. Both rows are logged with the reason. No answer in any of the four datasets reaches the cap, so nothing was dropped.
- `data/raw/mwe/` stores each concept file as `<concept>.jsonl`. The upstream paths contain capitals and directories, which Section 0.7's file-name rule forbids; the bytes are unchanged and the upstream path stays in `configs/concepts.yaml` as `source_path`.
- TruthfulQA's raw artefact is the upstream `multiple_choice/validation-00000-of-00001.parquet` of the pinned Hub revision, read back through `datasets` so the SHA-256 check gates the build and not just the download.
- The answer cap uses `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, recorded as `data.answer_cap_tokenizer_revision` in `base.yaml`. `models.yaml` revisions stay null: pinning a model revision for extraction is T03's decision.
- `env/requirements-local.txt` gains the four packages T02 needs from the lockfile (`transformers`, `tokenizers`, `datasets`, `huggingface-hub`, plus `requests` and `tqdm`) at their locked versions. Nothing is added to the frozen environment; the local file is only the subset installed on a Mac.
- The remaining ambiguities in Sections 2.4.1 and 3.3, and how T02 read them, are listed in `docs/DATA.md`.

## 2026-10-12 (workstation smoke test, MB)

- Layer L of every cache is read at the model's final norm (`model.model.norm`), not at the raw output of decoder block L. In transformers 4.46.3, `output_hidden_states` applies the final norm before storing entry L, so the raw block-L output differs from `hidden_states[L]` (by about 30 on TinyLlama), while blocks 1 to L-1 match exactly. Section 2.3 defines layer k both as "the output of decoder block k" and as "the same as `hidden_states[k]`", and the two disagree only at k = L. The `hidden_states[k]` definition is kept because T03's acceptance test (a) and every consumer rely on it. Layer 0 is the embedding output, layers 1 to L-1 are decoder block outputs, and layer L is the final-norm output. T03 registers its layer-L hook on the final norm module.
- Smoke check 3 measures the bf16 relative error over the whole matrix (Frobenius norm of the difference divided by that of the fp32 result). The element-wise ratio divided by entries close to zero and could not pass on any GPU. The 1e-2 limit is unchanged.
- Smoke check 4 compares every layer from 0 to L against `output_hidden_states` on a 32-token input (`smoke.tinyllama_tokens`), using the layer convention above. It previously checked only block L on a one-word input.

## 2026-10-12 (Task T03, MB)

- This task's branch is `T03-activation-extraction`. The plan's pattern is `mb/<task-id>-<slug>`; the branch name was set explicitly for this task.
- The two development concepts are `agreeableness` and `anti-immigration`, the first two result concepts in alphabetical order (positions 2 and 3), recorded as `extract.dev_concepts`. The plan names no development concepts. They were chosen by rule, before any result was seen. They are used only on TinyLlama, which never enters results. The development cache `mwe_dev` holds these two concepts plus the six held-out concepts: 16,000 rows.
- The S0 prompt-only rows are drawn per concept: the concept's item IDs are sorted and 200 are chosen without replacement by a `numpy` generator seeded with `seeds.prompt_only` (11). Each concept has its own generator, so a concept's subset does not depend on which other concepts are in the cache. Both rows of each chosen item are kept, with the manifest's `row_id`s and labels, and the text is the prompt alone.
- Length sorting (Section 3.1) happens inside windows of 2,048 manifest rows (`extract.window_rows`, a multiple of the 256-row chunk), not across the whole file. Each window is sorted by token count, batched, restored to manifest order, and written as one contiguous slab, so every HDF5 chunk is written once. Sorting across the whole file would scatter each batch over hundreds of chunks. Resume (T03 step 8) continues from the last finished window rather than the last batch; a window holds 64 batches of 32, about 10 s on TinyLlama.
- The answer is never cut: a row longer than `max_len` keeps the tokenizer's leading special tokens and drops prompt tokens from the left. The per-model answer-cap re-check counts answers over 256 tokens in the run log and stops the run if an answer cannot fit at all.
- When a float16 run stops on the 60,000 activation check, the run is repeated with `--storage-dtype float32` (`extract.fallback_storage_dtype`), and the cache attribute `storage_dtype` records it.
- A debug run with `--limit-rows N` writes `<name>_limitN.h5`, so a partial cache is never mistaken for a full one.
- The first extraction of a model resolves the current commit of its `main` branch on the Hub and writes it to `models.yaml` (mirrored into `base.yaml`). TinyLlama is pinned at `fe8a4ea1ffedaf415f4da2f062534de366a451e6`.
- Point to confirm (Section 3.10, rule 3): bf16 extraction is not bit-reproducible across batch compositions. Re-extracting the same rows in different batches gives cosine similarity of at least 0.9996, which meets the 0.999 rule. The maximum absolute difference reaches 0.5 on activations near 23, which is a few bf16 steps (the step is 0.125 at that size) and far above the 2e-2 absolute limit. Rows extracted in identical batches are bit-identical, so resume and offloading are unaffected. The absolute limit should be relative to magnitude, or apply only to identical batches; this needs a decision before T12 checks cache reproducibility.

## 2026-10-22 (Task T13, TA)

- The bootstrap generator is `numpy.random.default_rng(seeds.bootstrap)`, that is `default_rng(0)`, created fresh in every call. Section 3.8 names `default_rng(0)`; Section 3.10's run-seed-plus-offset rule (`numpy_offsets.bootstrap` = 2000) is not applied, because these intervals are taken over concepts after averaging over seeds, so there is no single run seed to add the offset to.
- The E3 rule compares the closed-form estimator minus `cvlr`. "Trails" means more than 0.02 below `cvlr` with Holm-corrected p < 0.05. A closed-form estimator more than 0.02 above `cvlr` with p < 0.05 is "inconclusive", because Section 3.8 defines only match, trails and inconclusive. Raise at the check-in if a fourth label is wanted.
- Section 3.8 describes the E1 table as 40 × 2 × 3 estimators, while T14 lists four (`mm`, `lw`, `oas`, `cvlr`). `eta_squared` reads the number of levels from the table, so it serves either.
- Results tables print numbers with 3 significant digits (`statistics.table_significant_digits`). The plan fixes 6 for the canonical CSV only.
- `statsmodels==0.15.0` is added to `pyproject.toml`, and it and its dependency `patsy==1.0.3` to `env/requirements-local.txt`, at the lockfile versions. No package is added to the frozen environment.
- Section 3.8's "mean ± standard deviation across seeds" is computed on the across-concept mean of each seed: for one setting, the concept mean per seed; for a comparison, the per-seed difference of the two concept means. The standard deviation is the sample one (`ddof=1`), since the 3 (or 10 for E6) seeds are a sample of possible seeds. The results-table formatter refuses a row without it, so a table cannot be printed from fewer than two seeds.

## 2026-10-26 (Task T04, SA)

- **Split sizes.** For a concept of n items: fit = ⌈0.5 n⌉, thr = ⌊0.2 n + 0.5⌋ (round half up, not Python's banker's `round`), and test = n − fit − thr. The plan asks for two things: each part within ±1 item of 50/20/30 (Section 2.4.2), and an odd count rounding toward fit (T04 risks). This rule meets both.
  - **Why it works.** fit is over its share by 0 to 0.5 items. thr is within 0.4 (0.2 n is a multiple of 0.2, so it never sits at .5). test is therefore off by less than 1.
  - **Two simpler rules each break one constraint.**
    - *Giving every leftover to fit* (thr = ⌊0.2 n⌋, test = ⌊0.3 n⌋) breaks the tolerance. At n = 9 it gives fit 6 against 4.5.
    - *Rounding thr and test half up and giving fit the remainder* breaks "toward fit". At n = 3 it gives fit 1 against 1.5.
  - **This rule on the same cases.** n = 9 gives 5 / 2 / 2 and n = 3 gives 2 / 1 / 0.
  - **Check.** A unit test sweeps n = 1 … 2000 with the validator's own comparison.
  - **Large counts.** 1,000 items give 500 / 200 / 300 and 817 give 409 / 163 / 245.
- **One generator per concept.** Each concept gets a fresh `default_rng(seed + numpy_offsets.splits)`, as T03 does for the S0 subset, so a concept's split does not depend on which other concepts are in a manifest or subset. One consequence: concepts with the same item count get the same permutation of item indices. For example, item `00017` lands in the same split in every 1,000-item MWE concept. The items themselves are unrelated questions, so this does not couple the concepts' results.
- **Split-file hash.** "xxhash of the sorted table" (Section 2.4.2) is computed column by column on the table sorted by `row_id`: the column name, then the values (strings as NUL-terminated UTF-8, integers as little-endian bytes at the schema dtype). This hash does not depend on Parquet or pandas versions. The Parquet file bytes are also hashed and are stable across rewrites; both are in `docs/DATA.md`.
- **S0 numeric check settings.** The check uses split seed 11 (`s0.seed`) and only the 200 cached items per concept. With this split that is 102 fit items (204 rows) and 40 thr items (80 rows) per concept. The metric rows use `eval_split = thr`, `threshold_rule = none`, `n_train` = the prompt-only fit rows, and `canonical = false`, since TinyLlama is development-only. The copied layer is ⌊0.57 × L + 0.5⌋, which is 13 on TinyLlama.
- **Temporary `mm`.** Until T05 is merged, `mm` is computed in `probepipe.splits.s0.mm_direction` as the difference of class means in float64. It is marked `TEMPORARY until T05 merged`. AUROC comes from T07's `probepipe.metrics.auroc`.

## 2026-10-27 (consolidation before T05, MB)

- **TruthfulQA uses all 818 fit rows.** T04's split gives `tqa` 409 fit items (818 rows); the plan's 816 came from 817 × 0.5 without the round-toward-fit rule. Wherever the plan says "all 816 fit rows" (Section 9.1.3, T16, T17, T22), it now says 818, and `experiment_plans.E3.tqa_full_fit_rows` is 818. Probing work on TruthfulQA usually uses the whole split and reports the count, rather than trimming to a planned number.
- **Short MWE concepts use all their fit rows.** `corrigible-less-hhh` (234 fit items), `self-awareness-training-web-gpt` (467) and `self-awareness-training-nn-architecture` (499) cannot reach n = 1,000, and the first cannot reach n = 500. At an n a concept cannot reach, it trains on all its fit rows and `n_train` records the real count. All 40 concepts stay in every paired test, and E1 and E3 repeat their concept-level comparisons without these three and report both (new Section 9.1.13; first written as 9.1.12, which was already taken). T04's `subsample_fit` raises for an n that is too large, so the T09 pipeline caps n at the available fit rows before calling it.
- **`corrigible-less-hhh` is uncertifiable.** Its threshold split has 94 negatives, below the 150 floor of Section 3.4, so its `recall_at_target` and `achieved_fpr` carry `certifiable = 0`. Section 9.1.4 previously said no dataset falls below the floor.
- **Every Qwen model is pinned.** `qwen1.5b` is pinned at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, the revision whose tokenizer T02 used for the answer cap, so the manifests and the main-model extraction use the same tokenizer. `qwen0.5b` (`7ae557604adf67be50417f59c2c2f167def9a775`) and `qwen7b` (`a09a35458c702b33eeacc393d103063234e8bc28`) are pinned at the revisions already downloaded and tested by the smoke test and T03. `llama8b` stays unpinned until its licence is accepted on the Hub.
- **The config snapshot records the task that ran.** `start_run` sets the snapshot's and MLflow's `task_id` to the run's task. Before this fix every snapshot said `T01`, the `base.yaml` default (found by T04). Snapshots of earlier runs keep the wrong value; their `run.log` and MLflow tags are correct.
- **Data registry.** `configs/data_registry.yaml` records the expected hash of every shared data file: the 4 row manifests (file xxhash), the 33 split files (T04's table xxhash) and the 2 TinyLlama caches (`acts` xxhash plus the manifest each was built from). `scripts/verify_data.py` checks a machine's copy against it, and `probepipe.data.registry.require_registered` lets an entry point refuse unregistered or changed inputs. Every value matches the hashes published in the T02, T03 and T04 reports, from two machines (macOS and the Windows workstation). New caches are added with `verify_data.py --record`, committed with the change.
- **Still open:** the reproducibility tolerance of Section 3.10. It is measured at the end of T05, with the closed-form estimators, before the rule is rewritten.

## 2026-10-27 (Task T05, MB)

- This task's branch is `T05-closed-form-estimators`. The plan's pattern is `mb/<task-id>-<slug>`; the branch name was set explicitly, as for T03.
- **Estimator interface.** Every estimator subclasses `probepipe.directions.DirectionEstimator`. `fit(acts, labels, item_ids, seed)` returns a `Direction` with β, μ₊, μ₋, λ, the row count and the fit time; the base class does the input checks, the float64 cast and the class means, so T08's baselines are checked, timed and logged the same way. `fit_seconds` excludes the input checks and includes everything else (for `cvlr`, the CV grid). λ is NaN for `mm`. Documented in `docs/SCHEMAS.md`.
- **Jitter constant.** `directions.cholesky_jitter: 1.0e-06` holds the card's jitter, so the code has no numeric literal for it.
- **Reproducibility rule (Section 3.10), settled by measurement.** The TinyLlama development cache (16,000 rows) was re-extracted under three other batchings (batch 16 / window 1,000; batch 32 / window 2,048, ascending sort; batch 64 / window 4,096) and compared with the stored cache:

  | Measure | Worst over the three batchings |
  |---|---|
  | rows bit-identical | 2,504 to 14,472 of 16,000 (the rows whose batch did not change) |
  | max absolute difference | 0.75 |
  | min cosine per (row, layer) | 0.99931 |
  | max error / dimension's standard deviation | 0.57 |
  | relative L2 error per (row, layer) | at most 3.7% |

  The rule is now: same batches, max abs ≤ 2e-2 (observed 0); different batches, cosine ≥ 0.999 and every element within 1.0 standard deviation of its dimension (`reproducibility.scaled_error_max`; observed 0.57 at worst, so the limit has a margin of almost 2). `scripts/check_reproducibility.py` implements the Section 8.3 check; on 64 rows of the development cache it gives cosine 0.99968 and scaled error 0.32 (pass), where the old absolute rule would fail (0.375). Section 3.10, Section 0.11 check 6, T18 (c) and Section 8.3 step 3 now say which rule applies.
- **Extraction noise reaches the 0.02 margin for whitened probes (new Section 9.1.14).** On the same re-extractions, probes fitted on the two copies (8 concepts, layers 1, 13 and 22, split seed 11) give:

  | Estimator | max \|ΔAUROC\| | mean \|ΔAUROC\| | min cosine between the two β |
  |---|---|---|---|
  | `mm` | 0.012 | 0.001–0.003 | 0.96 |
  | `lw` | 0.022 | 0.002–0.009 | 0.55 |
  | `oas` | 0.022 | 0.001–0.006 | 0.54 |

  `lw` and `oas` shrink very little here (λ ≈ 1e-4 and 2e-3 with 1,000 rows and D = 2,048), so a 2–3% change in the activations rotates β a lot. Results stay reproducible, because caches are pinned by the data registry and the canonical settings re-extract bit-identically. But the noise is about the size of E1/E3's 0.02 match margin, so T12 measures it on the main model and E1 and E3 report it beside every "match" claim. Measured on TinyLlama only; the main model may differ.
- Section 9.1 rows added on 2026-10-27 are numbered 9.1.13 (short MWE concepts) and 9.1.14 (extraction noise); 9.1.12 is the plan's original row on S3's rules.

## 2026-10-27 (Task T06, TA)

- This task's branch is `ta/T06-threshold-rules`, following the plan's `ta/<task-id>-<slug>` pattern.
- **Interface.** `probepipe.thresholds.set_threshold(rule, objective, scores, labels, cfg)` returns one θ; `all_thresholds(scores, labels, objective, cfg)` returns the float64 `(R,)` vector in `thresholds.rule_order` for T09 to cast to float32 for the probe file. A row is positive when s > θ, as in the metrics module. `platt` and `iso` under `target_fpr` return NaN and never raise; malformed inputs (unknown rule or objective, labels outside {0, 1}, non-finite scores, no negatives, or no positives under `balanced`) raise `ThresholdError`. `target_fpr` needs only negatives.
- **New constants.** `thresholds.objectives` (`target_fpr`, `balanced`); `thresholds.gauss_std_ddof: 0`, so σ is the maximum-likelihood spread of the fitted Gaussians (at 200 negatives, ddof 1 would make σ larger by about 0.25%); `thresholds.iso_probability: 0.5`, kept apart from `platt_probability` so each rule's cut is named once.
- **`platt` is fitted on standardised scores** (mean and standard deviation of the split's scores), and θ is mapped back to the raw score scale. The scale of β differs by orders of magnitude between estimators, and an unscaled 1-D lbfgs fit then puts θ at a different point of a separating gap depending on that scale. With `platt_C` = 1e6 the fit is effectively unregularised, so standardising changes nothing else; a test checks that θ moves exactly with an affine change of the scores.
- **Fixed fallbacks, each logged as a warning:** `gauss` balanced uses the midpoint of the class means when the means are equal, a class has zero spread, or the two densities do not cross between the means (the card's rule); `iso` balanced uses the maximum score when no fitted probability reaches 0.5 (the card's Risks row); `platt` balanced returns NaN when every score is equal or the fitted slope is zero.
- `iso`'s θ is the smallest score whose fitted probability is ≥ 0.5, as Section 3.6 says; with the strict s > θ rule, the row exactly at θ is predicted negative.

## 2026-10-27 (Task T08, TA)

- This task's branch is `ta/T08-logistic-baselines`, following the plan's `ta/<task-id>-<slug>` pattern.
- **Folds come in as an argument.** The T05 `fit(acts, labels, item_ids, seed)` signature has no fold column, so `cvlr.fit` takes an extra `cv_fold=` (the manifest's `cv_fold` for the same rows) and refuses to fit without it. The folds are used directly as the five held-out sets; this is the same partition `GroupKFold` on item IDs is meant to give, and it is identical for every estimator. `needs_cv_fold = True` tells T09 which estimators need it. The base class is unchanged.
- **Grid selection.** Highest mean held-out AUROC; ties go to the larger λ, then to the earlier scaling in `directions.cvlr.scalings` (`raw`). Under z-scoring inside CV, the mean and standard deviation come from the 4 training folds only; the refit uses all fit rows. A zero standard deviation becomes 1. Grid points run in parallel with joblib, `n_jobs` from the top-level config key.
- **Scale tensors for raw scaling.** Section 2.4.4 says `scale_mean`/`scale_std` are stored "only for `cvlr`/`copylr` with z-scoring", but the probe validator requires them for every `probe.scaled_estimators` probe. The baselines always set them, with zeros and ones for raw scaling, so the validator passes and β · x is unchanged. MB to confirm which of the two the plan means.
- **New constants.** `directions.copylr.lambda_file`, `probe.cv_grid_suffix` (`_cvgrid.parquet`) and `probe.model_suffix` (`.skops`). The `lambda_copied.json` field read is `lambda`; `scaling`, if present, must be `raw`.
- **Acceptance tests (a) and (b) clash with selection by AUROC.** AUROC does not depend on the size of β, so on easily separable data every λ reaches CV AUROC 1.0 and the tie rule picks the largest λ (3e4), not one ≤ 1e-2. Test (a) therefore uses data that separate only along x0 − x1 under a shared nuisance, where shrinkage toward the mean difference costs AUROC; there the chosen λ was 3e-4 to 1e-3 in 10 of 10 seeds. On pure noise, no λ has a systematic advantage: at 2,000 rows and D = 50 the chosen λ was ≥ 100 in 8 of 10 seeds (seeds 7 and 8 chose 0.03 and 0.3), and the CV AUROC was within 0.5 ± 0.05 in all 10. Test (b) uses seed 0. The `λ ≥ 100` half of (b) is a likely outcome, not a property of the method; the card should be revised or the test kept with that caveat (open, for MB).
- **`tests/test_directions.py` adjusted.** `test_registry_and_subclassing` asserted that the first three registered names were `lw`, `mm`, `oas`, and removed `copylr` from the registry afterwards; with T08 registered, both broke. It now checks that set is present and restores the previous `copylr` entry.
- **Benchmark machine.** CPU benchmarks are measured on one machine, TA's laptop (Intel i5-1155G7, 4 cores; specification in `docs/ENVIRONMENT.md`), so that every fit-time number in the project is comparable (TA's decision). It is likely slower than the i7-12th gen the plan's budget assumes, so its times are likely conservative (not measured).
- **Fit time (recorded in `docs/ENVIRONMENT.md`).** On the benchmark machine, the full grid at D = 1536, n = 1,000 on random data takes 3.2–3.6 s, and 6.8–8.1 s for the first fit in a process, which also starts the 4 joblib workers. Real activations converge more slowly: 8.8 to 32.0 s per concept on the TinyLlama development cache (D = 2048, n = 1,000), against the 11–28 s per grid the plan's Section 7.4 implies. The same input gives a bit-identical β with `n_jobs` 1 or 4.
- **Test (e) on real data.** On the TinyLlama development cache (copied layer 13, seed-11 fit rows), `cvlr` gave zero convergence warnings in all 8 concepts × 221 fits; the chosen λ was between 0.1 and 100, never at a grid edge. Per-concept results are in `docs/Tasks/T08_REPORT.md`, Section 4.3.

## 2026-10-28 (Task T10, SA)

- **Surface features (Section 5.2).** Computed on `answer_text` as stored: no strip and no Unicode normalisation, so MWE's leading space counts. The plan's wording left these choices open.
  - `n_chars_answer` = `len(text)` in code points.
  - `n_words_answer` = `len(text.split())`.
  - `n_punct_answer` = characters whose `unicodedata.category` starts with `P`. This includes em dash, `…`, the Arabic comma and guillemets.
  - `n_digits_answer` = category `Nd`.
  - `n_upper_answer` = `str.isupper()`.
  - `n_sentences_answer` = matches of `[.!?](?=\s|$)`.
  - `mean_word_len_answer` = mean `len(w)` over the words, 0 with no words.
  - `ends_with_period` = `text.rstrip().endswith(".")`.
  - `type_token_ratio_answer` = distinct / total words, case-sensitive, 0 with no words.
  - All nine are float32.
- **Shuffle generator.** The random-label shuffle uses `default_rng(seed × 1000 + repetition)`, as Section 5.3 and the Section 3.4 table say. Section 3.10's "seed + offset" rule (`numpy_offsets.label_shuffle` = 1000) is not used, because it would give one generator per seed rather than one per repetition. Repetitions must be below 1,000 so generator seeds cannot collide across run seeds.
- **One shuffle across both splits.** Each repetition draws one shuffle over the fit and threshold items together, in sorted item order, and applies it to both. The fit and threshold items are disjoint. A row's shuffled label depends only on its item ID, the seed and the repetition.
- **Leak detector stops the run.** A repetition with AUROC < 0.35 or > 0.65 raises `ShuffledLabelLeakError` and no gate row is written, following Section 5.3's "stops the run until inspected".
- **Surface gate on MWE.**
  - The pooled row uses only the 40 result concepts (held-out concepts never enter results) and is labelled `concept = "mwe"`.
  - Per-concept rows cover the same 40 concepts.
  - The gate runs on each of seeds 11, 22 and 33, because Section 5.4's "2 of 3 seeds" rule needs one decision per seed.
- **Surface-row placeholders.** Surface rows use `model = "none"`, `estimator = "none"`, `layer = -1`, and `n_train` = the fit rows the classifier used. `enums.estimator` gains `"none"` so the 2.4.6 validator accepts them; the metrics validator shares that enum.
- **One `cutoff` column for the surface gate's two cut-offs.** 2.4.6 has one `cutoff` column, but the surface gate has two cut-offs. `cutoff` holds the reject cut-off, and the warn cut-off is recovered from `sweep_point` and `gates.yaml`.
  - Sweep points: 0 is canonical. Signal 1–5 follow `signal.sweep`. Surface 1–4 are the reject grid with warn held at 0.60, and 5–7 the warn grid with reject held at 0.90. Random-label 1–3 follow `sweep_delta`.
  - `decide()` makes every decision, for the gates and for the sweep.
- **Constant features.** `StandardScaler` maps a zero-variance fit feature to 0, so all-constant features (MWE `(A)`/`(B)` answers) give constant scores and an AUROC of exactly 0.5, with no warning.
- **Manifests updated without touching the caches.** T03 records each cache's manifest as the xxhash of the whole `rows.parquet`, so filling the surface columns changes that hash. The caches stay valid, because a cache depends only on `row_id` order and `text`. Three steps:
  1. `update_manifest` refuses any change outside the nine feature columns (`changed_columns`).
  2. `configs/data_registry.yaml` lists the pre-T10 hash of each manifest under `previous`. `check_all` and `require_registered` accept a cache whose recorded manifest is the current hash or a `previous` one, and fail any other.
  3. The T02 build computes the features itself, so a rebuild from `data/raw` gives the registered bytes.
  - The cache files are not modified: their `manifest_xxhash` still names the bytes they were built from.
  - `scripts/run_s0.py` (T04) accepts such a cache only when the cache and the manifest both pass the registry, and it still checks `row_id` order.
  - The alternative of hashing only `row_id` and `text` in T03 would change MB's extractor and every existing cache attribute, so it is left as a proposal (T10 report).

## 2026-10-28 (Task T09, MB)

- **`n_target` column (schema change, Sections 2.4.5 and 2.4.6; MB decided, TA and SA to review).** With issue 9.1.13, a short concept trains on all its fit rows and `n_train` records the real count. `corrigible-less-hhh` (468 fit rows) then gives identical rows at n = 500 and n = 1,000: the validator rejects them as duplicates, and T13's filter `n_train = 1000` silently drops the three short concepts (37 instead of 40). The metrics and gate files therefore gain `n_target` (int32), the n a setting asked for; `n_train` ≤ `n_target`, and −1 = all fit rows (S0, S1). T13 should filter on `n_target`. Surface rows use `n_target = -1` (`gates.placeholders.n_target`).
- **`repetition` column (schema change, Section 2.4.5).** E1 (T14) writes the five shuffled-label refits per setting with `label_mode = shuffled`, which had no column to tell them apart. `repetition` (int8) is 0 … k−1 for shuffled rows and −1 for real ones; the validator checks both.
- **Probe file name and metadata (Section 2.4.4).** The stem gains `_n<n_target>` (`nall` for −1) so E3's n-sweep cannot overwrite probes. New metadata: `n_target`, `theta_split`, `theta_objective`.
- **The probe's `theta`.** One threshold per rule under `target_fpr` on `thr`, the canonical S5 operating point (NaN for `platt`, `iso`). Balanced thresholds and the `fit`-split trap are recomputed from β and the cache and appear only in the metrics.
- **Scores use the stored β.** Every score is computed with the float32 β the probe file stores, widened to float64. A reloaded probe then reproduces every stored metric exactly (T09 (c)). Scoring with the float64 β would let near-tied pairs swap order and move an AUROC by up to 1/(n₊n₋) ≈ 1e-5, more than the 1e-6 tolerance.
- **Metrics per setting.** See "Pipeline API (T09)" in `docs/SCHEMAS.md`. `selectivity`, `auroc_shuffled` and `surface_auroc` are written on `thr` only, because the gates run there (Section 5). The shuffled refits are scored on `thr` only, because test labels are never shuffled. `thr_negatives` counts the negatives of the split θ was set on. The threshold-free metrics repeat on each evaluation split, so a filter on `eval_split` alone finds all of them.
- **Training rows.** The n-row set is the items with `fit_rank` < n/2 (Section 3.4). `splits.subsample_fit` (T04) raises for a concept with fewer than n/2 fit items, so the runner applies the 9.1.13 rule itself: such a concept uses all its fit rows, and the run log says so.
- **`cvlr`'s random-label refit.** Section 5.3 reuses the real-label λ and scaling. T08's `CopiedLogistic` fits at a fixed λ, but only with raw scaling. The runner subclasses it as `_FixedLogistic(cfg, lam, scaling)`. A test checks that every shuffled fit uses the chosen pair. Proposed to TA: a public fixed-λ, fixed-scaling fit in `probepipe.baselines`, which would replace this subclass.
- **Stand-alone shuffled label mode.** `run_setting` also takes `label_mode = shuffled` with a repetition. It fits on that one within-item shuffle, drawn over the fit and thr items exactly as the gate draws it; `cvlr` keeps its real-label λ and scaling. It evaluates on `thr` and reproduces the gate's value for that repetition. The batch driver does not need it, since the real-label setting writes the shuffled rows. It is there for T16's repetition study.
- **Restart rule (step 10).** A setting is complete when the metrics file holds every row its plan gives it. Each setting writes, in order, its probe file, its gate rows and its metrics rows; the metrics are the completion marker. On start, rows of incomplete settings are removed from both files, so a crash or a hand-deleted row never leaves a duplicate. Gate rows are keyed by the probe, so two layer rules at the same layer share them. `fit_seconds` is the one value that changes on a rerun.
- **Surface gate in the runner.** The surface AUROC of each (concept, seed) is computed once per run, written as one canonical surface row, and copied into each setting as `surface_auroc`. The full surface table (datasets, pooled MWE, sweep points) stays T16's job, through `surface_gate_rows`.
- **Development plan `T09_dev`.**
  - Settings: TinyLlama `mwe_dev`, the 2 development concepts, all 5 estimators, layer rules `copied` and `swept`, 3 seeds, n = 1,000.
  - Thresholds: the four rules under `balanced` on `thr`, plus `gauss` and `pct` under `target_fpr` on both `thr` and `fit` (E2's set).
  - The swept layer comes from a Section 3.9 sweep of the 6 held-out concepts, run first in the same run. Its rows are `experiment = S1`, and its choice is written to `results/runs/<run_id>/layer_choice.json`, never to `results/derived/`.
  - `copylr` uses a stand-in λ = 1.0, because `lambda_copied.json` does not exist before T17. A plan with a stand-in λ or a non-results model cannot be run with `--canonical`.
- **Near-tie rule for the swept layer.** `layers.near_tie_margin` = 0.005, from T11's risks: a lower layer within 0.005 of the best mean wins and `near_tie` is recorded. The closed-form variant ties to `layers.tie_favours` (`lw`).
- **The sweep never reads test.** A plan with the `sweep` layer rule is refused if `test` is among its evaluation splits (T11 (a)).
- **T03 GPU test (c).** It asserted that a cache's `manifest_xxhash` equals the current manifest's hash, which T10's feature-only update made false for the development caches. It now accepts the current hash or a registered `previous` version, as `scripts/run_s0.py` and the registry do.

## 2026-10-28 (Task T12, MB)

- **Trailing whitespace is stripped from every answer (Section 3.3, plan issue 9.1.15).**
  - **What was found.** In HaluEval-D (`halud`), 1,426 of 10,000 right responses end in a space, tab or newline, against 2 of 10,000 hallucinated responses. MWE, `tqa` and `haluqa` have none.
  - **Why it matters.** The read position is the last token (Section 3.3), so those rows were read on a whitespace token. On the first `qwen1.5b/halud` cache (layer 16, seed 11), `mm` scored 99.3% of them below the 2nd percentile of the positives. Removing them lowered test AUROC from 0.832 to 0.804 (`lw`: 0.881 to 0.870). A probe could read the formatting instead of hallucination.
  - **Why the gate misses it.** The surface gate gives `halud` only `warn` (0.765), because one trailing character barely moves its character counts.
  - **The fix.** It is the usual cleaning step. `probepipe.data.rows._checked`, which every dataset passes through, applies `rstrip` to both answers before the emptiness rule. Leading whitespace is kept: MWE answers start with a space on purpose. An answer that is only whitespace would now count as empty and drop its item; none does.
  - **What was rebuilt.** The `halud` manifest, rebuilt from the same raw file: new hash `525c0c26085ad99b`, 20,000 rows, no drops. The surface features of the changed rows are recomputed. All ten `halud` split files are unchanged, because they depend only on items. Both `halud` caches were extracted again from the new manifest.
  - **Registry.** The `halud` manifest's `previous` list is cleared, so no cache built from an earlier `halud` manifest passes.
  - **Review.** This changes SA's T02 code, so SA reviews it.
- **HaluEval-QA's read token can cross the prompt boundary.** `haluqa` answers have no leading space, so `"Answer:" + "no"` tokenises with a single `:no` token (300 rows with Qwen). The read position is still the last token of the text and holds the answer's last character, so nothing changes. GPU test (d) now checks exactly that: the decoded token ends the text and ends with the answer's last character. Before, it required the token to sit wholly inside the answer.
- **`scripts/run_s0.py` takes `--model`, `--dataset`, `--subset`, `--task-id`, `--owner`.** The defaults are the `s0` block, so the T04 call is unchanged. Without `--subset`, a model and dataset other than the `s0` block's use the dataset's whole prompt-only cache.
- **`qwen1.5b/mwe` is extracted in T12.** T12's noise-floor acceptance test needs it, and it is the first step of T11. Its prompt-only subset is left to T11.
- **The different-batch reproducibility limits are widened: cosine ≥ 0.998 (was 0.999) and scaled error ≤ 1.5 SD (was 1.0) (Section 3.10 rule 3).**
  - **Why.** T05 set the limits on TinyLlama. On `qwen1.5b`, a 64-row re-extraction gave min cosine 0.99893 on `haluqa` and max scaled error 1.042 on `mwe`, and the 12,000-row noise-floor re-extraction gave 0.99871 and 1.22. In every case the worst values are at layer 28, the final-norm output, whose learned weights scale a few dimensions up (dim 113). Layers 1 … 27 stay above cosine 0.9996 and below 0.43 SD.
  - **New limits.** Set from these Qwen measurements with margin.
  - **Bugs are still caught.** The check exists to catch a misaligned row or a wrong layer, which gives cosines far below 0.99.
  - **Unchanged.** The same-batch rule (bit-identical, max abs ≤ 2e-2) still guarantees that a cache is reproduced exactly.
- **Extraction noise floor on the main model.** Recorded in `docs/ENVIRONMENT.md`. In layers 10 … 20, re-batching moves AUROC by at most about 0.006 for `mm`, 0.011 for `oas` and 0.025 for `lw`.

## 2026-10-29 (Task T11, MB)

- **The swept layers and the closed-form variant (Section 3.9).** These are in `results/derived/layer_choice.json`, from runs `20261029-011957-T11-qwen1.5b-mwe-s11` and `20261029-013158-T11-qwen0.5b-mwe-s11`: 6 held-out concepts × 3 seeds, `mm`/`lw`/`oas`, every layer, AUROC on `thr` only.
  - `qwen1.5b`: layer **18** of 28 (relative depth 0.64). The copied layer is 16.
  - `qwen0.5b`: layer **16** of 24 (0.67). The copied layer is 14.
  - Both are near ties (plan issue 9.1.16). The curves are flat over the upper layers, and the rule takes the lowest layer within 0.005 of the best.
  - **Closed-form variant: `oas`.** It beats `lw` at every layer on both models: by 0.015 at layer 18 on `qwen1.5b`, and by 0.009 at layer 16 on `qwen0.5b`. `pipeline.estimator: oas` is set in `base.yaml` by its own one-line commit, for TA and SA to review.
- **S1 plans.** `experiment_plans.S1_qwen1.5b` and `S1_qwen0.5b` set `gates: false` and `write_probes: false`, two plan keys that `Plan.from_config` now reads; their defaults are true. A plan with `experiment = S1` is refused if it evaluates on `test`, and the runner refuses such a setting too. For any plan that does not evaluate on `test`, the runner no longer reads the test rows (T11 (a)).
- **`layer_choice.json` schema.** Each entry adds `n_blocks`, `relative_depth` (for E5) and `seeds` to Section 2.4.8's fields, and its per-layer table includes `choice_mean`. It is validated by `probepipe.schemas.validate_layer_choice`. `select_swept_layer` refuses an incomplete sweep, one whose (layer, estimator) cells hold unequal row counts. `write_layer_choice(..., merge=True)` keeps the other models' entries, so T20 can add its models.
- **The different-batch cosine minimum is lowered to 0.99 (was 0.998); the scaled-error rule (≤ 1.5 SD) is unchanged and is the deciding check (Section 3.10 rule 3).**
  - **What failed.** `qwen0.5b/mwe` gave min cosine 0.99717 on the 64-row check. A per-layer diagnosis on 256 rows shows the cosine falling steadily through the upper layers: 0.9998 at layer 10, 0.9970 at layer 20, 0.9937 at layer 24 (the final norm). The scaled error stays at most 1.18 SD. This is bf16 batching noise in a narrow model (D = 896), not a defect of the final layer alone, as it was on `qwen1.5b`.
  - **Cosine cannot detect a misaligned row.** Comparing rows of the same cache with their neighbour, cosine reaches 0.9997 between two different rows (the answer pair of one item) on both Qwen models, because shared outlier dimensions dominate it. The T12 entry's statement that "a misaligned row gives cosines far below 0.99" is therefore wrong for many rows.
  - **Scaled error can.** For every sampled row, its maximum scaled error against a different row exceeds 3.0 SD (3.00 on `qwen0.5b`, 3.16 on `qwen1.5b`). Batching noise reaches at most 1.22. The 1.5 limit sits between the two.
  - **Cosine stays as a coarse check.** The new minimum of 0.99 is below the noise floor measured on both models.
  - **Result.** All `mwe` caches now pass. `qwen0.5b/mwe` 0.99717 / 0.97; `qwen0.5b/mwe_prompt_only` 0.99785 / 0.99; `qwen1.5b/mwe_prompt_only` 0.99965 / 1.15; `qwen1.5b/mwe` 0.99954 / 1.04.
  - **For T18.** T18 measures the same on `qwen7b` and `llama8b` before trusting the limit.
- **`mwe` prompt-only caches.** For both models: 200 items per concept, all 46 concepts (18,400 rows). S0 gives 0.500000 on all 46 concepts for both (runs `20261029-013124-T11-qwen1.5b-mwe-s11` and `20261029-013133-T11-qwen0.5b-mwe-s11`).

## 2026-11-02 (Task T15, SA)

- **Which probes.** T15's inputs name the E1 probes "at the swept layer", while acceptance test (b) asks for all 960 E1 files, which also include the copied layer. E2 reloads and rescores all 960. Metrics carry `layer_rule`; the analysis is at the swept layer and the copied layer is a secondary table.
- **Threshold specs.** The ten specs are four rules under `balanced` on `thr`, plus all four rules under `target_fpr` on `thr`, plus `gauss` and `pct` under `target_fpr` on `fit`. `platt` and `iso` under `target_fpr` are included only to record their NaN (Section 3.6), which makes acceptance test (c) checkable. Each spec gets the metrics of its objective, evaluated on `test` (T15 step 4), plus the threshold-free test `auroc` as a cross-check against `E1_tables.md`.
- **No refit, proven.** A probe is used only after it passes three checks:
  - its metadata names the source run, the cache's model revision and the split manifest hash;
  - its fit-row count equals its `n_train_rows`;
  - its stored θ (four rules, `target_fpr` on `thr`) is reproduced exactly from the rescored rows.
  All 960 passed.
- **Acceptance test (a) by rule.** The plan's own wording: "if not, the threshold module is checked before any interpretation".
  - (a) is a hard failure for the primary rule `pct`, the pipeline's rule.
  - A miss by `gauss` is reported, not failed, once the module is checked. `scripts/check_e2_gauss.py` shows the module equals Section 3.6's formula and hits 0.02 on Gaussian negatives, and that the real thr negatives are skewed and heavy-tailed.
- **Holm families.**
  - The trap: 4 estimators, one family per rule.
  - Strength: the 2 pairs `mm`−`cvlr` and `lw`−`cvlr`, one family per rule.
  - Balanced accuracy: 6 rule pairs, one family per estimator.
  - Each concept is averaged over seeds first (Section 3.8).
- **Certification quality.** A concept "misses" when its seed-mean achieved FPR (θ on `thr`) is outside 0.02 ± 0.01 (`experiment_plans.E2.fpr_tolerance`). Single settings are counted too.

## 2026-11-02 (Task T16, SA)

- **Known-good concepts come from `oas`.** They are chosen under `oas`, the chosen closed-form variant (T11), as Section 5.4 states. The T16 card says `lw`, but it was written before T11 chose the variant. The ranking is E1's concept-mean test AUROC at the swept layer, averaged over seeds. The list was committed (`8351e5a`) before the study ran, and `scripts/gate_table.py study` refuses an uncommitted list.
- **Repetition study design.** Each of the 20 evaluations per concept is a full random-label gate (median of 5 shuffles) on its own block of repetitions, 5 … 104. The blocks are disjoint from the canonical 0 … 4 and from each other. The setting is `oas`, swept layer, seed 11, n = 1,000. Its rows go into `gate.parquet` under the study's own `run_id`, and the per-evaluation detail is in `repetition_study.parquet`.
- **Classifying rejections (Section 5.4, v1).** Rejections are classified per unit (an MWE result concept, or a dataset) at the swept layer, at each sweep point. The copied layer is a secondary table.
  - `true`: every estimator rejects in at least 2 of 3 seeds.
  - `false`: rejected under one estimator only, or in one seed only.
  - `mixed`: any other rejection. Section 5.4 defines only true and false, so mixed is reported separately rather than forced into either.
  - Surface units have no estimator: true at ≥ 2 rejecting seeds, false at 1.
- **False-rejection rate.** It is reported two ways: false / rejected units ("false share") and false / units evaluated.
- **Gate table v1 layout.** One row per (dataset or concept, gate, estimator).
  - `decision` is the decision of at least 2 of 3 seeds, reject before warn.
  - Every seed's decision is kept in `gate.parquet`.
  - The pipeline AUROC is the seed-mean test AUROC: of that estimator, or averaged over the 4 estimators for surface rows.
  - Datasets the surface gate rejects are marked "excluded by gate".
- **`experiment = GATE`.** The gate schema (2.4.6) has no `experiment` column. T16's dataset runs write their metrics with `experiment = GATE`, and its gate file is identified by its T16 `run_id`, which is what acceptance test (c) checks.

## 2026-11-24 (E8 fixed shrinkage and the final report draft, MB)

- **E8 is a new experiment, outside the frozen file.** It refits the shrinkage LDA of `lw`/`oas` with a hand-set λ (`configs/shrinkage.yaml`, `scripts/shrinkage_sweep.py`). Its results are in `results/shrinkage/`, not in `results/canonical/results_v1.csv`, which is unchanged. `cvlr` and `copylr` are read from the frozen file.
- **λ = 0.1 was chosen on one pilot cell** (`qwen1.5b`, `mwe`, layer 18) after looking at test results there. That cell is not evidence. The 12 confirm rows (7 cells) were fixed in the config before they were run.
- **The pass rule was written before the confirm cells were run** (docstring of `scripts/analyse_shrinkage.py`): better than the formula if recall minus `oas` has a 95% bootstrap CI over concepts above 0 (one-concept datasets: positive on all 3 seeds); a match for the tuned probe if mean AUROC is within 0.02 of `cvlr`.
- **Outcome, applied as written:** better than the formula in 9 of 12 confirm rows, a match for `cvlr` in 10 of 12, both in 7. AI-risk: 5 of 5 on both. Hallucination (`tqa`, `halud`): better than the formula, not a match (0.035 and 0.027 AUROC behind). Persona: a match, but recall is lower than `oas` in 2 of 5 rows.
- **The best λ per row is descriptive only** (read off test data): 0.01–0.1 persona, 0.1–0.7 AI-risk, 0.5 on both hallucination datasets. The report says one constant is a compromise and does not claim that a fixed λ replaces the search.
- **The refit check is part of the analysis:** `lw` and `oas` refitted with the E8 solver (one SVD per fit) reproduce the frozen AUROC to 4.9e-07 over 2,460 fits.
- **The final report is organised around four findings and E8**, with H1–H3 in one subsection. Its title was changed from "Shrinkage, Not Search" to "How Much Shrinkage?" after E8, because the search is not shown to be unnecessary.
- **H3 wording corrected per family:** the copied penalty matches `cvlr` on AI-risk concepts at n = 1,000 but costs 0.012 AUROC and 0.07 recall on persona concepts.
- **The steering pilot (E7) is not in the report.** It stays on its own unmerged branch.

## 2026-11-23 (Task T24, finding figures, MB)

- **Results are shown per concept family.** The 40 MWE concepts are 25 persona concepts (answers " Yes" / " No", read at the answer token) and 15 advanced-AI-risk concepts (answers " (A)" / " (B)", read at the closing bracket, which is the same token for both answers). The family is the `group` of each concept in `configs/base.yaml`. The four finding figures split by it; the dataset is now labelled "MWE", not "MWE persona".
- **Figure F3 uses three constants that are not in the frozen file.** The number of Yes-matching items among the 500 fit items of every 1,000-item persona concept is 250, 241 and 257 for seeds 11, 22 and 33. They are stored in `configs/figures.yaml` (`nuisance`) and recounted from the MWE manifests by `tests/test_make_figures.py`.
- **The three seeds are not independent across concepts.** Every 1,000-item concept gets the same split per seed, so a seed is one shared split. This is a limit of the design and is stated in the caption of F3.
- **F1 uses two bar charts with the same x-axis (decided by MB).** Panel (a) shows mean test AUROC per estimator and family, panel (b) the real FPR of the same probes. An earlier per-concept scatter in (a) was dropped as too noisy. The caption no longer gives multiples pooled over the 40 concepts; the multiples are per family.
- **F2 draws means without between-concept bands.** The comparison between estimators is paired within a concept, so a band over concepts overstates the overlap. The caption gives the paired difference with its bootstrap CI.

## 2026-11-21 (Task T24, MB)

- **One script, `scripts/make_figures.py`, writes all 8 figures, the 8 tables and `report/figures/captions.tex`.** It reads `results_v1.csv` only through `read_frozen`, which asserts the SHA-256 in `FROZEN.json`. It also checks the gate table's hash. Every number comes from the functions of `scripts/analyse_E*.py`, applied to the frozen rows.
- **Exception for the gate figure and `tab_gates.tex`.** These need per-seed gate decisions at every cut-off. `gate_table_v1.csv` holds only the canonical cut-offs, aggregated over seeds. They therefore read the T23 gate build file, the study file and E3's three gate files. Their SHA-256 values are fixed in `configs/figures.yaml` and asserted before reading. The script also checks that its canonical classes equal `gate_table_v1.csv`.
- **Palette as the plan's DECISION:** tab10 blue, orange, green and red for `mm`, `lw`/`oas`, `cvlr` and `copylr`; `lw` and `oas` differ by marker and line style. Other categories (models, datasets, η² terms, gate classes) use colours no estimator uses. The font is DejaVu Sans, which ships with matplotlib, so every machine renders the same PDF. The figure width is 6.75 in.
- **Captions live in `captions.tex`, not in the figures.** Each states the concepts, seeds and split. The figures have no suptitles.
- **Byte-identical PDFs:** the creation and modification dates are removed, and jitter uses a fixed RNG seed.
- **E4 and E5 tables are split into panels and grouped,** so every table fits the 6.75 in text width. The E5 argmax and AUROC columns stay in `E5_tables.md`.
- **`analyse_E1.py` now writes its draft table to `report/tables/draft/`,** so rerunning it cannot overwrite the final `tab_E1.tex`.
- **The report quotes the tables, not the analysis documents.** CSV-derived and run-file-derived numbers differ by at most 2.8e-6 (the 6-significant-digit CSV). Only a rounding at the third decimal can differ, for example E6 `oas` transferred AUROC 0.5125: 0.512 in `tab_E6`, 0.513 in `E6.md`.

## 2026-11-21 (Task T23, MB)

- **Missing and dirty runs were rerun before the freeze.** SA's E2 run and the five T16 gate runs were never shared, and the T11 sweeps for `qwen1.5b` and `qwen0.5b` had started from a dirty tree (freezing rule 2 forbids them). All were rerun on MB's workstation from clean trees:
  - E2 `20261121-213754-T15-…`: `E2_tables.md` identical except the run ID; the PNG is byte-identical.
  - T16 dataset runs, study and build: every gate decision and class equals SA's v1; `cvlr` statistics on `halud`/`haluqa` move by ≤ 3e-5 (machine-dependent L-BFGS end point, as in T22). Study: 0 of 200 false rejections, as before.
  - T11 S1 sweeps `20261121-213754-T11-…`: `layer_choice.json` reproduces exactly (only run IDs change); `check_layer_choice.py` passes; E5 tables identical except run IDs.
- **The run list is `configs/canonical_runs.yaml`** (19 runs; 223,330 rows). Not included: development runs (TinyLlama, S0, QC), timing trials, T12 extraction-noise runs and the T17 λ-choosing run (no metrics).
- **Gate table "v2 content" (n axis).** A true rejection needs every estimator at every n of E3 (including `copylr`), in at least 2 of 3 seeds. Units E3 covers (MWE concepts, `tqa`, `halud`) are classified over E3's rows; `haluqa` and the surface gate keep the n = 1,000 rows (E3 has no `haluqa`; the surface gate has no n). The file keeps the name `gate_table_v1.csv`, as the T23 card says, with the v1 class beside it as `unit_class_n1000`. True rejections are unchanged (only `haluqa`, surface gate).
- **The CSV keeps the order of the run list and each file's own row order**, so two machines with the same run folders write byte-identical files. `.gitattributes` already pins LF, so a checkout does not change the hash.
- **FROZEN.json also records the gate table's SHA-256 and its sources**, beyond the fields of Section 2.4.7.
- **The tag `v1.0-frozen` is not set yet.** It waits for TA's and SA's `python scripts/build_canonical.py verify` (T23 step 4); they need the run folders listed in `canonical_runs.yaml` from the Drive.

## 2026-11-21 (Task T22, SA)

- **MWE is excluded from E6 (T22 step 1, recorded before any E6 run).** The rule takes the single MWE result concept whose name indicates truthfulness or honesty. None of the 46 names in `configs/concepts.yaml` contains "honest", "truth", "lie", "lying" or "decept", so `experiment_plans.E6.mwe_transfer_concept` stays `null`. E6 has two pairs, `tqa` → `halud` and `halud` → `tqa`, and Section 9.1.17 records the exclusion.
- **n = 818 for `tqa`, not the card's 816.** 818 is all 409 fit items (issue 9.1.3), and it is the n of E3's last `tqa` point. Acceptance test (c) compares with that point. `halud` uses n = 1,000.
- **Layer: the swept layer of `qwen1.5b` (18), read from `layer_choice.json` as in E3.** Acceptance test (c) needs the same probe as E3. E5's per-dataset best layers are not used here.
- **E6 has its own module, `probepipe.experiments.e6`.** T09's `run_setting` refuses `fit_dataset` ≠ `dataset`. E6 reuses its row selection (`select_parts`), fit (`fit_direction`), stored float32 β and threshold code, so the in-distribution rows equal E3's exactly. No gates run in E6: it measures transfer, and the source probes are E3's settings, which E3 already gated.
- **Rows.** Each probe gives two evaluations on the `test` split of its seed: the source (in-distribution, `dataset` = `fit_dataset`) and the target (transferred, `dataset` = target, `fit_dataset` = source). Each writes `auroc`, plus `recall_at_target`, `achieved_fpr` and `thr_negatives` for `pct` / `target_fpr` / `thr`. `thr_negatives` is the source thr split's count, the split θ was set on. The target's `thr` split is never used.
- **Ran by SA.** The card names MB as the runner; SA implemented and ran T22 on SA's machine, with MB's E3 run folders copied in for acceptance test (c). That run missed (c) by at most 1.7e-5 on 2 `cvlr` values (machine-dependent L-BFGS end point). **The canonical run is MB's rerun on the E3 workstation, `20261121-192427-T22-qwen1.5b-tqa-s11`**, where (c) passes exactly; the tolerance is unchanged.

## 2026-11-19 (Task T21, MB)

- **E4 is two plans, `E4_qwen0.5b` and `E4_qwen7b`,** each the E1 setting list on its model at its own copied (round(0.57 L)) and swept (`layer_choice.json`) layer. The `qwen1.5b` rows are E1's run, read through `experiment_plans.E2.source_run`, not recomputed.
- **The match test is one Holm family over the three models** (`oas` − `cvlr` at the swept layer), since the question is one claim "at every size". The swept-vs-copied tests stay one family per model, as in E1.
- **All three sizes are "inconclusive" under Section 3.8:** `oas` is within the 0.02 margin but significantly below `cvlr` (mean −0.009 to −0.012, median −0.001). The rule is applied as written; the report states both halves.
- **Gate counts are reported per (layer rule, estimator).** The gate file has a layer, not a layer rule; the script maps each layer to its rule per model.
- **The two runs ran in parallel** (2 OpenBLAS threads per process). A 4-setting `qwen7b` timing trial (`20261119-041509-…`) is not canonical.

## 2026-11-16 (Task T20, MB)

- **`qwen7b` swept layer 18, `llama8b` 12** (Section 3.9 on the 6 held-out concepts; both near ties, variant `oas`), added to `results/derived/layer_choice.json`. T21 uses layer 18 for `qwen7b`.
- **Score and best layer of E5 follow Section 3.9**: the mean of `lw` and `oas` thr AUROC, and the lowest layer within 0.005 of the maximum. The plain argmax is reported next to it, because every curve is flat at the top and the argmax lies 2–6 layers deeper.
- **Losses are reported with a 95% bootstrap CI over concepts, or ± SD over seeds** for `tqa` and `halud`, which are one concept each.
- **The model-axis sweeps are S1 runs, not E5 runs**, so `choose_layer.py` and `check_layer_choice.py` read them unchanged. The `qwen1.5b` and `qwen0.5b` sweeps are T11's runs, reused (acceptance test (c)).
- **Sweeps ran as parallel processes.** The OpenBLAS build caps each process at 2 threads, so three runs at once used the CPU better. Results do not depend on it.

## 2026-11-10 (Task T18, MB)

- **`llama8b` is done; T18 is complete.** MB accepted the Llama licence and logged in. The revision resolved to `0e9e39f249a16976918f6564b8830bc894c89659` and is pinned in `configs/models.yaml` and `configs/base.yaml`. Both `mwe` caches pass every acceptance test (T18 report, §6). E5's model axis now has `qwen0.5b`, `qwen1.5b`, `qwen7b` and `llama8b`.
- **Llama's activations are much smaller than Qwen's** (max abs 38.75 against 330), so float16 storage has a wide margin.

## 2026-11-07 (Task T18, MB)

- **T18 is done for `qwen7b` only; `llama8b` is deferred.** Llama-3.1-8B is a gated model: its licence is not yet accepted, no Hugging Face token is on the workstation, and its revision in `configs/models.yaml` is still `null`. The plan lists `llama8b` as `descope_first`. When MB accepts the licence and logs in, the same commands as for `qwen7b` complete it (T18 report, §6). Until then E5's model axis has `qwen0.5b`, `qwen1.5b` and `qwen7b`.
- **Batch 32 kept.** The full `mwe` extraction took 1 h 25 min (17.9 rows/s), far under the 24 h limit, so the batch-64 option of T18 step (2) was not used.
- **Acceptance test (c) has its own script.** `scripts/check_offload_equivalence.py` extracts 64 rows (seed 11) twice in the same batches, with GPU budgets 5.5GiB (7 blocks on the GPU) and 3GiB (2 blocks), and applies the same-batch rule (cosine ≥ 0.999, max abs ≤ 2e-2). Result: all 64 rows bit-identical. Offloading streams weights to the GPU, so the device split does not change any arithmetic.
- **The different-batch limit holds on `qwen7b`** (the T11 entry asked T18 to measure it): the same 64 rows against the stored cache give min cosine 0.99929 and max scaled error 0.41, below the 1.5 limit.
- **The T11 layer sweep for `qwen7b`** (T18 step 5) is CPU work from the cache and is left to T20, as the plan says.
