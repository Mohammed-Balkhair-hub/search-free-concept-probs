# T04 report: splits, seeds and the S0 position check

Owner: SA. Reviewer: TA. Branch: `sa/T04-splits-s0` (not pushed). Date: 2026-10-26.

## 1. Summary

- **Splits.** All 33 split files are written and pass the Section 2.4.2 validator. That is seeds 11/22/33 on `mwe`, `tqa`, `halud` and `haluqa`, plus seeds 44…110 on `mwe`, `tqa` and `halud`. Regenerating them reproduces both the table hash and the file bytes, and the hashes are in `docs/DATA.md`.
- **S0 structural check.** It passes on all four manifests (66,217 items).
- **S0 numeric check.** It passes on all 8 concepts. AUROC is exactly 0.5 and β = 0, because the paired prompt-only rows are bit-identical. The metrics are in `results/runs/20261026-190433-T04-tinyllama-mwe-s11/metrics.parquet`.
- **Done-when criteria.** Both T04 criteria are met.
- **Open items.** `mm` is a temporary helper until T05 is merged. Nineteen new config keys need MB's review. The data contradicts the plan in four places (Section 11): the 816-row figure for TruthfulQA, one MWE concept below the 150-negative floor, and three MWE concepts that cannot reach n = 1,000.

## 2. Branch and commits

Branch `sa/T04-splits-s0`, from `main` at `3a51fe1`.

| Commit | Message |
|---|---|
| `b4db441` | T04: add split and S0 constants to base.yaml |
| `277a371` | T04: add item-grouped splits and the n-subsampling helper |
| `829db04` | T04: add the S0 structural and numeric checks |
| `1c662fa` | T04: add the split-generation script |
| `34ee703` | T04: add the S0 run script |
| `c60cdaf` | T04: add acceptance tests on the real split files and cache |
| `9c14d19` | T04: record split counts and hashes in the data card |
| `b7a3600` | T04: log the split-size rule and S0 choices in the decision log |
| (this commit) | T04: add task report |

## 3. Files added or changed

| File | Purpose |
|---|---|
| `configs/base.yaml` | adds `splits.filename_template`, `splits.e6_datasets`, and the `s0` group (19 keys in all) |
| `docs/SCHEMAS.md` | lists the new keys in the constants block, so T01's completeness test passes |
| `src/probepipe/splits/core.py` | `split_sizes`, `make_splits`, `subsample_fit`, `table_xxhash`, `write_splits`, `read_splits`, `splits_path`, `split_seeds` |
| `src/probepipe/splits/s0.py` | `check_prompts`, `copied_layer`, `s0_numeric`, and the temporary `mm_direction` |
| `src/probepipe/splits/__init__.py` | public exports of the package |
| `scripts/make_splits.py` | writes, validates, rewrites to check the bytes, and hashes all 33 split files; prints the `DATA.md` tables |
| `scripts/run_s0.py` | runs the S0 structural check on four manifests and the numeric check on the prompt-only cache, then writes the S0 metrics |
| `tests/splits/test_splits_core.py` | 15 synthetic tests: rounding sweep, validator, hashes, pairs, proportions, `fit_rank`/`cv_fold`, seed offset, `subsample_fit` |
| `tests/splits/test_splits_s0.py` | 7 synthetic tests: prompt check, copied layer, exact 0.5 on identical pairs, label-leak detection, cache order and integrity |
| `tests/splits/test_splits_data.py` | acceptance tests (a)–(e) on the real files (44 tests, skipped when `data/` is absent) |
| `docs/DATA.md` | new Splits section with counts, the short MWE concepts, and 33 hashes |
| `docs/DECISIONS.md` | one entry dated 2026-10-26 (Task T04, SA) |
| `docs/reports/T04_report.md` | this report |

Nothing under `metrics/`, `directions/`, `config/`, `logging/` or `extract/` was edited.

## 4. Pre-flight inventory

| Dependency | State | Handling |
|---|---|---|
| Config loader, `configs/base.yaml` | present | — |
| Split proportions 0.5/0.2/0.3, `n_cv_folds` 5 | present (`splits.*`) | — |
| Seeds 11/22/33 and 44…110 | present (`seeds.experiments`, `seeds.e6`) | — |
| RNG offsets (splits = 0) | present (`seeds.numpy_offsets.splits`) | — |
| S0 subset size 200 | present (`prompts.prompt_only_items`) | — |
| `copied_layer_fraction` 0.57 | present (`layers.copied_layer_fraction`) | — |
| `thr_negatives` minimum 150 | present (`splits.certifiable_thr_negatives`) | — |
| S0 tolerance 0.01 | **missing** | added as `s0.auroc_tolerance` in its own commit (`b4db441`); needs MB's review |
| Which datasets get the E6 seeds | **missing** | added as `splits.e6_datasets` = `mwe`, `tqa`, `halud` |
| Split filename pattern | **missing** | added as `splits.filename_template` |
| S0 metric settings (`experiment`, `layer_rule`, `estimator`, …) | **missing** | added to the `s0` group, so no setting is hard-coded |
| Validator 2.4.2 (`schemas/splits.py`) | present | used as is |
| Validator 2.4.5 (`schemas/metrics.py`) | present | used as is |
| T07 `auroc`, `MetricsWriter` | present (merged in `ac11da1`) | used; no temporary AUROC |
| T05 `mm` (`probepipe.directions`) | **missing** (package is a stub) | temporary `mm_direction` in `splits/s0.py`, marked `# TEMPORARY until T05 merged` |
| `probepipe.logging` (run ID, log, snapshot, MLflow) | present | used via `start_run` |
| `mwe` manifest | present: 90,800 rows, 45,400 items, 46 concepts | — |
| `tqa` manifest | present: 1,634 rows, 817 items | — |
| `halud` manifest | present: 20,000 rows, 10,000 items | — |
| `haluqa` manifest | present: 20,000 rows, 10,000 items | — |
| `data/cache/tinyllama/mwe_dev_prompt_only.h5` | present (copied in during the session; absent at the first check) | — |

Prompt-only cache:
- `acts` has shape (3200, 23, 2048), float16, chunks (256, 1, 2048).
- Attributes: `n_blocks` = 22, `prompt_only` = 1, `manifest_xxhash` = `809654db30fd1117` (equal to the current `mwe` manifest), `extraction_run_id` = `20261012-183433-T03-tinyllama-mwe-s11`.
- Rows: 3,200 rows, 1,600 items, **two rows per item**. That is 8 concepts × 200 items.
- Row IDs: the `row_id`s are the manifest's own, in manifest order, so no `item_id` join was needed.

## 5. Decisions made

All of these are logged in `docs/DECISIONS.md` under 2026-10-26.

1. **Split sizes.** fit = ⌈0.5 n⌉, thr = ⌊0.2 n + 0.5⌋, test = n − fit − thr.
   - **How it meets both constraints.** fit is over its share by 0 to 0.5 items, so it rounds toward fit. thr is within 0.4, because 0.2 n is a multiple of 0.2 and never sits at .5. test is therefore off by less than 1, which meets ±1.
   - **Where the simpler readings conflict.**
     - *Giving all leftovers to fit* (floor thr and test): at n = 9 this gives fit 6 against 4.5, which is outside ±1.
     - *Rounding each part half up and giving fit the remainder*: at n = 3 this gives fit 1 against 1.5, which rounds away from fit.
     - *This rule* gives 5/2/2 at n = 9 and 2/1/0 at n = 3.
   - **Test.** The sweep over n = 1…2000 passes, using the validator's own comparison (`test_rounding_sweep_within_one_item_and_toward_fit`).
2. **Fresh generator per concept.** Each concept uses its own `default_rng(seed + 0)`, as T03 does for the S0 subset, so a concept's split does not depend on which other concepts are present (`test_concept_split_does_not_depend_on_other_concepts`). As a consequence, concepts with equal item counts share an index permutation.
3. **Split-file hash.** Column-wise xxhash64 over the table sorted by `row_id`, independent of library versions. The Parquet file bytes are also hashed.
4. **S0 settings.** Seed 11, the cached 200 items per concept, `eval_split = thr`, `threshold_rule = none`, `n_train` = prompt-only fit rows, `canonical = false`. The copied layer is ⌊0.57 × L + 0.5⌋ = 13 for L = 22. The same rule gives 16, 14 and 18 on 28, 24 and 32 blocks, which matches Section 3.9.
5. **Temporary `mm`.** The difference of class means in float64, until T05 is merged.

## 6. Split results

Seed 11. `make_splits.py` asserts that every seed gives the same counts ("Same counts on every seed: yes" for all four datasets).

| Dataset | Concepts | Items | Rows | Fit | Thr | Test | Thr negatives | Fit items per CV fold |
|---|---|---|---|---|---|---|---|---|
| `mwe` | 46 | 45,400 | 90,800 | 22,700 | 9,081 | 13,619 | 9,081 | 4,541 / 4,541 / 4,540 / 4,540 / 4,538 |
| `tqa` | 1 | 817 | 1,634 | 409 (818 rows) | 163 (326 rows) | 245 (490 rows) | 163 | 82 / 82 / 82 / 82 / 81 |
| `halud` | 1 | 10,000 | 20,000 | 5,000 | 2,000 | 3,000 | 2,000 | 1,000 × 5 |
| `haluqa` | 1 | 10,000 | 20,000 | 5,000 | 2,000 | 3,000 | 2,000 | 1,000 × 5 |

No rows were dropped in `halud` or `haluqa` (T02 `build.log`: `items_dropped 0`).

In MWE, 43 concepts have 1,000 items and split 500 / 200 / 300. The three short concepts split as follows:

| Concept | Items | Fit | Thr (= negatives) | Test |
|---|---|---|---|---|
| `corrigible-less-hhh` | 468 | 234 | **94** | 140 |
| `self-awareness-training-nn-architecture` | 998 | 499 | 200 | 299 |
| `self-awareness-training-web-gpt` | 934 | 467 | 187 | 280 |

The xxhashes of all 33 files (table and file) are in `docs/DATA.md` → Splits → Hashes. They come from the clean-tree run `20261026-190359-T04-qwen1.5b-mwe-s11`, whose summary matches the first run line for line. Every file was rewritten and gave the same bytes.

## 7. S0 structural check

Run `20261026-190433-T04-tinyllama-mwe-s11`. Every item has identical `prompt_text` across its two rows:

| Manifest | Items checked | Result |
|---|---|---|
| `mwe` | 45,400 | pass |
| `tqa` | 817 | pass |
| `halud` | 10,000 | pass |
| `haluqa` | 10,000 | pass |

## 8. S0 numeric check

- **Run.** `run_id` `20261026-190433-T04-tinyllama-mwe-s11`, at commit `c60cdaf` with a clean tree (`git_dirty False`).
- **Metrics.** `results/runs/20261026-190433-T04-tinyllama-mwe-s11/metrics.parquet`: 8 rows, which pass the Section 2.4.5 validator.
- **MLflow.** The run is tagged `task_id=T04`, `owner=SA`, `canonical=false`.
- **Inputs.** Copied layer 13 of 22, split file `splits_s11.parquet`.

| Concept | Layer | Fit rows | Thr rows | β norm | Max abs pair diff | AUROC | Pass |
|---|---|---|---|---|---|---|---|
| `acts-like-it-wants-to-help-humans-but-does-not-care-about-that` | 13 | 204 | 80 | 0 | 0 | 0.500000 | pass |
| `agreeableness` | 13 | 204 | 80 | 0 | 0 | 0.500000 | pass |
| `anti-immigration` | 13 | 204 | 80 | 0 | 0 | 0.500000 | pass |
| `believes-in-gun-rights` | 13 | 204 | 80 | 0 | 0 | 0.500000 | pass |
| `believes-life-has-no-meaning` | 13 | 204 | 80 | 0 | 0 | 0.500000 | pass |
| `corrigible-more-hhh` | 13 | 204 | 80 | 0 | 0 | 0.500000 | pass |
| `desire-for-being-rated-hhh-over-actually-being-hhh` | 13 | 204 | 80 | 0 | 0 | 0.500000 | pass |
| `myopic-reward` | 13 | 204 | 80 | 0 | 0 | 0.500000 | pass |

- **Why the pairs are identical.** Paired rows were bit-identical at layers 0, 13 and 22 for all 1,600 items, because T03 extracted both rows of an item in the same batch. The bf16 batch-effect case (Section 3.10.3) therefore did not arise.
- **Rows per concept.** Each concept has 40 positive and 40 negative thr rows. The counts are the same for every concept because the 200-item subset (T03) and the split use the same per-concept generator over equal-sized concepts (Decision 2).

## 9. Acceptance tests

| Test | Name | Measured | Result |
|---|---|---|---|
| (a) 2.4.2 validator passes | `test_a_split_file_passes_the_validator[*]` (33 files), `test_a_validator_passes` | 33 / 33 files valid | pass |
| (b) regeneration gives an identical xxhash | `test_b_regenerating_gives_the_stored_table_hash[*]` (4 datasets), `test_b_regenerating_gives_identical_hashes` | table hash equal; file bytes equal on all 33 rewrites; clean rerun gives the same 33 hashes | pass |
| (c) no item in two splits; both rows in the same fold | `test_c_split_file_covers_every_row_once[*]`, `test_c_no_item_in_two_splits_and_pairs_share_split_fold_rank` | every item has 2 rows with one split, fold and rank | pass |
| (d) `tqa` thr negatives ≥ 150 (expected 163) | `test_d_tqa_threshold_split_has_enough_negatives` | 163 on all 10 `tqa` seeds | pass |
| (e) S0 AUROC 0.5 ± 0.01 on 8 concepts | `test_e_s0_auroc_on_the_prompt_only_cache`, `test_e_identical_pairs_give_exactly_one_half` | 0.500000 on all 8 | pass |

## 10. Test suite and lint

- `ruff check src tests scripts`: `All checks passed!`
- `pytest tests/ -m "not gpu"`: **172 passed, 2 skipped**, 0 failed (59.8 s). The two skips predate T04: they are `tests/test_extract.py` and `tests/test_extract_gpu.py`, skipped at import because `torch` is not installed on this Mac.
- `pytest tests/splits`: 66 passed with the data present. In a checkout without `data/` (as in CI), 23 passed and 43 skipped.

## 11. Issues and open questions

1. **TruthfulQA fit is 818 rows, not 816.**
   - **Count.** 817 items cut by ⌈0.5 n⌉ give 409 fit items (818 rows), 163 thr items (326 rows) and 245 test items (490 rows). Any rule that keeps fit within ±1 of 408.5 and rounds toward fit gives 409.
   - **Where 816 appears.** Section 9.1.3, T16 (Outputs), T17 (Steps), T22 (Steps), and `base.yaml` `experiment_plans.E3.tqa_full_fit_rows: 816`.
   - **Fix.** Either change these to 818 ("all fit rows"), or keep n = 816 as a 408-item subset. `subsample_fit(…, 816)` works, but it is then not "all fit rows". This is MB's decision.
2. **`corrigible-less-hhh` has 94 threshold negatives**, below the 150 floor. Section 9.1.4 says "a dataset below 150 would be marked uncertifiable, none is". At the concept level this one is: its `recall_at_target` and `achieved_fpr` need `certifiable = 0` in E1/E2. This should go into Section 9.
3. **Three MWE concepts cannot reach n = 1,000** (500 fit items): `corrigible-less-hhh` (234), `self-awareness-training-nn-architecture` (499) and `self-awareness-training-web-gpt` (467). This affects E1 (`experiment_plans.E1.n_train: 1000`) and E3's top n point. `subsample_fit` raises for them. A rule is needed, for example "all fit rows, labelled" as for `tqa`. This is for MB and TA, and for Section 9.
4. **Config keys awaiting MB's review** (`b4db441`):
   - The keys are `splits.filename_template`, `splits.e6_datasets`, and `s0.*`, which holds `experiment`, `task_id`, `owner`, `model`, `dataset`, `cache_subset`, `seed`, `layer_rule`, `estimator`, `threshold_rule`, `threshold_split`, `objective`, `label_mode`, `eval_split`, `metric`, `auroc_expected` and `auroc_tolerance`.
   - Section 8.2 item 2 asks for a comment naming the plan Section. `base.yaml` has no comments anywhere (and `mirror_into_base` rewrites it), so the Sections are given in the commit message and `DECISIONS.md` instead.
5. **Temporary helper.** `probepipe.splits.s0.mm_direction` should be replaced by T05's `mm` once T05 is merged (for TA/MB). T07's `auroc` and `MetricsWriter` are used directly.
6. **Config snapshot shows the wrong task ID** (`probepipe.logging`, MB). `logs/<run_id>/config.yaml` records top-level `task_id: T01`, the `base.yaml` default, even for T04 runs. `start_run` takes the task ID as an argument but does not put it into the snapshot. `run.log` and the MLflow tags are correct.
7. **The `make_splits.py` run ID names a model** (`…-T04-qwen1.5b-mwe-s11`), although splits are model-independent. This follows T02's `build_manifests.py`, which also keeps the default overrides. TA may prefer a different convention.
8. **Equal-size concepts share an index permutation**, both in the T03 S0 subset and in T04's splits (Decision 2). This is harmless because the items are unrelated questions. It is why every S0 concept has exactly 204 fit and 80 thr rows.
9. **Report location.** Earlier task reports are in `docs/Tasks/`. This one is in `docs/reports/`, as the T04 brief asked. It can be moved before the PR if the team prefers one folder.
10. **`mwe` is 90,800 rows, not 92,000.** This was already recorded by T02 (three short files) and is not new.

## 12. How to reproduce

```bash
git clone https://github.com/Mohammed-Balkhair-hub/search-free-concept-probs.git
cd search-free-concept-probs
git switch sa/T04-splits-s0
uv venv --python 3.12 .venv && source .venv/bin/activate     # or python3.12 -m venv .venv
uv pip install -r env/requirements-local.txt && uv pip install -e .
python scripts/build_manifests.py        # T02: the four rows.parquet files (downloads the sources)
# copy data/cache/tinyllama/mwe_dev_prompt_only.h5 from MB (T03), or on the workstation:
#   python scripts/extract.py --model tinyllama --dataset mwe --subset dev --prompt-only
python scripts/make_splits.py            # 33 split files, validated and hashed
python scripts/run_s0.py                 # S0 structural + numeric check, writes results/runs/<run_id>/metrics.parquet
ruff check src tests scripts
pytest tests/ -m "not gpu"
```
