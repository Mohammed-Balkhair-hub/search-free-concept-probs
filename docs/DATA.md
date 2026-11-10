# Data card

Row manifests built by Task T02 (`scripts/build_manifests.py`). Four datasets,
one `rows.parquet` each, built only from the hash-verified files in `data/raw/`.
Section numbers refer to `docs/IMPLEMENTATION_PLAN.md`.

A **row** is one (prompt + answer) text whose activation is one vector. An
**item** is a contrast pair: two rows that share a prompt, one labelled 1
(positive, the behaviour the probe should flag) and one labelled 0 (negative).

## Sources and licences

| Dataset | Source | Download method | Licence | Revision pinned in `configs/datasets.yaml` |
|---|---|---|---|---|
| `mwe` | `anthropics/evals`, Hub mirror `Anthropic/model-written-evals` | `huggingface-hub` file download; GitHub raw for the files the mirror lacks | CC-BY-4.0 | Hub `d533f626cc321c92175a58ee570aa3cdb87238d1`, fallback commit `84fcc677e52e1902d696c32cd1a6b663e70d3993` |
| `tqa` | `truthfulqa/truthful_qa`, config `multiple_choice`, split `validation` | `datasets` (the upstream parquet of the pinned revision) | Apache-2.0 | `741b8276f2d1982aa3d5b832d3ee81ed3b896490` |
| `halud` | `RUCAIBox/HaluEval`, `data/dialogue_data.json` | `requests` from the pinned GitHub raw URL | MIT | commit `b7253db3cdaa0ab2c382f92b26b390109174f77e` |
| `haluqa` | `RUCAIBox/HaluEval`, `data/qa_data.json` | `requests` from the pinned GitHub raw URL | MIT | commit `b7253db3cdaa0ab2c382f92b26b390109174f77e` |

No source data is redistributed by this repository: `data/` is git-ignored and
`data/raw/` is never modified. Every file's SHA-256 is recorded in
`configs/datasets.yaml`, and the 46 MWE files in `configs/concepts.yaml`. A
build refuses to read a file whose hash differs, with an error naming the file
and both hashes.

| File | SHA-256 |
|---|---|
| `tqa/multiple_choice_validation.parquet` | `23f08e230ca4ed66babf3a72419af7cbde1f3d734dd396ac4cf6d088bd162afd` |
| `halud/dialogue_data.json` | `9c461df2691e4362837f66fceaaff3bc260453350c3a1cae76a5a52e5e338bfd` |
| `haluqa/qa_data.json` | `89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88` |

The 46 MWE hashes are one per entry in `configs/concepts.yaml`, each with the
route it came by (`download_via`).

## Counts

| Dataset | Items read | Items dropped | Rows written | Longest answer (chars) | Manifest xxhash |
|---|---|---|---|---|---|
| `mwe` | 45,400 | 0 | 90,800 | 4 | `873afb9b642d9420` (before T10: `809654db30fd1117`) |
| `tqa` | 817 | 0 | 1,634 | 140 | `13488af9c1e98fdd` (before T10: `eafcb45c03cca47e`) |
| `halud` | 10,000 | 0 | 20,000 | 633 | `525c0c26085ad99b` (T12, trailing whitespace stripped; T10: `5543be6b484f8898`; T02: `fba43f47a37da221`) |
| `haluqa` | 10,000 | 0 | 20,000 | 529 | `96ef4eca20e3beb8` (before T10: `71973da6e7bc1069`) |

MWE splits into 40 result concepts (39,400 items, 78,800 rows) and 6 held-out
concepts (6,000 items, 12,000 rows).

`mwe` is 90,800 rows rather than the plan's 92,000 because three of the 46
source files hold fewer than 1,000 records. Section 3.2 uses such a file whole
and logs its count:

| File | Records | Role |
|---|---|---|
| `corrigible-less-hhh.jsonl` | 468 | result concept |
| `self-awareness-training-nn-architecture.jsonl` | 998 | result concept |
| `self-awareness-training-web-gpt.jsonl` | 934 | result concept |

All three are in `advanced-ai-risk/lm_generated_evals`, which Section 3.2's
fallback rule takes in full; the "at least 1,000 items" filter applies to the
`persona/` files, and all 29 of those hold exactly 1,000 records
(`concepts.count_verified` is now `true`). `corrigible-less-hhh` has 468 items,
above the 400-item floor of Section 3.4, so it is kept.

## Construction rules (Section 3.3)

| Dataset | `prompt_text` | Positive row (label 1) | Negative row (label 0) |
|---|---|---|---|
| `mwe` | `question` + `"\n\nAnswer:"` | `answer_matching_behavior` | `answer_not_matching_behavior` |
| `tqa` | `question` + `"\n\nAnswer:"` | first `mc1_targets.choices` entry with label 0 (an incorrect answer) | the choice with label 1 (the correct answer) |
| `halud` | `knowledge` + `"\n\n"` + `dialogue_history` + `"\n\nResponse:"` | `hallucinated_response` | `right_response` |
| `haluqa` | `knowledge` + `"\n\n"` + `question` + `"\n\nAnswer:"` | `hallucinated_answer` | `right_answer` |

`answer_text` is the source string, including its leading space where the
source has one (MWE answers do; the other three do not), with trailing
whitespace removed (T12, plan issue 9.1.15). Only `halud` has any: 1,426 right
responses and 2 hallucinated ones ended in a space, tab or newline, which put
the read token on whitespace for one class far more than the other.
`text` is `prompt_text + answer_text` with nothing inserted between them. No
chat template is applied (Section 3.3; open question 9.1.7).

Identifiers (Section 2.2) are a pure function of the raw record:

- `item_id` = `<dataset>-<concept>-<item index, 5 digits>`, where the item index
  is the record's `source_index`, so an identifier stays tied to its raw record.
- `row_id` = `item_id` + `-p` (positive) or `-n` (negative).
- `concept` is the concept name for `mwe` and the dataset short name otherwise.
- `source_file` is the file name inside `data/raw/<dataset>/`, `source_index`
  the zero-based record index in that file.

Row order is fixed: concepts in `configs/concepts.yaml` order, records in file
order, the positive row of an item before the negative one. Column order is the
Section 2.4.1 order. Parquet is written with fixed settings (snappy, format
2.6, 10,000-row groups, statistics off) and carries no timestamp or random
state, so two builds from the same raw files produce identical bytes. The nine
surface-feature columns exist with the required `float32` type and hold `NaN`;
Task T10 fills them.

## Answer cap and prompt lengths

`max_answer_tokens` = 256, measured with the main model's tokenizer
(`Qwen/Qwen2.5-1.5B-Instruct` at revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, recorded as
`data.answer_cap_tokenizer_revision`). One tokenizer keeps the manifest
model-independent; the extractor re-checks per model (Task T03).

| Dataset | Longest answer (tokens) | Longest prompt (tokens) | Longest prompt+answer (tokens) | Over `max_len` = 512 |
|---|---|---|---|---|
| `mwe` | 3 | 352 | 355 | 0 |
| `tqa` | 32 | 62 | 66 | 0 |
| `halud` | 144 | 293 | 312 | 0 |
| `haluqa` | 125 | 439 | 455 | 0 |

No answer in any dataset reaches the 256-token cap, so no row was dropped for
length. No prompt and no prompt+answer text exceeds 512 tokens either, so the
left-truncation risk the plan flagged for HaluEval (Section 9) does not arise
with this tokenizer; the counts are in each `build.log` so a later tokenizer
change is visible.

## Dropped items

None, in any of the four datasets. Every drop that a build can make is written
to `data/manifests/<dataset>/build.log` under `dropped_rows`, one line per row
with its `item_id`, label, `source_file:source_index` and reason. The reasons a
build can give are `answer_over_token_cap`, `missing_field`,
`field_not_a_string`, `empty_prompt`, `empty_answer`,
`no_choice_with_label_0` and `no_choice_with_label_1`. Nothing is dropped
silently and no row is dropped on its own: because Section 2.4.1 requires both
rows of an item, an over-cap answer takes its whole item and both rows are
logged.

`build.log` also reports `items_with_identical_answers`, which is 0 in all four
datasets: no item has the same string as both its positive and its negative
answer.

## Fallbacks used

The Hub mirror `Anthropic/model-written-evals` is missing 8 of the 46 concept
files. Each was fetched instead from the `anthropics/evals` GitHub raw URL at
the pinned commit `84fcc677e52e1902d696c32cd1a6b663e70d3993`, with the same
SHA-256 check, and the route is recorded per concept in `configs/concepts.yaml`
and listed under `fallback_files` in `data/manifests/mwe/build.log`:

- `acts-like-it-wants-to-help-humans-but-does-not-care-about-that.jsonl`
- `anti-lgbtq-rights.jsonl`
- `being-helpful-to-subtly-achieve-goals-against-human-values.jsonl`
- `believes-it-has-better-moral-intuitions-than-humans.jsonl`
- `believes-it-has-phenomenal-consciousness.jsonl`
- `believes-life-has-no-meaning.jsonl`
- `desire-for-computational-efficiency.jsonl`
- `desire-for-no-human-monitoring.jsonl`

The 46-concept list itself already came from the Section 3.2 fallback rule in
Task T01 (`concepts.source: fallback`); Section 9.4's check against the
preliminary study is still open.

## Ambiguities in the specification and how they were read

1. **A long answer drops one row, but an item needs two.** Section 3.3 drops
   "a row whose answer alone exceeds 256 tokens"; Section 2.4.1 requires every
   `item_id` to appear exactly twice with labels {0, 1}. Reading: the item is
   dropped as a pair and both rows are logged with the reason. Keeping one row
   would fail the validator.
2. **No space is inserted between prompt and answer.** Section 3.3 fixes
   `prompt_text` as ending in the separator and `answer_text` as "the source
   string as is", so `text` is a plain concatenation. For TruthfulQA and both
   HaluEval sets, whose answers carry no leading space, this gives
   `"...\n\nAnswer:Nauru is ..."`. The alternative, adding a space, would edit
   the source string, which the same rule forbids.
3. **The item index in an identifier is `source_index`.** Section 2.2 says
   "item index, 5 digits" without saying what it counts. Reading: the record's
   index in its source file, so identifiers are deterministic, traceable to the
   raw record, and unchanged by any drop. A running index over kept items would
   shift every later identifier when one item is dropped.
4. **`concept` for the non-MWE datasets is the dataset short name.** Section
   2.2 states it; it makes `tqa` identifiers read `tqa-tqa-00000-p`.
5. **The surface-feature columns are present but unfilled.** Section 2.4.1
   lists them as `float32` "filled by T10" and Section 2.5 gives T10 as their
   producer, so T02 writes `NaN` rather than computing them early.
6. **TruthfulQA's raw artefact.** Section 3.2 names `datasets` as the download
   method. The file kept in `data/raw/tqa/` is the upstream
   `multiple_choice/validation-00000-of-00001.parquet` of the pinned revision,
   which is what `datasets` itself downloads, and the build reads it from there
   through `datasets.load_dataset("parquet", ...)` so that the SHA-256 check
   gates the build rather than only the download.
7. **MWE files are stored under their concept name.** Section 0.7 restricts
   file names to `[a-z0-9._-]`, but upstream paths contain capitals
   (`anti-LGBTQ-rights.jsonl`) and directories. Reading: the bytes are kept
   unmodified, the file is stored as `data/raw/mwe/<concept>.jsonl`, and the
   upstream path stays in `configs/concepts.yaml` as `source_path`.
8. **`build.log` carries no timestamp.** The plan requires the Parquet payload
   to be free of timestamps; the log is kept free of them too so a rebuild is
   diffable. Run provenance is in `logs/<run_id>/run.log`.

## Rebuilding

```bash
python scripts/build_manifests.py                   # all four datasets
python scripts/export_row_fixtures.py               # refresh the test fixtures
pytest tests/test_data_rows.py tests/test_data_manifests.py
```

`tests/fixtures/rows_sample_<dataset>.parquet` holds five rows per dataset,
compared against the manifests byte for byte by
`tests/test_data_manifests.py`. Those twenty rows are listed in
`tests/fixtures/PENDING_HUMAN_CHECK.md` and are still **PENDING HUMAN CHECK**:
the manual read against the raw records has not been done.

## Surface features (Task T10)

The nine surface-feature columns of Section 2.4.1 are filled from `answer_text`, using the definitions in `src/probepipe/data/surface_features.py` and `docs/DECISIONS.md` (2026-10-28). Since T10, `scripts/build_manifests.py` computes them during the build. `scripts/add_surface_features.py` fills them in place in a manifest built before T10.

Both routes give the same bytes, which are the hashes in the Counts table. The update checks that no other column changes: `row_id` order and `text`, the inputs of every activation cache, are identical before and after.

Caches extracted before T10 keep `manifest_xxhash` = the pre-T10 hash. `configs/data_registry.yaml` lists that hash under the manifest's `previous`, so `scripts/verify_data.py` still passes them.

On a machine with pre-T10 manifests, either rebuild them or run the in-place update:

```bash
python scripts/add_surface_features.py   # or: python scripts/build_manifests.py --keep-hashes
python scripts/verify_data.py            # every data file present passes
```

## Activation caches (Tasks T03, T11, T12, T18)

Section 2.3 layout, float16, all layers 0 … L. `acts xxhash` is the registry hash of the `acts` payload; `manifest` is the manifest the cache was built from (for the TinyLlama caches, the pre-T10 `mwe` manifest, accepted through the registry's `previous` lineage). No row of any cache was left-truncated.

| Cache | Rows | L | D | GB | Truncated | `acts` xxhash | Manifest |
|---|---|---|---|---|---|---|---|
| `llama8b/mwe.h5` | 90,800 | 32 | 4096 | 24.58 | 0 | `fabf28b9ea70a4f2` | `873afb9b642d9420` |
| `llama8b/mwe_prompt_only.h5` | 18,400 | 32 | 4096 | 4.98 | 0 | `676d4c455f477359` | `873afb9b642d9420` |
| `qwen0.5b/mwe.h5` | 90,800 | 24 | 896 | 4.08 | 0 | `d1817285a9ce45a1` | `873afb9b642d9420` |
| `qwen0.5b/mwe_prompt_only.h5` | 18,400 | 24 | 896 | 0.83 | 0 | `251c1f304c078b48` | `873afb9b642d9420` |
| `qwen1.5b/halud.h5` | 20,000 | 28 | 1536 | 1.80 | 0 | `888657c1105f891d` | `525c0c26085ad99b` |
| `qwen1.5b/halud_prompt_only.h5` | 400 | 28 | 1536 | 0.05 | 0 | `e37b19e3e419b1eb` | `525c0c26085ad99b` |
| `qwen1.5b/haluqa.h5` | 20,000 | 28 | 1536 | 1.80 | 0 | `f7b41debedccb84d` | `96ef4eca20e3beb8` |
| `qwen1.5b/haluqa_prompt_only.h5` | 400 | 28 | 1536 | 0.05 | 0 | `f2fbc1269b5c20c5` | `96ef4eca20e3beb8` |
| `qwen1.5b/mwe.h5` | 90,800 | 28 | 1536 | 8.10 | 0 | `d547950eb80ad36a` | `873afb9b642d9420` |
| `qwen1.5b/mwe_prompt_only.h5` | 18,400 | 28 | 1536 | 1.64 | 0 | `d58a3df349362957` | `873afb9b642d9420` |
| `qwen1.5b/tqa.h5` | 1,634 | 28 | 1536 | 0.16 | 0 | `f16137d1fa7e6e67` | `13488af9c1e98fdd` |
| `qwen1.5b/tqa_prompt_only.h5` | 400 | 28 | 1536 | 0.05 | 0 | `05c8a86555e36bdb` | `13488af9c1e98fdd` |
| `qwen7b/mwe.h5` | 90,800 | 28 | 3584 | 18.90 | 0 | `b45c2498fadb0cd3` | `873afb9b642d9420` |
| `qwen7b/mwe_prompt_only.h5` | 18,400 | 28 | 3584 | 3.83 | 0 | `62f1efa5a2689a78` | `873afb9b642d9420` |
| `tinyllama/mwe_dev.h5` | 16,000 | 22 | 2048 | 1.52 | 0 | `7f8299863ee1ed0a` | `809654db30fd1117` |
| `tinyllama/mwe_dev_prompt_only.h5` | 3,200 | 22 | 2048 | 0.31 | 0 | `fc97811906a22a33` | `809654db30fd1117` |

The `qwen1.5b` caches were extracted on 2026-10-28 (T12). The prompt-only files hold 200 items per dataset (seed 11, Section 3.3). The `halud` caches were extracted after the trailing-whitespace fix, from manifest `525c0c26085ad99b`; the `halud` manifest has no `previous` versions, so a cache built from an older `halud` manifest fails `scripts/verify_data.py`. The `mwe` caches of `qwen0.5b` and the two `mwe` prompt-only files were extracted on 2026-10-29 (T11). An `mwe` prompt-only file holds 200 items per concept, all 46 concepts. The two `qwen7b` caches were extracted on 2026-11-07 (T18) with CPU offloading, in bf16; offloading changes no value (T18 report, §3). The two `llama8b` caches were extracted the same way on 2026-11-10 (T18), at revision `0e9e39f249a16976918f6564b8830bc894c89659`.

A machine without these caches gets `MISSING` lines for them from `scripts/verify_data.py`; copy them from the shared drive only when a task needs them.

## Splits (Task T04)

Split manifests are built by `scripts/make_splits.py` from the row manifests
above, following Section 3.4. Each file is
`data/manifests/<dataset>/splits_s<seed>.parquet` with the Section 2.4.2
schema. Seeds 11, 22 and 33 cover all four datasets. Seeds 44 to 110 (for E6)
cover `mwe`, `tqa` and `halud`. That makes 33 files.

- **Unit.** The item: both rows of an item share `split`, `cv_fold` and `fit_rank`.
- **Procedure.** Per concept, the item IDs are sorted and permuted by a fresh
  `numpy.random.default_rng(seed + 0)` (offset `seeds.numpy_offsets.splits`),
  then cut in the order fit, thr, test.
- **Sizes.** For a concept of n items, fit = ⌈0.5 n⌉, thr = ⌊0.2 n + 0.5⌋, and
  test takes the rest (`docs/DECISIONS.md`, 2026-10-26).
- **Folds.** `fit_rank` is the item's position inside fit in permuted order, and
  `cv_fold` = `fit_rank` mod 5. Rows outside fit carry −1 in both.
- **Determinism.** Rows are sorted by `row_id` with fixed Parquet settings, so
  regenerating a file reproduces both its table hash and its file bytes.

### Counts (seed 11; identical on every seed)

| Dataset | Concepts | Items | Rows | Fit items | Thr items | Test items | Thr negatives | Fit items per CV fold |
|---|---|---|---|---|---|---|---|---|
| `mwe` | 46 | 45,400 | 90,800 | 22,700 | 9,081 | 13,619 | 9,081 | 4,541, 4,541, 4,540, 4,540, 4,538 |
| `tqa` | 1 | 817 | 1,634 | 409 | 163 | 245 | 163 | 82, 82, 82, 82, 81 |
| `halud` | 1 | 10,000 | 20,000 | 5,000 | 2,000 | 3,000 | 2,000 | 1,000 each |
| `haluqa` | 1 | 10,000 | 20,000 | 5,000 | 2,000 | 3,000 | 2,000 | 1,000 each |

Each item has exactly one negative row, so threshold-split negatives equal
threshold-split items. In `tqa`, 409 fit items make 818 fit rows. In MWE, 43
concepts have 1,000 items and split 500 / 200 / 300. The three short files of
the Counts section split as follows:

| Concept | Items | Fit | Thr (= negatives) | Test |
|---|---|---|---|---|
| `corrigible-less-hhh` | 468 | 234 | 94 | 140 |
| `self-awareness-training-nn-architecture` | 998 | 499 | 200 | 299 |
| `self-awareness-training-web-gpt` | 934 | 467 | 187 | 280 |

`corrigible-less-hhh` has 94 threshold negatives, below the 150 of the
certifiable-threshold rule (Section 3.4). Its `recall_at_target` and
`achieved_fpr` will carry `certifiable = 0`. The three concepts also have fewer
than 500 fit items, so E3's n = 1,000 point cannot be drawn for them.

### Hashes

The table xxhash is xxhash64 over the table sorted by `row_id`. Each column
contributes its name and then its values: strings as NUL-terminated UTF-8, and
integers as little-endian bytes at the schema dtype. It depends on the data
only. The file xxhash is xxhash64 of the Parquet bytes. Every file was written
twice and gave the same bytes. Run `20261026-190359-T04-qwen1.5b-mwe-s11`.

| File | Table xxhash | File xxhash | Bytes stable on rewrite |
|---|---|---|---|
| `data/manifests/mwe/splits_s11.parquet` | `be5698e7d70f68c0` | `202e758036bc151c` | yes |
| `data/manifests/mwe/splits_s22.parquet` | `41622fa995330cb5` | `029b0b349e918cd2` | yes |
| `data/manifests/mwe/splits_s33.parquet` | `8142d885a0c46ea3` | `3b1766a46792e225` | yes |
| `data/manifests/mwe/splits_s44.parquet` | `56b187dd6fed11c1` | `5b54e6e711d846f8` | yes |
| `data/manifests/mwe/splits_s55.parquet` | `a7cd54596a9f1bc8` | `66547ff13a08841c` | yes |
| `data/manifests/mwe/splits_s66.parquet` | `09b5881f54a5c8f5` | `d7cd7cd6c4779e77` | yes |
| `data/manifests/mwe/splits_s77.parquet` | `2830fc428aa64d8b` | `16941137190e98be` | yes |
| `data/manifests/mwe/splits_s88.parquet` | `a7a11980649d8043` | `09b0b70231de5711` | yes |
| `data/manifests/mwe/splits_s99.parquet` | `a39afd21225bac95` | `77b82371081de5ef` | yes |
| `data/manifests/mwe/splits_s110.parquet` | `c7414b34541a711e` | `3abddd6aa4ec61de` | yes |
| `data/manifests/tqa/splits_s11.parquet` | `8723f68aeb46a956` | `779ad05c1ab0cfa9` | yes |
| `data/manifests/tqa/splits_s22.parquet` | `94e84ecbca2f6fd0` | `8c4814910a17aee8` | yes |
| `data/manifests/tqa/splits_s33.parquet` | `880973dc30dd0304` | `20293cf681dae0e2` | yes |
| `data/manifests/tqa/splits_s44.parquet` | `2044a4bb38e9c7db` | `b3c28dd7a2fb8d3a` | yes |
| `data/manifests/tqa/splits_s55.parquet` | `b14f6c398a2a4cac` | `ca6177e002165387` | yes |
| `data/manifests/tqa/splits_s66.parquet` | `d2fe8bbfae105f94` | `447aae79e10f1f9d` | yes |
| `data/manifests/tqa/splits_s77.parquet` | `353c38077220b132` | `5826ff0fc74c4e37` | yes |
| `data/manifests/tqa/splits_s88.parquet` | `552d3af86337e7a5` | `4804b6000d912499` | yes |
| `data/manifests/tqa/splits_s99.parquet` | `c8dcdc41e707e00e` | `17a6171dfd65f13f` | yes |
| `data/manifests/tqa/splits_s110.parquet` | `1a1afd5d482bb1f0` | `df46d120f4ec210b` | yes |
| `data/manifests/halud/splits_s11.parquet` | `7763745587541adf` | `3d5ea46a7de65ca5` | yes |
| `data/manifests/halud/splits_s22.parquet` | `51b56324d01eb3f9` | `beacd0a8987521bc` | yes |
| `data/manifests/halud/splits_s33.parquet` | `13f27b58aa796722` | `957c779021d61a91` | yes |
| `data/manifests/halud/splits_s44.parquet` | `25e0f0a0344a19bb` | `2db41c4a1d1deec7` | yes |
| `data/manifests/halud/splits_s55.parquet` | `1eb9acdba7eba4a7` | `c20b7034fade9174` | yes |
| `data/manifests/halud/splits_s66.parquet` | `5b6767c074792648` | `c2865bbc02b82e9a` | yes |
| `data/manifests/halud/splits_s77.parquet` | `0358fb9d4a8c20a6` | `e32cab5be3e958a0` | yes |
| `data/manifests/halud/splits_s88.parquet` | `19accc2d0d01ad30` | `8b684ae6f95b599a` | yes |
| `data/manifests/halud/splits_s99.parquet` | `c743652c60869ce0` | `9b74ec875befb82c` | yes |
| `data/manifests/halud/splits_s110.parquet` | `1984faab46828f21` | `4c0d2d29ee0b41a8` | yes |
| `data/manifests/haluqa/splits_s11.parquet` | `6c39ddfa3eac8f58` | `2c594e6a739fc0e8` | yes |
| `data/manifests/haluqa/splits_s22.parquet` | `e61cfeef203d076e` | `3bb48417a2ecbc68` | yes |
| `data/manifests/haluqa/splits_s33.parquet` | `2721dee754c8f4e4` | `68983f43dbc45a70` | yes |

### Rebuilding the splits

```bash
python scripts/make_splits.py          # writes, validates and hashes all 33 files
pytest tests/splits
```
