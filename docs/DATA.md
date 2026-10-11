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
| `mwe` | 45,400 | 0 | 90,800 | 4 | `809654db30fd1117` |
| `tqa` | 817 | 0 | 1,634 | 140 | `eafcb45c03cca47e` |
| `halud` | 10,000 | 0 | 20,000 | 633 | `fba43f47a37da221` |
| `haluqa` | 10,000 | 0 | 20,000 | 529 | `71973da6e7bc1069` |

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

`answer_text` is the source string as it stands, including its leading space
where the source has one (MWE answers do; the other three do not).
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
