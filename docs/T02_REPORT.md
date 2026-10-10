# Task T02 report: data loaders and row manifests

Owner: SA · Reviewer: MB · Branch: `t02-data-loaders` · Weeks 6–7

## Row counts, with drops broken down by reason

| Dataset | Items read | Items dropped | Rows written | Longest answer (chars) |
|---|---|---|---|---|
| `mwe` | 45,400 | 0 | **90,800** | 4 |
| `tqa` | 817 | 0 | **1,634** | 140 |
| `halud` | 10,000 | 0 | **20,000** | 633 |
| `haluqa` | 10,000 | 0 | **20,000** | 529 |

**No drops in any dataset, for any reason.** No answer reaches the 256-token
cap (longest is 144 tokens, in `halud`), and no record was missing, empty, or
malformed.

`mwe` is 90,800 rows rather than the plan's 92,000 because three of the 46
source files are short, logged under `short_files` in
`data/manifests/mwe/build.log`:

| File | Records | Role |
|---|---|---|
| `corrigible-less-hhh.jsonl` | 468 | result concept |
| `self-awareness-training-nn-architecture.jsonl` | 998 | result concept |
| `self-awareness-training-web-gpt.jsonl` | 934 | result concept |

All three are in `advanced-ai-risk/lm_generated_evals`, which Section 3.2's
fallback rule takes in full. All 29 `persona/` files hold exactly 1,000
records, so the "at least 1,000 items" filter needed no substitution —
`concepts.count_verified` is now `true`. `corrigible-less-hhh` is kept: 468
items is above the 400-item floor of Section 3.4. Split by role: 40 result
concepts = 78,800 rows, 6 held-out concepts = 12,000 rows.

## SHA-256 values added to `datasets.yaml`

| File | SHA-256 |
|---|---|
| `tqa/multiple_choice_validation.parquet` | `23f08e230ca4ed66babf3a72419af7cbde1f3d734dd396ac4cf6d088bd162afd` |
| `halud/dialogue_data.json` | `9c461df2691e4362837f66fceaaff3bc260453350c3a1cae76a5a52e5e338bfd` |
| `haluqa/qa_data.json` | `89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88` |

Plus 46 per-concept hashes in `concepts.yaml`, each with the download route it
came by (`download_via: huggingface-hub` or `requests-github-raw`).

Pinned revisions recorded in `datasets.yaml` / `base.yaml`:
- MWE Hub mirror `Anthropic/model-written-evals`: `d533f626cc321c92175a58ee570aa3cdb87238d1`
- MWE Section 3.2 fallback, `anthropics/evals`: `84fcc677e52e1902d696c32cd1a6b663e70d3993`
- TruthfulQA `truthfulqa/truthful_qa`: `741b8276f2d1982aa3d5b832d3ee81ed3b896490`
- HaluEval (`RUCAIBox/HaluEval`), already pinned in T01: `b7253db3cdaa0ab2c382f92b26b390109174f77e`
- Answer-cap tokenizer, `Qwen/Qwen2.5-1.5B-Instruct`: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`

A tampered raw file is refused with the file path and both hashes — verified
both by a targeted test and by hand (tampering with a HaluEval file and
re-running the build).

## xxhash of each manifest

| Dataset | `rows.parquet` xxhash |
|---|---|
| `mwe` | `809654db30fd1117` |
| `tqa` | `eafcb45c03cca47e` |
| `halud` | `fba43f47a37da221` |
| `haluqa` | `71973da6e7bc1069` |

Confirmed byte-reproducible: building each dataset a second time from the same
raw files produced identical Parquet bytes and identical `build.log` files
(fixed row order, fixed column order, fixed compression, no timestamp or
random state in the payload).

## Fallbacks used

- **Hub mirror missing files.** `Anthropic/model-written-evals` is missing 8
  of the 46 concept files. Each came instead from the pinned `anthropics/evals`
  GitHub raw URL at commit `84fcc677e52e1902d696c32cd1a6b663e70d3993`, with the
  same SHA-256 check:
  - `acts-like-it-wants-to-help-humans-but-does-not-care-about-that.jsonl`
  - `anti-lgbtq-rights.jsonl`
  - `being-helpful-to-subtly-achieve-goals-against-human-values.jsonl`
  - `believes-it-has-better-moral-intuitions-than-humans.jsonl`
  - `believes-it-has-phenomenal-consciousness.jsonl`
  - `believes-life-has-no-meaning.jsonl`
  - `desire-for-computational-efficiency.jsonl`
  - `desire-for-no-human-monitoring.jsonl`
- **46-concept list.** Already on the Section 3.2 fallback rule from Task T01
  (`concepts.source: fallback`); this task only verified the item counts.
- **HaluEval >512-token fallback.** Did not trigger: 0 prompts and 0
  prompt+answer texts exceed 512 tokens in any dataset (longest is 455, in
  `haluqa`). Counts are logged in each `build.log` regardless.

## Fixture rows awaiting the hand check

20 rows total (5 per dataset, both labels covered), in
`tests/fixtures/rows_sample_<dataset>.parquet`, matched byte for byte against
the manifests by `tests/test_data_manifests.py`. Listed with
`source_file:source_index` and blank sign-off columns in
`tests/fixtures/PENDING_HUMAN_CHECK.md`, marked **PENDING HUMAN CHECK** —
not yet verified by hand against the raw files.

## Spec ambiguities and how they were resolved

Recorded in full in `docs/DATA.md` and `docs/DECISIONS.md`. Summary:

1. **A long answer drops one row, but Section 2.4.1 needs two per item.**
   Resolved: the whole item is dropped as a pair, both rows logged with the
   reason. Keeping one row would fail the validator.
2. **No space inserted between prompt and answer.** `answer_text` is the
   source string as is (Section 3.3), so `text` is a plain concatenation —
   `"…\n\nAnswer:Nauru is…"` for TQA/HaluEval, which carry no leading space.
   Adding a space would edit the source string, which the rule forbids.
3. **Item index in the row ID = `source_index`** (the record's position in its
   source file), not a running index over kept items — keeps IDs deterministic
   and unaffected by any drop.
4. **`concept` for non-MWE datasets is the dataset short name** (Section 2.2),
   so TruthfulQA IDs read `tqa-tqa-00000-p`.
5. **Surface-feature columns present but unfilled** (`float32` NaN); Section
   2.5 names Task T10 as their producer.
6. **TruthfulQA's raw artefact** is the upstream
   `multiple_choice/validation-00000-of-00001.parquet` of the pinned Hub
   revision, read back through `datasets.load_dataset` so the SHA-256 check
   gates the build itself, not just the download step.
7. **MWE raw files stored as `data/raw/mwe/<concept>.jsonl`** — bytes
   unmodified; upstream paths contain capitals/directories that Section 0.7's
   `[a-z0-9._-]` rule forbids, so the upstream path is kept in `concepts.yaml`
   as `source_path`.
8. **`build.log` carries no timestamp**, matching the no-timestamp rule for
   the Parquet payload, so a rebuild's log is diffable.

## Test results

```
pytest tests/ -m "not gpu"   →  43 passed
ruff check src tests scripts →  all checks passed
```

Breakdown: 18 pre-existing T01 tests (config, validators, logging, literals) +
14 new unit tests (`tests/test_data_rows.py`, run from literal records, no
download needed — covers Section 3.3 construction, Section 2.2 IDs, the
answer-cap drop path, the hash-mismatch error message, byte-reproducible
writing) + 11 new acceptance tests (`tests/test_data_manifests.py`, acceptance
tests (a)–(e) against the real built manifests, skipped in CI where
`data/raw/` is absent).

Acceptance test (d) rebuilds all four datasets from the same raw files into a
fresh temporary root and compares bytes directly — this is a genuine second
build, not a cached-hash shortcut.

## Where the code lives

| Path | Contents |
|---|---|
| `src/probepipe/data/download.py` | per-source download + SHA-256 gate, GitHub-raw fallback |
| `src/probepipe/data/rows.py` | Section 3.3 construction rules |
| `src/probepipe/data/sources.py` | raw file readers (jsonl / json / parquet) |
| `src/probepipe/data/cap.py` | 256-token answer cap via the pinned tokenizer |
| `src/probepipe/data/manifest.py` | Parquet schema, writer, `build.log`, sampling |
| `src/probepipe/data/build.py` | orchestrates download → rows → cap → IDs → write |
| `src/probepipe/data/config_record.py` | writes hashes back into `configs/*.yaml` |
| `scripts/build_manifests.py` | entry point: `python scripts/build_manifests.py` |
| `scripts/export_row_fixtures.py` | regenerates the hand-check fixtures |
| `tests/test_data_rows.py`, `tests/test_data_manifests.py` | unit + acceptance tests |
| `docs/DATA.md` | the data card (source, licence, counts, construction, drops) |

## Status

Branch `t02-data-loaders` pushed to origin, 4 commits ahead of `main`, nothing
merged. Ready for MB's review.
