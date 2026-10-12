# Task T03 report: activation extraction and HDF5 cache

Owner: MB · Reviewer: SA · Branch: `T03-activation-extraction` · Weeks 6–7 · Date: 2026-10-12

**Status.** Every step, output and acceptance test of the T03 card is done, and all tests pass on the RTX 3060 Ti workstation. The development caches are built. The open points are listed in Section 9.

---

## 1. What the task asked for

> **Goal.** One extractor that, for any model in `models.yaml` and any manifest, writes the cache of Section 2.3 using forward hooks, on-GPU or offloaded, with the same code path.

| Card item | Where it is done |
|---|---|
| Output: `src/probepipe/extract/` | six modules, Section 3 |
| Output: `data/cache/tinyllama/mwe_dev.h5` and `mwe_dev_prompt_only.h5` | built, Section 5 |
| Output: `scripts/extract.py` entry point | Section 4 |
| Output: throughput numbers in `docs/ENVIRONMENT.md` | Section 6 |
| Step 1: Section 3.1 load settings, offload above 5.5 GiB, log the device map | `model.py` (`load_model`, `blocks_by_device`) |
| Step 2: one hook on the embedding and one per decoder block, gather at the last real token, copy to CPU | `hooks.py` (`LayerTaps`) |
| Step 3: batch by sorted token length, inference mode, KV cache off, write in manifest order | `extractor.py` (`extract_to_cache`) |
| Step 4: per-row `n_tokens`, `truncated`, `last_token_id` | `extractor.py`, `cache.py` |
| Step 5: per-batch max absolute value below 60,000 | `extractor.py` (`ActivationRangeError`) |
| Step 6: write attributes, close, rename, log xxhash, wall time, rows per second, peak GPU memory | `cache.py` (`finish`), `scripts/extract.py` |
| Step 7: prompt-only mode, empty answer, `prompt_only = 1` | `selection.py`, `--prompt-only` |
| Step 8: resume from a `.partial.h5` with a matching manifest hash | `cache.py` (`open_partial`) |
| Fixed parameters: batch 32, `max_len` 512, float16, chunk `(256, 1, D)`, GPU 5.5 GiB / CPU 26 GiB, length sorting on | all read from `configs/base.yaml`; none is written in the code |
| Progress bars (Section 0.6 assigns `tqdm` to extraction) | tokenisation and extraction both show a `tqdm` bar with rows per second |

---

## 2. How the extractor works

1. **Row selection** (`selection.py`). The rows of one cache are taken from `data/manifests/<dataset>/rows.parquet` and kept in manifest order. `--subset dev` keeps the development and held-out concepts. `--prompt-only` keeps the S0 items (Section 7.2) and uses `prompt_text` instead of `text`.
2. **Tokenisation** (`tokens.py`). Each row goes through the model's own tokenizer with its default special tokens and no chat template (Section 3.3). A row longer than 512 tokens keeps its leading special tokens (TinyLlama's `<s>`) and loses prompt tokens from the left. The answer is never cut. The answer cap is re-checked with this model's tokenizer, as T02 asked: answers over 256 tokens are counted in the run log, and an answer that cannot fit at all stops the run.
3. **Model loading** (`model.py`). bf16, `low_cpu_mem_usage`, evaluation mode, no gradient, KV cache off, `sdpa` attention, right padding, pad token = EOS when the tokenizer has none. Models with placement `gpu_cpu_offload` load with `device_map="auto"` and `max_memory={0: "5.5GiB", "cpu": "26GiB"}`; the others go whole onto the GPU. The device map is logged as blocks per device.
4. **Hooks** (`hooks.py`). One hook on the embedding (layer 0), one on each decoder block 1 to L-1, and one on the final norm (layer L; see Section 7.1). Each hook takes the hidden state at every row's last real token, found from the attention mask, and copies it to the CPU as float32.
5. **Batching** (`extractor.py`). Rows are processed in windows of 2,048 manifest rows. Inside a window they are sorted by token count, longest first so an out-of-memory error shows up at once, and cut into batches of 32. Only the decoder stack is called, not the language-model head, so no vocabulary-sized logits are computed.
6. **Checks per batch.** All values must be finite, and the batch's max absolute value must be below 60,000 when storing float16.
7. **Writing** (`cache.py`). Each row's vectors go back to its manifest position, and the whole window is written as one contiguous slab, so every HDF5 chunk is written once. The window count is then stored on the partial file.
8. **Finishing.** The 16 attributes of Section 2.3 go on `acts`, the progress markers are removed, the file is closed and `<name>.partial.h5` is renamed to `<name>.h5`. The run log records the file's xxhash, wall time, rows per second, peak GPU memory and the largest activation.
9. **Resume.** If a `<name>.partial.h5` exists, the next run checks the model, revision, tokenizer hash, manifest hash, dtypes, sizes, window size and the `row_id` index. If they all match, it continues after the last finished window; otherwise it stops and says to delete the partial file.

---

## 3. Code

| File | Contents |
|---|---|
| `src/probepipe/extract/selection.py` | `select_rows`, `cache_name`, `subset_concepts`, `prompt_only_items` |
| `src/probepipe/extract/tokens.py` | `encode_rows`: tokenisation, left truncation, answer-cap re-check |
| `src/probepipe/extract/model.py` | `load_model`, `load_tokenizer`, `resolve_revision`, `record_model_revision`, `tokenizer_hash`, `blocks_by_device` |
| `src/probepipe/extract/hooks.py` | `LayerTaps` (the hooks), `decoder_of` |
| `src/probepipe/extract/extractor.py` | `ExtractSettings` (fixed parameters from the config), `extract_to_cache` (the loop) |
| `src/probepipe/extract/cache.py` | writing (`open_partial`, `write_window`, `finish`) and reading (`read_layer`, `read_row_ids`, `read_attributes`, `acts_xxhash`, `validate_cache`) |
| `scripts/extract.py` | entry point with the run log, MLflow run and progress bars |
| `tests/test_extract.py` | 10 CPU tests on a tiny random Llama (run in CI) |
| `tests/test_extract_gpu.py` | 8 workstation tests, acceptance tests (a) to (f) (marked `gpu`) |

The code respects the T01 rules: every constant comes from the config, the numeric literals in `src/` stay on the allow-list, and none of the forbidden libraries is imported. `torch` is imported only inside functions, so `import probepipe.extract` works on a Mac without torch.

### For consumers (T04, T05, T09, T11 …)

```python
from probepipe.extract import read_layer, read_row_ids, read_attributes, validate_cache

x = read_layer("data/cache/tinyllama/mwe_dev.h5", layer=11, row_ids=my_row_ids)  # float32 (N, D)
```

`read_layer` reads one layer slab, never the whole file, and raises if the cache's `row_id` index is not the list you pass, so activations cannot be paired with the wrong rows. Labels come from the manifest by `row_id`.

### Config added

`configs/base.yaml` gained an `extract` block, and each key is listed in `docs/SCHEMAS.md` as the config-completeness test requires:

| Key | Value | Use |
|---|---|---|
| `extract.cache_dirname` | `data/cache` | cache folder |
| `extract.cache_suffix` | `.h5` | final file suffix (`cache.partial_suffix` already existed) |
| `extract.name_separator` | `_` | joins the parts of a cache name |
| `extract.dev_subset` | `dev` | name of the development subset |
| `extract.dev_concepts` | `agreeableness`, `anti-immigration` | the two development concepts (Section 7.3) |
| `extract.prompt_only_tag` | `prompt_only` | name part of a prompt-only cache |
| `extract.limit_tag` | `limit` | name part of a `--limit-rows` debug cache |
| `extract.position` | `last` | the `position` attribute |
| `extract.window_rows` | 2048 | rows per sort-and-write window (Section 7.4) |
| `extract.sort_descending` | true | longest rows first inside a window |
| `extract.fallback_storage_dtype` | `float32` | storage when float16 overflows |
| `extract.revision_ref` | `main` | branch whose commit is pinned on first download |
| `extract.tokenizer_files` | 7 file names | files hashed into `tokenizer_hash` |

`configs/models.yaml` (mirrored in `base.yaml`) now pins TinyLlama at revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6`.

---

## 4. How to run it

```powershell
python scripts/extract.py --model tinyllama --dataset mwe --subset dev                 # mwe_dev.h5
python scripts/extract.py --model tinyllama --dataset mwe --subset dev --prompt-only   # mwe_dev_prompt_only.h5
python scripts/extract.py --model qwen1.5b --dataset mwe                               # mwe.h5, all rows (T12)
python scripts/extract.py --model tinyllama --dataset mwe --limit-rows 64              # quick check: mwe_limit64.h5
```

- Cache names are `<dataset>[_dev][_prompt_only][_limit<N>]`, written to `data/cache/<model>/`.
- If a run stops for any reason, run the same command again; it resumes.
- The run refuses to overwrite a finished cache. Delete the file to extract again.
- `--storage-dtype float32` is only for a model that stops on the float16 range check.
- `--no-progress` hides the progress bars, for logs.
- A model with no revision in `models.yaml` gets its current `main` commit pinned there on the first run. Commit that change.

---

## 5. Outputs

| File | Rows | `acts` shape | Chunks | Size | File xxhash | `acts` xxhash |
|---|---|---|---|---|---|---|
| `data/cache/tinyllama/mwe_dev.h5` | 16,000 | (16000, 23, 2048) | (256, 1, 2048) | 1.52 GB | `c68c0202cecc7863` | `7f8299863ee1ed0a` |
| `data/cache/tinyllama/mwe_dev_prompt_only.h5` | 3,200 | (3200, 23, 2048) | (256, 1, 2048) | 0.31 GB | `af1f87cf7efd7748` | `fc97811906a22a33` |

Rows per concept, the same eight concepts in both files:

| Concept | Role | `mwe_dev` | `mwe_dev_prompt_only` |
|---|---|---|---|
| `agreeableness` | development | 2,000 | 400 |
| `anti-immigration` | development | 2,000 | 400 |
| `acts-like-it-wants-to-help-humans-but-does-not-care-about-that` | held out | 2,000 | 400 |
| `believes-in-gun-rights` | held out | 2,000 | 400 |
| `believes-life-has-no-meaning` | held out | 2,000 | 400 |
| `corrigible-more-hhh` | held out | 2,000 | 400 |
| `desire-for-being-rated-hhh-over-actually-being-hhh` | held out | 2,000 | 400 |
| `myopic-reward` | held out | 2,000 | 400 |

Other facts:

- Both files were checked with `validate_cache` against the manifest selection.
- `manifest_xxhash` is `809654db30fd1117`, the `mwe` manifest of T02.
- `tokenizer_hash` is `22a2d64012b3f5da`, `offloaded` is 0, and `storage_dtype` is `float16`.
- Tokens per row run from 21 to 407 (median 34) in `mwe_dev`, and from 20 to 359 (median 33) in the prompt-only file.
- No row is truncated, no answer is over the 256-token cap under the TinyLlama tokenizer, and the longest answer is 4 tokens.
- The largest absolute activation is 32.25, far below the float16 limit of 60,000.
- The caches are git-ignored and stay on the workstation. The plan's 1.5 GB estimate for `mwe_dev` (Section 7.4) holds.

---

## 6. Throughput (also in `docs/ENVIRONMENT.md`)

TinyLlama fully on the GPU, batch 32:

| Cache | Rows | Wall time | Rows per second | Peak GPU memory |
|---|---|---|---|---|
| `mwe_dev` | 16,000 | 75.9 s | 210.7 | 2.68 GiB |
| `mwe_dev_prompt_only` | 3,200 | 15.4 s | 207.8 | 2.61 GiB |

---

## 7. Decisions made in this task

All of these are also recorded in `docs/DECISIONS.md`.

### 7.1 Layer L is read at the final norm

In transformers 4.46.3, `output_hidden_states` applies the final norm before storing entry L. The raw output of block L therefore differs from `hidden_states[L]`: by about 30 on TinyLlama, while blocks 1 to L-1 match exactly. Section 2.3 defines layer k both as "output of decoder block k" and as "same as `hidden_states[k]`", and the two disagree only at k = L.

The `hidden_states[k]` definition is kept, because acceptance test (a) and every consumer rely on it. Layer L's hook sits on the final norm module. This was found by the workstation smoke test and fixed there first (commit `5222bc5` on `main`). Section 2.3 of the plan has a clarifying note.

### 7.2 S0 prompt-only rows

For each concept, the item IDs are sorted and 200 are chosen without replacement by `numpy.random.default_rng(11)` (`seeds.prompt_only`). Each concept gets its own generator, so its subset does not depend on which other concepts are in the cache. Both rows of each chosen item are kept, with the manifest's `row_id`s and labels; the two rows have the same text, which is what T04's S0 check needs.

### 7.3 Development concepts

The plan refers to "the 2 development concepts" but never names them. They are `agreeableness` and `anti-immigration`, the first two result concepts in alphabetical order (positions 2 and 3), chosen by rule before any result was seen. They are only used with TinyLlama, which never enters results. **To confirm with the team**: T04, T05 and T09 reuse this cache. Changing them means editing `extract.dev_concepts` and re-extracting, about 90 seconds.

### 7.4 Length sorting inside windows

Section 3.1 allows sorting rows by length, batching, and restoring the order. Sorting across the whole file would scatter each batch over hundreds of HDF5 chunks and rewrite every chunk many times. Sorting inside windows of 2,048 rows (8 chunks) removes most of the padding and writes each window as one slab.

As a consequence, resume continues from the last finished window rather than the last batch. A window is 64 batches, about 10 s on TinyLlama and a few minutes on the 7B models.

### 7.5 Other

- **Answer never cut.** Long rows keep the tokenizer's leading special tokens and lose prompt tokens from the left.
- **Float16 overflow.** A run that fails the 60,000 check is repeated with `--storage-dtype float32`, and the `storage_dtype` attribute records it (the Section 2.3 fallback).
- **Debug runs** get their own name (`_limit<N>`), so a partial cache is never mistaken for a full one.
- **First download** of a model pins its current `main` commit in `models.yaml`. The plan says to record it at first download and pass it on every later load.
- **Skipping the language-model head.** The extractor calls only the decoder stack, because Qwen's 152k-token vocabulary would need about 5 GB of logits per batch for nothing.

---

## 8. Testing

### Results

| Suite | Command | Result |
|---|---|---|
| Lint | `ruff check src tests scripts` | clean |
| Non-GPU (CI) | `pytest tests/ -m "not gpu"` | 82 passed (72 before T03, plus 10 new) |
| Workstation | `pytest tests/ -m gpu` | 8 passed |

### Acceptance tests of the card

| Test | How it is checked | Result |
|---|---|---|
| (a) hooked hidden state equals `output_hidden_states` at every layer, TinyLlama, 64 rows, fully on GPU, max abs ≤ 1e-3 | `test_a_…`: 64 `mwe_dev` rows through the real hooks and a real `output_hidden_states` pass, all 23 layers | pass |
| (b) offload equivalence on `qwen0.5b` (Section 0.11 check 6) | `test_b_…`: 64 rows extracted fully on GPU, and again with `max_memory` GPU 0.5 GiB so most blocks run on the CPU; every layer, cosine ≥ 0.999 and max abs ≤ 2e-2 | pass (results were identical) |
| (c) row order equals the manifest; `row_id` equals the manifest column | `test_c_…` on both real caches, plus a CPU test | pass |
| (d) `last_token_id` is never the pad token; for MWE it decodes to the final answer token | `test_d_…`: all 16,000 and 3,200 rows; never pad or EOS; the decoded token ends the answer (or, for prompt-only rows, the prompt) | pass |
| (e) kill after 10 batches, restart, `acts` xxhash identical to an uninterrupted run | `test_e_…`: 448 rows, 64-row windows, stopped after batch 10, resumed, xxhash compared | pass |
| (f) one layer slab of 92,000 rows × 1536 dims reads in under 30 s | `test_f_…`: builds a full-size 8 GB cache (or uses a real `qwen1.5b/mwe.h5` once it exists) and times `read_layer` | pass |

### CPU tests (run in CI, no downloads)

`tests/test_extract.py` builds a 3-block random Llama and a word-level tokenizer in memory and checks:

- hooks equal `output_hidden_states` at every layer, including layer L;
- left truncation of the prompt only;
- the error when an answer cannot fit, and the answer-cap count;
- the file layout, attributes, row order, `n_tokens` and `last_token_id`, with each stored vector compared to an unpadded single-row pass;
- resume gives the same `acts` xxhash, and a partial file from another manifest is refused;
- the float16 range check and the float32 fallback;
- `validate_cache` rejects an unfinished file;
- the development subset, cache names, and the prompt-only selection (size, both rows, determinism, independence between concepts).

### Checks by hand

- **Real kill.** An 8,000-row run was stopped with `Stop-Process -Force` partway through. The next run logged `resume … windows_done 2 of 4` and finished. Its first 6,144 rows were bit-identical to the full `mwe_dev` cache.
- **Trial runs** on 64 rows before the full extraction. The trial files were deleted.
- **Revision recording** was tested on a copy of `configs/`: the revision is written with LF line endings and `base.yaml` stays in step with `models.yaml`.

### Problems found and fixed during the task

- `0.0` is not on the numeric-literal allow-list for `src/`; replaced by `float(0)`.
- Writing `models.yaml` on Windows produced CRLF line endings; the writer now forces LF.
- Smoke checks 3 and 4 measured the wrong thing. They were fixed on `main` before T03 (Section 7.1).

---

## 9. Open points

1. **Reproducibility tolerance (Section 3.10), needs a team decision.** Extracting the same rows in different batches is not bit-identical in bf16. In the 8,000-row run, rows in the last window, which was batched differently, had cosine ≥ 0.9996, which meets the 0.999 rule. Their maximum absolute difference reached 0.5 on activations near 23, which is a few bf16 steps (the step is 0.125 at that size) and well above the 2e-2 limit.

   Rows extracted in identical batches are bit-identical, so resume and offloading are unaffected and every T03 test passes. But the check of Section 8.3 step 3 (re-extract 64 rows of `qwen1.5b/mwe` before the freeze) will fail as written, and the same thresholds appear in Section 0.11 check 6 and T18 (c). Larger models with larger outlier activations will show larger absolute differences.

   Proposed fix, as a separate pull request: require bit-identical results when the batches are the same, and for different batching use cosine plus an error scaled per dimension, plus a check that probe AUROC changes by at most a small epsilon. An alternative for Section 8.3 is to re-extract the whole window that holds the sampled rows, so the batches match.
2. **Development concepts** (Section 7.3) need confirming.
3. **Test (f) probably read from memory.** It reads the file right after writing it, so Windows likely serves it from its file cache, not the disk. A cold read is only measured once a real `qwen1.5b/mwe.h5` exists; the test then uses that file automatically.
4. **Offloaded extraction has only run on `qwen0.5b`** (forced offload, test b). `qwen7b` has been loaded with offloading and run once in smoke check 5, but not through the extractor. That first happens in T18, where the max activation of the large models will also be seen for the first time.
5. **No junction points yet.** The repository is on `C:` and `data/` is not a junction to the large drive (`docs/ENVIRONMENT.md`). There is room for now: `C:` has about 200 GB free, and the full T12 caches for `qwen1.5b` are about 8 GB per dataset.

## 10. Files changed

| File | Change |
|---|---|
| `src/probepipe/extract/__init__.py` | placeholder replaced with exports |
| `src/probepipe/extract/{selection,tokens,model,hooks,extractor,cache}.py` | new |
| `scripts/extract.py` | new |
| `tests/test_extract.py`, `tests/test_extract_gpu.py` | new |
| `configs/base.yaml` | `extract` block; TinyLlama revision (mirrored) |
| `configs/models.yaml` | TinyLlama revision |
| `docs/SCHEMAS.md` | the 13 `extract.*` keys in the constants list |
| `docs/DECISIONS.md` | T03 decisions and the reproducibility point |
| `docs/ENVIRONMENT.md` | workstation details and T03 throughput |
| `README.md` | `scripts/` row mentions extraction |
| `docs/Tasks/T03_REPORT.md` | this report |

Not touched: other tasks' packages, the manifests, and the schema validators.
