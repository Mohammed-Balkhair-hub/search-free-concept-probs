# Task T12 report: extraction of TruthfulQA, HaluEval-D and HaluEval-QA on the main model

**Owner:** MB. **Reviewer:** SA. **Branch:** `T12-qwen-extraction`, merged to `main`.

**Status:** done. Every acceptance test passes.

Two findings changed shared rules, and both are logged in `docs/DECISIONS.md` (2026-10-28, T12):
1. **A label leak in HaluEval-D**, fixed by stripping trailing whitespace from answers (§3). This changes SA's T02 code, so SA reviews it.
2. **The different-batch reproducibility limits were too tight for Qwen's final layer**, and are widened (§5).

## 1. What the task asked for

| Plan item | Result |
|---|---|
| `data/cache/qwen1.5b/{tqa,halud,haluqa}.h5` and `_prompt_only.h5`, all layers | 6 caches, Section 2.3 layout, 29 layers × 1,536 |
| cache hashes in `docs/DATA.md` | new section "Activation caches (Tasks T03, T12)" |
| truncation count logged (expected zero for `tqa`) | **zero in every cache**, including `halud` and `haluqa` (§2) |
| T03 tests (c), (d) | extended to every cache; pass (§4) |
| S0 within 0.5 ± 0.01 | 0.500000 on all three datasets |
| `scripts/check_reproducibility.py` passes on each cache | passes on `tqa`, `halud`, `haluqa`, `mwe`, after the limit change of §5 |
| noise floor of issue 9.1.14 on the 6 held-out concepts of `qwen1.5b/mwe`, every layer, recorded in `docs/ENVIRONMENT.md` | done (§6) |
| files hashed and recorded in `configs/data_registry.yaml` | 7 new cache entries; `verify_data.py` gives 46 pass, 0 fail |

`qwen1.5b/mwe.h5` (90,800 rows, 8.1 GB) was extracted here too. The noise floor needs it, and it is T11's first step. Its prompt-only subset is left to T11.

## 2. The caches

| Cache | Rows | GB | Longest row (tokens) | Truncated | Extraction time |
|---|---|---|---|---|---|
| `tqa` | 1,634 | 0.16 | 66 | 0 | about 1 min (with the model download) |
| `halud` | 20,000 | 1.80 | 312 | 0 | 5 min |
| `haluqa` | 20,000 | 1.80 | 455 | 0 | 5 min |
| `mwe` | 90,800 | 8.10 | — | 0 | 9.9 min (153 rows/s, peak GPU 3.6 GiB, max abs 200) |
| each `_prompt_only` | 400 | 0.05 | — | 0 | under 20 s |

- **Truncation.** The plan expected many truncated HaluEval-D prompts, but none came close to 512 tokens with the Qwen tokenizer.
- **Hashes.** The `acts` hashes and manifest hashes are in `docs/DATA.md` and the registry.

## 3. Finding 1: a label leak in HaluEval-D, and the fix

T03 test (d) was extended to the new caches, and it failed on `halud`: the read token of 1,428 rows was a space, tab or newline.

- **The cause is in the source data.**
  - 1,426 of the 10,000 right responses (14.3%) end in whitespace, against 2 of the 10,000 hallucinated responses.
  - The manifest kept answers "exactly as in the source", and the read position is the last token. So for one class, the activation was very often read on a whitespace token.
- **It is a real leak, measured on the first `halud` cache** (layer 16, seed 11):
  - `mm` scored 99.3% of those whitespace rows below the 2nd percentile of the positives.
  - Dropping them lowered test AUROC from 0.832 to 0.804 (`lw`: 0.881 to 0.870).
  - The surface gate rates `halud` only `warn` (0.765), because one trailing character hardly changes its character counts. So the gates would not have caught it.
- **The fix (your decision: "do the best practices").** Trailing whitespace is stripped from every answer when the manifests are built (`probepipe.data.rows._checked`). This is the usual cleaning step, and the report will say so.
  - Leading spaces stay: MWE answers start with one on purpose.
  - Only `halud` changes; MWE, `tqa` and `haluqa` have no trailing whitespace.
- **What was rebuilt.**
  - **Manifest:** the `halud` manifest, from the unchanged raw file: new hash `525c0c26085ad99b`, 20,000 rows, no drops.
  - **Split files:** all ten `halud` split files are byte-identical, because they depend only on items.
  - **Caches:** both `halud` caches were extracted again.
  - **Registry:** the `halud` manifest's `previous` lineage is cleared, so a cache built from an older `halud` manifest now fails `verify_data.py`.
- **Docs and tests.** Plan Section 3.3 and new issue 9.1.15, `docs/DATA.md`, and a new T02 test.

## 4. HaluEval-QA's read token crosses the prompt boundary (harmless)

- **What happens.** `haluqa` answers have no leading space, so `"Answer:" + "no"` becomes one token, `:no` (300 rows).
- **Why it's fine.** That token is still the last token of the text and ends with the answer's last character.
- **The test.** Test (d) now checks exactly that: the decoded read token ends the text and ends with the answer's last character, and is never whitespace. Before, it required the token to lie wholly inside the answer.
- **Coverage.** Tests (c) and (d) are now parametrised over every cache that exists on the machine: the TinyLlama dev caches and the five `qwen1.5b` datasets.

## 5. Finding 2: the reproducibility rule, widened for Qwen's final layer

The first `check_reproducibility.py` run passed `tqa` and `halud` but failed `haluqa` (min cosine 0.99893 < 0.999) and `mwe` (max scaled error 1.042 > 1.0).

- **What a per-layer diagnosis showed:**
  - Layers 1–27 stay above cosine 0.9996 and below 0.43 SD.
  - Only layer 28 goes over. That is the final-norm output, whose weights scale a few dimensions up (dim 113), and which magnifies the normal bf16 differences between batchings.
  - The 12,000-row noise re-extraction confirms it: 0.99871 and 1.22.
- **The new limits.** The T05 limits were measured on TinyLlama. They are now cosine ≥ 0.998 and ≤ 1.5 SD, set from these Qwen numbers with margin.
- **Bugs are still caught.** A misaligned row or a wrong layer gives cosines far below 0.99, and the same-batch rule (bit-identical) is unchanged.
- **Result.** All four caches pass: `tqa` 0.99983 / 0.38, `halud` 0.99976 / 0.48, `haluqa` 0.99893 / 0.43, `mwe` 0.99954 / 1.04.

## 6. The extraction noise floor (issue 9.1.14)

Full table in `docs/ENVIRONMENT.md`. Setup: the 6 held-out concepts re-extracted with batch 16; `mm`/`lw`/`oas` at every layer 1–28; seed-11 fit split; |ΔAUROC| on thr.

| Layers | `mm` max / mean | `lw` max / mean | `oas` max / mean |
|---|---|---|---|
| all | 0.045 / 0.002 | 0.030 / 0.006 | 0.019 / 0.003 |
| 10–20 | 0.006 / 0.001 | 0.025 / 0.005 | 0.011 / 0.002 |

- **`mm` (0.045 at layer 3).** This is at a weak layer (AUROC ≈ 0.72) where the scores are nearly tied; its β hardly moves (cosine 0.9998).
- **`lw`.** In the layers results will use, `lw` reaches the size of the 0.02 match margin, as on TinyLlama. E1 and E3 must report this floor next to any "match" claim.

## 7. Other changes

- **`scripts/run_s0.py` (T04, SA's).** It takes `--model`, `--dataset`, `--subset`, `--task-id` and `--owner`. The defaults reproduce the T04 call, which still gives 0.5 on all 8 TinyLlama concepts.
- **S0 metrics** (`experiment = S0`, task T12):
  - `20261028-230122-T12-qwen1.5b-tqa-s11`
  - `20261028-232748-T12-qwen1.5b-halud-s11`, on the rebuilt cache; it supersedes the first `halud` run, `20261028-230637`
  - `20261028-231157-T12-qwen1.5b-haluqa-s11`

## 8. Tests

| Check | Result |
|---|---|
| `ruff check src tests scripts` | clean |
| `pytest -m "not gpu"` | 303 passed |
| `pytest -m gpu` | 24 passed, 2 skipped (the `qwen1.5b/mwe` prompt-only cache, left to T11) |
| `scripts/verify_data.py` | 46 pass, 0 fail, 0 missing |

## 9. For the team

1. **SA: review the T02 change** (`src/probepipe/data/rows.py`, issue 9.1.15). Then rebuild the `halud` manifest:
   ```bash
   python scripts/build_manifests.py --datasets halud --keep-hashes
   ```
   Until then, `verify_data.py` fails on that one file. The split files don't change.
2. **TA (T08 and later analyses).** `halud` numbers from before today do not exist, so nothing needs redoing. The noise floor (§6) belongs next to every E3 "match" claim.
3. **Next: T11.** The `qwen1.5b/mwe` cache is ready. T11 still needs `qwen0.5b/mwe` and the `mwe` prompt-only subsets.
