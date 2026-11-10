# Task T18 report: extraction of Qwen2.5-7B and Llama-3.1-8B with CPU offload

**Owner:** MB. **Reviewer:** SA. **Branches:** `T18-large-model-extraction` (Qwen) and `T18-llama8b-extraction` (Llama), both merged to `main`.

**Status:** done for `qwen7b` (2026-11-07) and `llama8b` (2026-11-10, §6); every acceptance test passes on both models.

## 1. What the task asked for

| Plan item | Result |
|---|---|
| Smoke check 5 again on the day | all nine smoke checks pass (`logs/smoke/smoke_20261107.txt`); `qwen7b` offload peak 5.13 GiB |
| `data/cache/qwen7b/mwe.h5`, 46 concepts, all layers, bf16, offloaded | 90,800 rows × 29 layers × 3,584, 18.9 GB |
| prompt-only subset | `data/cache/qwen7b/mwe_prompt_only.h5`, 18,400 rows (200 items per concept), 3.8 GB |
| throughput and peak memory in `docs/ENVIRONMENT.md` | new section "Offloaded extraction of Qwen2.5-7B" |
| S0 on the prompt-only subset | 0.500000 on all 46 concepts |
| hashes in `configs/data_registry.yaml` and `docs/DATA.md` | 2 new entries; `verify_data.py` gives 51 pass, 0 fail |
| `llama8b` caches | `data/cache/llama8b/mwe.h5` (24.6 GB) and `mwe_prompt_only.h5` (5.0 GB), §6 |
| T11 sweep for the new models (step 5) | belongs to T20, as the plan says |

## 2. Runs

| Run | What |
|---|---|
| `20261107-065851-T03-qwen7b-mwe-s11` | `python scripts/extract.py --model qwen7b --dataset mwe` |
| `20261107-082352-T03-qwen7b-mwe-s11` | `python scripts/extract.py --model qwen7b --dataset mwe --prompt-only` |
| `20261107-084144-T18-qwen7b-mwe-s11` | `python scripts/run_s0.py --model qwen7b --dataset mwe --task-id T18 --owner MB` |
| `20261107-084159-T18-qwen7b-mwe-s11` | `python scripts/check_offload_equivalence.py --model qwen7b --cache mwe` |

The first run's log records `git_dirty True`; the only change at that time was the untracked smoke log written a minute earlier, which is committed with this task.

| Cache | Rows | Wall time | Rows/s | Peak GPU (GiB) | Max abs | Truncated |
|---|---|---|---|---|---|---|
| `qwen7b/mwe.h5` | 90,800 | 1 h 25 min | 17.9 | 5.59 | 330 | 0 |
| `qwen7b/mwe_prompt_only.h5` | 18,400 | 17 min | 17.8 | 5.52 | 296 | 0 |

Batch 32 was kept: the projected time was far under the 24 h limit of step (2).

## 3. Acceptance tests

| Test | Result |
|---|---|
| (a) device map has blocks on GPU and CPU | **pass**: 7 blocks on the GPU, 21 on the CPU |
| (b) peak GPU memory < 7.5 GB | **pass**: 5.59 GiB at most |
| (c) offload equivalence, 64 rows, same batches, GPU 5.5GiB vs 3GiB | **pass**: 64 of 64 rows bit-identical (cosine 1.000000, max abs 0) |
| (d) no truncated MWE row | **pass**: 0 |
| (e) max abs activation < 60,000 | **pass**: 330, so float16 storage holds and no float32 fallback is needed |

Test (c) uses the new `scripts/check_offload_equivalence.py`. Its second split puts only 2 blocks on the GPU and 26 on the CPU. The values are bit-identical because Accelerate streams the CPU weights to the GPU for each forward pass: every block is computed on the GPU in bf16 either way. So **offloading does not change precision.**

The same script also compares the 64 rows with the stored cache, which used other batches. Min cosine is 0.99929 and max scaled error 0.41, both inside the different-batch rule (cosine ≥ 0.99, scaled error ≤ 1.5). This answers the T11 entry's request to check the limit on the larger model.

## 4. S0

The question-only probe gives 0.500000 on all 46 concepts. For every concept the positive and negative rows are identical (max pair difference 0), so the direction is zero, as on the smaller models.

## 5. Files changed

| File | Change |
|---|---|
| `scripts/check_offload_equivalence.py` | new: acceptance test (c) |
| `configs/data_registry.yaml` | two `qwen7b` cache entries |
| `docs/DATA.md` | two cache rows and the extraction note |
| `docs/ENVIRONMENT.md` | the offloaded extraction section |
| `docs/DECISIONS.md` | the T18 entry (Llama deferred, batch 32 kept, test (c) script) |
| `logs/smoke/smoke_20261107.txt` | the smoke test of the day |

No source module changed. All 353 non-GPU tests pass.

## 6. Llama-3.1-8B (2026-11-10)

MB accepted the Meta licence and logged in. The revision resolved to `0e9e39f249a16976918f6564b8830bc894c89659`; the extractor recorded it in `configs/models.yaml` and `configs/base.yaml`.

| Run | What |
|---|---|
| `20261110-082006-T03-llama8b-mwe-s11` | `python scripts/extract.py --model llama8b --dataset mwe` |
| `20261110-095404-T03-llama8b-mwe-s11` | `python scripts/extract.py --model llama8b --dataset mwe --prompt-only` |
| `20261110-101342-T18-llama8b-mwe-s11` | `python scripts/run_s0.py --model llama8b --dataset mwe --task-id T18 --owner MB` |
| `20261110-101356-T18-llama8b-mwe-s11` | `python scripts/check_offload_equivalence.py --model llama8b --cache mwe` |

| Cache | Rows | Size | Wall time | Rows/s | Peak GPU (GiB) | Max abs | Truncated |
|---|---|---|---|---|---|---|---|
| `llama8b/mwe.h5` | 90,800 × 33 layers × 4,096 | 24.6 GB | 1 h 32 min | 16.4 | 5.49 | 38.75 | 0 |
| `llama8b/mwe_prompt_only.h5` | 18,400 | 5.0 GB | 19 min | 16.3 | 5.44 | 35.50 | 0 |

| Test | Result |
|---|---|
| (a) blocks on GPU and CPU | **pass**: 8 on the GPU, 24 on the CPU |
| (b) peak GPU < 7.5 GB | **pass**: 5.49 GiB |
| (c) offload equivalence, 5.5GiB vs 3GiB (2 GPU blocks, 30 CPU) | **pass**: 64 of 64 rows bit-identical |
| (d) no truncated row | **pass**: 0 |
| (e) max abs < 60,000 | **pass**: 38.75 |

The stored cache against the new extraction (different batches): min cosine 0.99958, max scaled error 0.33, inside the rule. S0 gives 0.500000 on all 46 concepts. `verify_data.py`: 53 pass, 0 fail.

The caches are git-ignored. Upload `data/cache/qwen7b/` and `data/cache/llama8b/` to the shared drive so TA and SA can run T20 from them.
