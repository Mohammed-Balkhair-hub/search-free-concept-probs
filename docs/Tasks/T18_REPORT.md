# Task T18 report: extraction of Qwen2.5-7B with CPU offload

**Owner:** MB. **Reviewer:** SA. **Branch:** `T18-large-model-extraction`, merged to `main`.

**Status:** done for `qwen7b`; every acceptance test passes. **`llama8b` is deferred** (§6): the model is gated and its licence is not yet accepted on the workstation. The plan marks it `descope_first`.

## 1. What the task asked for

| Plan item | Result |
|---|---|
| Smoke check 5 again on the day | all nine smoke checks pass (`logs/smoke/smoke_20261107.txt`); `qwen7b` offload peak 5.13 GiB |
| `data/cache/qwen7b/mwe.h5`, 46 concepts, all layers, bf16, offloaded | 90,800 rows × 29 layers × 3,584, 18.9 GB |
| prompt-only subset | `data/cache/qwen7b/mwe_prompt_only.h5`, 18,400 rows (200 items per concept), 3.8 GB |
| throughput and peak memory in `docs/ENVIRONMENT.md` | new section "Offloaded extraction of Qwen2.5-7B" |
| S0 on the prompt-only subset | 0.500000 on all 46 concepts |
| hashes in `configs/data_registry.yaml` and `docs/DATA.md` | 2 new entries; `verify_data.py` gives 51 pass, 0 fail |
| `llama8b` cache | deferred (§6) |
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

## 6. Still open: Llama-3.1-8B

1. MB accepts the Meta licence for `meta-llama/Llama-3.1-8B-Instruct` on huggingface.co and runs `huggingface-cli login` on the workstation.
2. `python scripts/extract.py --model llama8b --dataset mwe`. This resolves and records the revision in `configs/models.yaml`. Expect about 25 GB and at least 1.5 h.
3. `python scripts/extract.py --model llama8b --dataset mwe --prompt-only`.
4. `python scripts/run_s0.py --model llama8b --dataset mwe --task-id T18 --owner MB`.
5. `python scripts/check_offload_equivalence.py --model llama8b --cache mwe`.
6. `python scripts/verify_data.py --record`, then add the rows to `docs/DATA.md` and `docs/ENVIRONMENT.md`.

The caches are git-ignored. Upload `data/cache/qwen7b/` to the shared drive so TA and SA can run T20 from it.
