# Environment

The pinned package list is `env/requirements.lock.txt`. It is the project brief's frozen environment, copied here because the Windows workstation was not the machine that created the repository. `env/python_version.txt` records `3.12`, which is inside the range the pins allow (3.11 through 3.14). Re-export the lockfile on the workstation only if an installed version differs from this file. Do not add, remove, upgrade, or downgrade a package. `bitsandbytes` is installed on the workstation and is never imported.

## Workstation variables

Set these once on the workstation:

- `HF_HOME` points at a folder on the large drive, so model downloads do not fill the system drive.
- `HF_HUB_DISABLE_SYMLINKS_WARNING=1`. Windows cannot always create symlinks in the Hub cache. The warning is silenced and behaviour is unchanged.
- Do not set `HDF5_USE_FILE_LOCKING=FALSE`. HDF5 locking stays on. One process writes a cache file at a time, to a `.partial.h5` name, and renames it when the write is finished.
- `MLFLOW_ALLOW_FILE_STORE=true`. MLflow 3.16 refuses the local `mlruns/` file store unless this is set. The run wrapper sets it. Do not switch the project to a database store.

Enable `LongPathsEnabled` in the Windows registry and record the NVIDIA driver version here after the first workstation login. The driver must be from the 580 series or newer. The GPU is an RTX 3060 Ti (8 GB). Paths in the repository and the cache stay within 200 characters. Filenames use only `[a-z0-9._-]`.

If the repository is on the system drive, make `data/`, `probes/`, `results/runs/`, and `mlruns/` junction points to the large drive and note the junction targets here.

Llama-3.1-8B is gated. MB accepted the licence on the Hub and logged in on the workstation on 2026-11-10.

## This initialisation

T01 was initialised on macOS (Apple M3), not on the RTX 3060 Ti workstation. GPU smoke checks are implemented in `scripts/smoke_test.py` and are expected to fail on this machine. Re-run that script on the workstation and commit the new `logs/smoke/smoke_<date>.txt` when all nine checks pass.

## Workstation (2026-10-12)

The RTX 3060 Ti workstation runs Windows 11 Home (build 26200), NVIDIA driver 591.86 (CUDA 13.1 driver, 580 series or newer as required), Python 3.12.10 and `torch==2.14.0+cu130`. `LongPathsEnabled` is set to 1. Windows Smart App Control is off, because it blocks the unsigned DLLs of CUDA PyTorch and scikit-learn. Developer Mode is on, so the T02 reproducibility test can create symlinks. `HF_HOME` is `D:\hf_cache`. The repository is on `C:`; no junction points are set yet. The smoke test passes all nine checks (`logs/smoke/smoke_20261012.txt`).

## Extraction throughput (T03)

TinyLlama, fully on the GPU, batch 32, `max_len` 512, float16 storage, rows sorted by length inside 2,048-row windows:

| Cache | Rows | Wall time (s) | Rows per second | Peak GPU memory (GiB) | Max abs activation |
|---|---|---|---|---|---|
| `data/cache/tinyllama/mwe_dev.h5` | 16,000 | 75.9 | 210.7 | 2.68 | 32.25 |
| `data/cache/tinyllama/mwe_dev_prompt_only.h5` | 3,200 | 15.4 | 207.8 | 2.61 | 26.88 |

`mwe_dev.h5` is 1.52 GB on disk, in line with the 1.5 GB estimate of the implementation plan (Section 7.4).

## Offloaded extraction of Qwen2.5-7B (T18, 2026-11-07)

NVIDIA driver 610.88. `device_map` auto with `max_memory` GPU 5.5GiB, CPU 26GiB: 7 of 28 blocks on the GPU, 21 on the CPU. Batch 32, `max_len` 512, float16 storage, rows sorted by length inside 2,048-row windows. Weights are streamed to the GPU for each forward pass, so every block is computed on the GPU in bf16.

| Cache | Rows | Wall time (s) | Rows per second | Peak GPU memory (GiB) | Max abs activation |
|---|---|---|---|---|---|
| `data/cache/qwen7b/mwe.h5` | 90,800 | 5,076.9 | 17.9 | 5.59 | 330 |
| `data/cache/qwen7b/mwe_prompt_only.h5` | 18,400 | 1,034.0 | 17.8 | 5.52 | 296 |

About 8.5 times slower than `qwen1.5b` on the GPU alone (153 rows/s), and well inside the plan's 24 h limit, so batch 32 was kept. Free RAM at the start was 15.8 GB of 31.8 GB; the system stayed responsive. Smoke test: all nine checks pass (`logs/smoke/smoke_20261107.txt`).

## Offloaded extraction of Llama-3.1-8B (T18, 2026-11-10)

Same settings as `qwen7b`. Revision `0e9e39f249a16976918f6564b8830bc894c89659`. 8 of 32 blocks on the GPU, 24 on the CPU.

| Cache | Rows | Wall time (s) | Rows per second | Peak GPU memory (GiB) | Max abs activation |
|---|---|---|---|---|---|
| `data/cache/llama8b/mwe.h5` | 90,800 | 5,526.4 | 16.4 | 5.49 | 38.75 |
| `data/cache/llama8b/mwe_prompt_only.h5` | 18,400 | 1,129.4 | 16.3 | 5.44 | 35.50 |

## Benchmark machine (2026-10-27)

CPU benchmarks are measured on one machine, TA's laptop, so they stay comparable: Intel Core i5-1155G7 (4 cores, 8 threads, 2.5 GHz), 7.8 GB RAM, Windows 11 Home (build 26300), Python 3.12.10 with the lockfile versions (`env/requirements-local.txt`; no GPU, no torch). It is not the RTX 3060 Ti workstation. A laptop i5 is likely slower than the i7-12th gen the implementation plan's budget assumes (Section 7.4), so its times are likely conservative; this has not been measured.

## Baseline fit time (T08)

The full `cvlr` grid (22 λ × 2 scalings × 5 folds, plus the refit: 221 fits), `n_jobs` 4, on the benchmark machine. `fit_seconds` as the estimator records it.

| Data | D | n | First fit in a process (s) | Every later fit (s) |
|---|---|---|---|---|
| random, `tests/test_baselines.py -m gpu` | 1536 | 1,000 | 6.8–8.1 | 3.2–3.6 |
| TinyLlama development cache, copied layer 13, seed 11, 8 concepts | 2048 | 1,000 | — | 8.8–32.0 (per concept) |

The first fit in a process includes about 4 s of starting the 4 joblib workers; later fits reuse them, so the later-fit column is the one that counts for experiments, which run thousands of fits per process. Real activations converge more slowly than random data, so the TinyLlama row is the better guide to the real cost. The plan's estimate of 0.2–0.5 s per fit with 4 jobs (Section 7.4, at D = 1536, n = 800) gives 11–28 s per grid; on real data at the larger D = 2048 this machine takes 8.8–32.0 s, so it is at the budget, a little over it on the slowest concept. The same input gives a bit-identical β with `n_jobs` 1 or 4; `n_jobs` 1 took 15.2 s against 10.5–14.2 s with 4 jobs on `agreeableness`, because on 4 cores the numerical library already uses most of them.

## Extraction noise floor on the main model (T12, 2026-10-28)

Plan issue 9.1.14. Run `20261028-232931-QC-qwen1.5b-mwe-s11`:
`python scripts/measure_extraction_noise.py --model qwen1.5b --cache mwe --concepts held_out --batchings 16:1000 --layers 1 … 28`.

The 12,000 rows of the 6 held-out concepts of `qwen1.5b/mwe` were extracted a second time with batch 16 and 1,000-row windows (the cache used batch 32 and 2,048-row windows). `mm`, `lw` and `oas` were fitted on the seed-11 fit split of each copy at every layer 1 … 28 and scored on the thr split.

- **Activations.** 643 of 12,000 rows are bit-identical. Min cosine 0.99871; max error 1.22 standard deviations of the dimension. The worst values are at layer 28, the final norm, whose weights scale a few dimensions up. Layers 1 … 27 stay above cosine 0.9996.
- **Probe AUROC change |Δ|, per estimator, over 6 concepts:**

| Layers | `mm` max / mean | `lw` max / mean | `oas` max / mean |
|---|---|---|---|
| all 1 … 28 | 0.045 / 0.002 | 0.030 / 0.006 | 0.019 / 0.003 |
| 1 … 9 | 0.045 / 0.004 | 0.030 / 0.008 | 0.019 / 0.004 |
| 10 … 20 | 0.006 / 0.001 | 0.025 / 0.005 | 0.011 / 0.002 |
| 21 … 28 | 0.013 / 0.002 | 0.023 / 0.004 | 0.018 / 0.002 |
| 14 (middle) | 0.004 / 0.002 | 0.015 / 0.007 | 0.007 / 0.002 |
| 16 (copied) | 0.006 / 0.003 | 0.021 / 0.004 | 0.005 / 0.002 |

- **Over 0.02.** 11 of 168 (layer, concept) pairs for `lw`, 2 for `mm`, 0 for `oas`.
- **β cosine.** The lowest direction cosine between the two copies is 0.41 for `lw`, 0.77 for `oas` and 0.993 for `mm`.
- **Reading the numbers.** The largest `mm` change (0.045, layer 3) is at a layer where the probe is weak (AUROC ≈ 0.72) and the scores are nearly tied, so tiny activation changes reorder them; its β barely moves (cosine 0.9998). In the layers results will use (10 … 20), `mm` and `oas` move by about 0.01 at most, while `lw` reaches 0.025, the size of the 0.02 match margin, as on TinyLlama. E1 and E3 report this floor next to every "match" claim.
