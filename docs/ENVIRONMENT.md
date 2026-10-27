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

Llama-3.1-8B is gated. Accept the licence on the Hub before week 8 and record the date here.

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

## Benchmark machine (2026-10-27)

CPU benchmarks are measured on one machine, TA's laptop, so they stay comparable: Intel Core i5-1155G7 (4 cores, 8 threads, 2.5 GHz), 7.8 GB RAM, Windows 11 Home (build 26300), Python 3.12.10 with the lockfile versions (`env/requirements-local.txt`; no GPU, no torch). It is not the RTX 3060 Ti workstation. A laptop i5 is likely slower than the i7-12th gen the implementation plan's budget assumes (Section 7.4), so its times are likely conservative; this has not been measured.

## Baseline fit time (T08)

The full `cvlr` grid (22 λ × 2 scalings × 5 folds, plus the refit: 221 fits), `n_jobs` 4, on the benchmark machine. `fit_seconds` as the estimator records it.

| Data | D | n | First fit in a process (s) | Every later fit (s) |
|---|---|---|---|---|
| random, `tests/test_baselines.py -m gpu` | 1536 | 1,000 | 6.8–8.1 | 3.2–3.6 |
| TinyLlama development cache, copied layer 13, seed 11, 8 concepts | 2048 | 1,000 | — | 8.8–32.0 (per concept) |

The first fit in a process includes about 4 s of starting the 4 joblib workers; later fits reuse them, so the later-fit column is the one that counts for experiments, which run thousands of fits per process. Real activations converge more slowly than random data, so the TinyLlama row is the better guide to the real cost. The plan's estimate of 0.2–0.5 s per fit with 4 jobs (Section 7.4, at D = 1536, n = 800) gives 11–28 s per grid; on real data at the larger D = 2048 this machine takes 8.8–32.0 s, so it is at the budget, a little over it on the slowest concept. The same input gives a bit-identical β with `n_jobs` 1 or 4; `n_jobs` 1 took 15.2 s against 10.5–14.2 s with 4 jobs on `agreeableness`, because on 4 cores the numerical library already uses most of them.
