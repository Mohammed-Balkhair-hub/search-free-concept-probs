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
