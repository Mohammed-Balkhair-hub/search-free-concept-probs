<div align="center">

# Search-Free Concept Probes

A search-free, self-rejecting pipeline for concept probes on language-model activations.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](env/python_version.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](env/requirements.lock.txt)
[![macOS](https://img.shields.io/badge/macOS-supported-000000?style=flat-square&logo=apple&logoColor=white)](#macos)
[![Windows](https://img.shields.io/badge/Windows-supported-0078D6?style=flat-square&logo=windows&logoColor=white)](#windows)
[![GPU](https://img.shields.io/badge/GPU-optional-76B900?style=flat-square&logo=nvidia&logoColor=white)](#windows-workstation)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/Mohammed-Balkhair-hub/search-free-concept-probs/ci.yml?style=flat-square&label=CI)](https://github.com/Mohammed-Balkhair-hub/search-free-concept-probs/actions/workflows/ci.yml)

Mohammed Balkhair · Turki AlSuhaibani · Saeed Asiri · KAUST

</div>

---

A probe reads one concept, such as deception or hallucination, from a language model's hidden state. This repository builds that probe without a per-concept search, and it can reject a probe or a dataset when a validity check fails.

Tests run on a Mac or on Windows with no GPU. Model download, activation extraction, and the smoke test run on the Windows workstation with an RTX 3060 Ti.

## Contents

- [Quick start](#quick-start)
- [macOS](#macos)
- [Windows](#windows)
- [Windows workstation](#windows-workstation)
- [Layout](#layout)
- [Documentation](#documentation)
- [License](#license)

## Quick start

```bash
git clone https://github.com/Mohammed-Balkhair-hub/search-free-concept-probs.git
cd search-free-concept-probs
```

Use Python 3.12. On macOS, use `python3.12` if `python` is another version. On Windows, use `py -3.12`.

| Machine | Section |
|---|---|
| Mac, or Windows without the project GPU | [macOS](#macos) or [Windows](#windows) |
| Windows workstation, RTX 3060 Ti | [Windows workstation](#windows-workstation) |

## macOS

![macOS](https://img.shields.io/badge/macOS-000000?style=flat-square&logo=apple&logoColor=white)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r env/requirements-local.txt
python -m pip install -e .
ruff check src tests scripts
pytest tests/ -m "not gpu"
```

`env/requirements-local.txt` uses the same versions as the frozen lockfile. It leaves out CUDA PyTorch, `pywin32`, and `bitsandbytes`. Skip `python scripts/smoke_test.py` on a Mac. That script is for the workstation.

## Windows

![Windows](https://img.shields.io/badge/Windows-0078D6?style=flat-square&logo=windows&logoColor=white)

PowerShell, for a Windows PC that is not the GPU workstation:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r env/requirements-local.txt
python -m pip install -e .
ruff check src tests scripts
pytest tests/ -m "not gpu"
```

## Windows workstation

![NVIDIA](https://img.shields.io/badge/RTX%203060%20Ti-76B900?style=flat-square&logo=nvidia&logoColor=white)

Use this machine for model downloads, activation extraction, and the smoke test.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.14.0+cu130 --index-url https://download.pytorch.org/whl/cu130
Get-Content env/requirements.lock.txt | Where-Object {
  $_.Trim() -ne "" -and -not $_.Trim().StartsWith("#") -and -not $_.Trim().StartsWith("torch==")
} | Set-Content env/requirements.workstation.txt
python -m pip install -r env/requirements.workstation.txt
python -m pip install -e .
```

Set these once, then open a new terminal:

- `HF_HOME` points at a folder on the large drive.
- `HF_HUB_DISABLE_SYMLINKS_WARNING=1`

Leave HDF5 file locking on. Do not change package versions. `bitsandbytes` is installed and is never imported.

```powershell
ruff check src tests scripts
pytest tests/ -m "not gpu"
python scripts/smoke_test.py
```

The smoke test should print nine `PASS` lines. Workstation notes are in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

## Data check

`data/` is not in git, so each machine builds its own manifests, splits and caches. After building them, and before running experiments, check them against the shared hashes in `configs/data_registry.yaml`:

```bash
python scripts/verify_data.py
```

Every line should read `PASS` (or `MISSING` for files you have not built). A `FAIL` means your copy differs from the one the results use.

## Layout

| Path | What it holds |
|---|---|
| `src/probepipe/` | Python package |
| `configs/` | Every constant, including experiments E1–E6 |
| `env/` | Pinned package versions |
| `tests/` | Pytest suite and schema fixtures |
| `docs/` | Plan, schemas, and environment notes |
| `scripts/` | Smoke test, the manifest build, splits, activation extraction, the S0 check, the data check, the cache reproducibility and extraction-noise checks, and a dummy logged run |

## Documentation

| Document | Contents |
|---|---|
| [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Task plan for the project |
| [docs/SCHEMAS.md](docs/SCHEMAS.md) | Shared file formats |
| [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) | Workstation variables and the smoke test |
| [docs/DATA.md](docs/DATA.md) | Data card: sources, licences, counts, construction rules |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Recorded project decisions |

## License

MIT. See [LICENSE](LICENSE).
