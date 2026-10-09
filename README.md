# search-free-concept-probs

A Search-Free, Self-Rejecting Pipeline for Building Concept Probes on Language-Model Activations.

Mohammed Balkhair, Turki AlSuhaibani, and Saeed Asiri, KAUST.

You do not need a GPU to clone this repo and run the tests. Pick the section that matches your computer.

## 1. Clone

```bash
git clone https://github.com/Mohammed-Balkhair-hub/search-free-concept-probs.git
cd search-free-concept-probs
```

Use Python 3.12. On a Mac, `python3.12` is the command if `python` is something else. On Windows, `py -3.12` is the command if `python` is something else.

## 2. Mac, or Windows without the project GPU

This is the normal setup for writing code and running tests.

Mac:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r env/requirements-local.txt
python -m pip install -e .
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r env/requirements-local.txt
python -m pip install -e .
```

Check:

```bash
ruff check src tests scripts
pytest tests/ -m "not gpu"
```

`env/requirements-local.txt` is a subset of the frozen lockfile, with the same versions. It skips CUDA PyTorch, `pywin32`, and `bitsandbytes`, which do not install on a Mac. You can ignore `python scripts/smoke_test.py` here. Those GPU checks are for the workstation only.

## 3. Windows workstation with the RTX 3060 Ti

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

Do not set `HDF5_USE_FILE_LOCKING=FALSE`. Do not change package versions. `bitsandbytes` is installed and never imported.

Check:

```powershell
ruff check src tests scripts
pytest tests/ -m "not gpu"
python scripts/smoke_test.py
```

The smoke test should print nine `PASS` lines. Details are in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

## Where things live

The Python package is `probepipe` under `src/probepipe/`. Constants live in `configs/`. Shared file formats are in [docs/SCHEMAS.md](docs/SCHEMAS.md). The task plan is [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).

## Abstract

A probe is a small linear classifier that reads a concept, such as deception or hallucination, directly from a language model's internal activations. Probes are now used in deployed systems as a cheap first-stage monitor: the probe screens all traffic, and only what it flags is passed to an expensive model-based judge, as in Gemini. What goes wrong today is how probes are built: the layer, the direction method with its regularization strength, and the decision threshold are copied from another paper, grid-searched, or assumed, and, as far as we are aware, no published pipeline states when a probe should be rejected rather than reported. Our goal is a probe that is as cheap to build as the copied one and more trustworthy than the tuned one: a pipeline in which every constant is measured from the data or fixed once and stated, no search is run per concept, and validity checks can reject a probe or a dataset. We will test three hypotheses, about where probe accuracy comes from, whether closed-form regularization suffices, and how thresholds and copied constants fail, on three public datasets and four model sizes, reporting recall at a low target false-positive rate together with the rate actually achieved. A fourth dataset, whose labels follow from text length alone, will demonstrate that the rejection gate fires, and we will also measure how often each gate wrongly rejects a valid probe.
