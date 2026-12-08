<div align="center">

# Search-Free Concept Probes

Closed-form and tuned linear probes on language-model activations, compared as alarms.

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

A probe reads one concept, such as deception or hallucination, from a language model's hidden state. This repository builds probes with five estimators, sets an alarm threshold for a target false-positive rate, and compares the estimators as alarms. It is the code for the CS 394E final report, [report/final/main.pdf](report/final/main.pdf).

Repository: <https://github.com/Mohammed-Balkhair-hub/search-free-concept-probs>

## Contents

- [Headline result](#headline-result)
- [Setup](#setup)
- [Reproduce the results](#reproduce-the-results)
- [Datasets and models](#datasets-and-models)
- [Setup by machine](#setup-by-machine)
- [Data check](#data-check)
- [Layout](#layout)
- [Documentation](#documentation)
- [License](#license)

## Headline result

Numbers are for Qwen2.5-1.5B-Instruct, 1,000 fitting rows and a target false-positive rate of 2%, unless a line says otherwise.

1. **Same ranking, different alarm.** Three estimators (`lw`, `oas`, `cvlr`) are within 0.022 AUROC of each other on the 15 AI-risk concepts, but they differ in recall at the target rate and in how far a threshold set on the fitting data misses the target (report Section 6.1, Figure 2).
2. **The closed-form probe stops improving with more data** on the AI-risk concepts, while the tuned probe keeps improving (Section 6.2, Figure 3).
3. **A fixed shrinkage of 0.1 closes part of the gap** (Section 6.3, Table 3). On the 15 AI-risk concepts at layer 16:

| Estimator | Test AUROC | Recall at 2% FPR |
|---|---|---|
| `oas`, shrinkage from the formula | 0.877 | 0.403 |
| closed form, shrinkage fixed at 0.1 | 0.916 | 0.560 |
| `cvlr`, tuned logistic regression | 0.922 | 0.588 |

The first two results are in the frozen results file `results/canonical/results_v1.csv` (experiments E1 to E6). The third is in `results/shrinkage/` (experiment E8).

## Setup

```bash
git clone https://github.com/Mohammed-Balkhair-hub/search-free-concept-probs.git
cd search-free-concept-probs
```

Use Python 3.12. On macOS, use `python3.12` if `python` is another version. On Windows, use `py -3.12`.

Without a GPU (enough for [route A](#route-a-from-the-stored-results-no-gpu-about-a-minute) and the tests):

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r env/requirements-local.txt
python -m pip install -e .
pytest tests/ -m "not gpu"
```

With a GPU (needed for [route B](#route-b-from-the-raw-datasets-gpu)), follow [Windows workstation](#windows-workstation). All package versions are pinned in `env/requirements.lock.txt`.

## Reproduce the results

There are two routes. Route A recomputes every figure, table and number of the report from the result files stored in this repository. Route B recomputes the result files themselves from the public datasets and models.

Run every command from the repository root, with the virtual environment active.

### Route A: from the stored results (no GPU, about a minute)

```bash
python scripts/make_figures.py          # figures and tables of E1 to E6, from results/canonical/results_v1.csv
python scripts/analyse_shrinkage.py     # E8: summary, paired differences and verdicts, from results/shrinkage/
python scripts/plot_shrinkage.py        # E8 figure
python report/final/build_numbers.py    # the 266 numbers the report quotes, and Table 3
git status --short                      # shows which output files changed
```

`make_figures.py` first checks the SHA-256 of the results file against `results/canonical/FROZEN.json`. On the Windows workstation the four commands rewrite every output with identical bytes, so `git status` lists no changed file. On another system a figure file may differ in its bytes; compare the numbers in `report/final/generated/numbers.json` and `results/shrinkage/summary.csv` instead. The headline table above is in `report/final/generated/tab_E8.tex` and `results/shrinkage/summary.csv`.

To rebuild the PDF (needs a LaTeX installation with `pdflatex` and `bibtex`):

```bash
sh report/final/build.sh
```

### Route B: from the raw datasets (GPU)

This route was run on a Windows workstation with an RTX 3060 Ti (8 GB) and 32 GB of RAM. The times below are wall times on that machine. The steps reproduce the main-model results (Qwen2.5-1.5B); the other models are in the last step.

**1. Download the datasets and build the row and split files.** The four datasets are downloaded at pinned revisions and checked against stored SHA-256 hashes.

```bash
python scripts/build_manifests.py
python scripts/make_splits.py
```

**2. Extract the activations.** The model is downloaded from the Hugging Face Hub at the revision pinned in `configs/models.yaml`. The three caches take about 10 GB on disk; the largest, `mwe`, takes about 10 minutes.

```bash
python scripts/extract.py --model qwen1.5b --dataset mwe
python scripts/extract.py --model qwen1.5b --dataset tqa
python scripts/extract.py --model qwen1.5b --dataset halud
python scripts/verify_data.py
```

`verify_data.py` compares every data file with the hashes in `configs/data_registry.yaml`. A line should read `PASS`, or `MISSING` for a file not built in this route.

**3. Run an experiment and compare it with the frozen results.** Start with the shortest one. Each run prints its run ID on the last line.

```bash
python scripts/run_pipeline.py --plan E3_tqa            # about 6 minutes
python scripts/compare_to_frozen.py --run <run_id>
```

`compare_to_frozen.py` matches every row of the run to the row of the same setting in the frozen results file and prints the largest difference per metric. On the workstation a fresh run of `E3_tqa` matches all 1,500 compared values to six decimals, which is the precision of the frozen file.

The other main-model runs are compared in the same way:

| Command | Experiment | Time |
|---|---|---|
| `python scripts/run_pipeline.py --plan E3_halud` | sample-size sweep, HaluEval dialogue | 5 minutes |
| `python scripts/run_pipeline.py --plan E3_mwe` | sample-size sweep, 40 MWE concepts (result 2) | about 4 hours |
| `python scripts/run_pipeline.py --plan E1` | layer rule × estimator, 40 MWE concepts (result 1) | about 2 hours |

Most of the time is the tuned probe `cvlr`, which fits 221 logistic regressions per concept. The swept layer and the copied penalty are read from `results/derived/layer_choice.json` and `results/derived/lambda_copied.json`, which are stored in the repository. `scripts/choose_layer.py` and `scripts/choose_lambda_copied.py` describe how to recompute them.

**4. Run the fixed-shrinkage experiment (result 3).** It reads the activation caches and runs on the CPU.

A quick check, with 2 concepts and 1 seed per setting, takes about a minute and a half and writes to `results/shrinkage/quick/`:

```bash
python scripts/shrinkage_sweep.py --quick --cells qwen1.5b_mwe_L18 qwen1.5b_mwe_L16 qwen1.5b_tqa_L18 qwen1.5b_halud_L18
```

The full sweep skips a setting whose file already exists in `results/shrinkage/`. To rerun a setting, delete its file and name it:

```bash
rm results/shrinkage/qwen1.5b_tqa_L18.parquet
python scripts/shrinkage_sweep.py --cells qwen1.5b_tqa_L18      # 30 seconds
python scripts/analyse_shrinkage.py
git status --short results/shrinkage
```

On the workstation the rerun writes the same bytes as the stored file, so `git status` lists nothing. The four main-model settings are the four names of the quick check; the two MWE settings take longest. Without `--cells` the sweep runs every setting of `configs/shrinkage.yaml` and needs the caches of all three models.

**5. Other models and experiments.** Extract the `mwe` cache of the model first (`python scripts/extract.py --model <name> --dataset mwe`). The 7B model runs with CPU offload on the 8 GB GPU.

| Command | Experiment | Cache size | Time |
|---|---|---|---|
| `python scripts/run_pipeline.py --plan E4_qwen0.5b` | main comparison on Qwen2.5-0.5B | 4 GB | 1.3 hours |
| `python scripts/run_pipeline.py --plan E4_qwen7b` | main comparison on Qwen2.5-7B | 19 GB (85 minutes to extract) | 6.7 hours |

The threshold-rule experiment (`scripts/run_e2.py`), the transfer experiment (`scripts/run_e6.py`) and the gate table (`scripts/gate_table.py`) read earlier runs by their run ID, which is set in `configs/base.yaml` (`source_run`, `reference_runs`, `n_axis_runs`). Point these at your own runs before a rerun. Each script's first lines give its commands.

## Datasets and models

No dataset and no model weight is stored in this repository. `data/` is git-ignored, and `scripts/build_manifests.py` downloads the datasets. Revisions and file hashes are pinned in `configs/datasets.yaml` and `configs/concepts.yaml`; [docs/DATA.md](docs/DATA.md) is the full data card.

| Dataset | URL | Licence |
|---|---|---|
| Model-Written Evaluations (persona and advanced-AI-risk concepts) | <https://github.com/anthropics/evals>, mirror <https://huggingface.co/datasets/Anthropic/model-written-evals> | CC-BY-4.0 |
| TruthfulQA (`multiple_choice`) | <https://huggingface.co/datasets/truthfulqa/truthful_qa> | Apache-2.0 |
| HaluEval (dialogue and QA) | <https://github.com/RUCAIBox/HaluEval> | MIT |

| Model | URL | Used for |
|---|---|---|
| Qwen2.5-1.5B-Instruct | <https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct> | main model |
| Qwen2.5-0.5B-Instruct | <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct> | model-size comparison |
| Qwen2.5-7B-Instruct | <https://huggingface.co/Qwen/Qwen2.5-7B-Instruct> | model-size comparison |
| Llama-3.1-8B-Instruct (gated) | <https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct> | layer sweep only; not needed for the report |
| TinyLlama-1.1B-Chat-v1.0 | <https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0> | development and the smoke test |

## Setup by machine

| Machine | Section |
|---|---|
| Mac, or Windows without the project GPU | [macOS](#macos) or [Windows](#windows) |
| Windows workstation, RTX 3060 Ti | [Windows workstation](#windows-workstation) |

### macOS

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

### Windows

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

### Windows workstation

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
| `src/probepipe/` | Python package: data, extraction, estimators, thresholds, gates, pipeline, statistics |
| `scripts/` | Entry points: the data build, extraction, the experiment runs, the analyses, the figures, and the checks |
| `configs/` | Every constant, including the experiment plans E1 to E6 (`base.yaml`) and E8 (`shrinkage.yaml`) |
| `results/canonical/` | The frozen results file `results_v1.csv`, its hash record `FROZEN.json`, and the gate table |
| `results/shrinkage/` | Results of the fixed-shrinkage experiment E8 |
| `results/derived/` | The chosen layers, the copied penalty, and the tables of each analysis |
| `report/` | The final report (`final/`), the midterm report, and the generated figures and tables |
| `docs/` | Plan, schemas, data card, decisions, and one analysis document per experiment (`analysis/`) |
| `env/` | Pinned package versions |
| `tests/` | Pytest suite and schema fixtures |

## Documentation

| Document | Contents |
|---|---|
| [report/final/main.pdf](report/final/main.pdf) | Final report |
| [docs/analysis/](docs/analysis) | Analysis of each experiment (E1 to E6, E8, gates) |
| [docs/DATA.md](docs/DATA.md) | Data card: sources, licences, counts, construction rules |
| [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Task plan for the project |
| [docs/SCHEMAS.md](docs/SCHEMAS.md) | Shared file formats |
| [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) | Workstation variables and the smoke test |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Recorded project decisions |

## License

MIT. See [LICENSE](LICENSE).
