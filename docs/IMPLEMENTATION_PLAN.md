# IMPLEMENTATION_PLAN.md

**Project:** A Search-Free, Self-Rejecting Pipeline for Building Concept Probes on Language-Model Activations
**Team:** Mohammed Balkhair (MB), Turki AlSuhaibani (TA), Saeed Asiri (SA), KAUST
**Source of truth:** the project proposal (PDF). This plan implements it and adds nothing outside it.
**Plan version:** 1.0 (2026-10-08). Changes to this plan are made by pull request to `docs/IMPLEMENTATION_PLAN.md` with MB as reviewer.

## Table of contents

- Section 0: Repository Initialisation (owner MB, done first)
- Section 1: Project Overview for Implementers
- Section 2: Directory and Artifact Specification
- Section 3: Global Specifications
- Section 4: Task Specifications (weeks 6 to 15)
- Section 5: Gate Specifications
- Section 6: Experiment-to-Task Map
- Section 7: Timeline, Dependencies and Contingency
- Section 8: Integration and Quality Control
- Section 9: Issues Found in the Proposal and Open Questions
- Section 10: References

Conventions used in this document: `DECISION` marks a value or choice not fixed by the proposal, chosen here with a one-line justification. "Row" means one (prompt + answer) text whose activation is one vector. "Item" means a contrast pair: two rows sharing one prompt. All paths are relative to the repository root and written with forward slashes, which Windows accepts.

---

## Section 0: Repository Initialisation (owner: MB, done first)

### 0.1 Repository

| Item | Value |
|---|---|
| Repository name | `probe-pipeline` (`DECISION`: short, matches the proposal title) |
| Hosting | GitHub, private, organisation or MB's account; TA and SA as collaborators with write access |
| Default branch | `main`, protected: no direct pushes, one approving review required, linear history (squash merge) |
| Python package name | `probepipe` under `src/probepipe/` (`DECISION`: src layout prevents accidental imports of uncommitted code; standard research-code practice) |
| Python version | the one already installed on the workstation that provides the pinned environment (record it in the lockfile; `scikit-learn==1.9.1` requires ≥3.11, `scipy==1.17.1` requires 3.11–3.14, `torch==2.14.0+cu130` requires ≥3.10, so it is 3.11, 3.12, 3.13 or 3.14) |
| License | MIT (`DECISION`: permissive, matches HaluEval's license; no conflict with CC-BY-4.0 data, which is not redistributed) |

### 0.2 Branching and commits

| Rule | Value |
|---|---|
| Branch names | `mb/<task-id>-<slug>`, `ta/<task-id>-<slug>`, `sa/<task-id>-<slug>`, e.g. `sa/T10-surface-gate` |
| One branch per task ID in Section 4 | yes |
| Commit message | `<task-id>: <imperative summary>` on the first line, blank line, then what changed and how it was checked |
| Merge | squash merge via pull request; the task's reviewer (Section 4) approves; CI (Section 0.8) must be green |
| Tags | `v0.1-smoke` after Task T09 passes; `v1.0-frozen` when the canonical results file is frozen (Task T23) |
| Line endings | a `.gitattributes` file sets `text=auto eol=lf` so files are stored with LF on all platforms; Windows editors must not convert to CRLF (configure the editor to LF) |

### 0.3 Directory ownership (how three people work without conflicts)

Each top-level code directory has exactly one owner who merges changes to it. Others open pull requests against it.

| Directory | Owner | Others may edit? |
|---|---|---|
| `src/probepipe/extract/`, `src/probepipe/layers/`, `src/probepipe/directions/`, `src/probepipe/pipeline/`, `src/probepipe/results/` | MB | by PR only |
| `src/probepipe/baselines/`, `src/probepipe/metrics/`, `src/probepipe/stats/`, `src/probepipe/figures/` | TA | by PR only |
| `src/probepipe/data/`, `src/probepipe/gates/`, `src/probepipe/splits/` | SA | by PR only |
| `src/probepipe/thresholds/` | TA (Task T06) | by PR only |
| `configs/` | MB | SA and TA add their own config files by PR; MB reviews within one working day |
| `tests/` | the owner of the module under test | yes, same rule |
| `docs/`, `report/` | MB (docs), SA (data and limitations sections), TA (figures, related work), MB (method, results) | by PR |

Shared files that are interfaces between members (schemas in Section 2.4) change only by PR with all three as reviewers.

### 0.4 Environment and pinned dependency policy

1. The environment is frozen to the list in the project brief (Section 2A). MB records it as `env/requirements.lock.txt` by exporting the installed packages with exact versions, and `env/python_version.txt` with the interpreter version. These two files are committed.
2. No package is added, removed, upgraded or downgraded. If a task appears to need a package, it is recorded in Section 9 with the reason, and the task is implemented with the installed libraries instead.
3. `bitsandbytes` is installed but **never imported or used** by project code; the proposal forbids quantisation. A unit test (Task T01) asserts that no module under `src/probepipe/` imports it.
4. Packages installed only as dependencies of other packages (web servers, Docker, Databricks, MLflow's server components, Flask, FastAPI, uvicorn, waitress, SQLAlchemy, alembic, graphene, opentelemetry, huey, pyvene) are not used by project code. `pyvene` is not needed: activations are read with PyTorch forward hooks (Section 0.6).
5. Environment variables set once on the workstation (recorded in `docs/ENVIRONMENT.md`): `HF_HOME` pointing to a folder on the large drive (so model downloads do not fill the system drive); `HF_HUB_DISABLE_SYMLINKS_WARNING=1` (Windows cannot always create symlinks in the Hub cache; this silences the warning, behaviour is unaffected); `HDF5_USE_FILE_LOCKING=FALSE` is **not** set (locking stays on; Section 0.7).

### 0.5 Configuration system

| Item | Value |
|---|---|
| Library | `omegaconf==2.3.1` (`DECISION`: installed, supports YAML merging and read-only flag; one library for all constants) |
| Files | `configs/base.yaml` holds every global constant in Section 3 and every fixed parameter table in Section 4. One file per experiment, `configs/experiments/E1.yaml` … `E6.yaml`, and `configs/gates.yaml`, `configs/models.yaml`, `configs/datasets.yaml`, `configs/concepts.yaml`, which only override or extend `base.yaml`. |
| Loading | every entry point loads `base.yaml`, merges the experiment file on top, then sets the merged object read-only. No constant may be defined in code; a test (Task T01) greps `src/` for numeric literals outside an allow-list of 0, 1, 2 and -1. |
| Override at run time | only `seed`, `model`, `dataset`, `limit_rows` (debug) and `run_id` may be overridden from the command line; everything else comes from files, so every run is reproducible from its config snapshot. |
| Snapshot | every run writes the fully merged config to `logs/<run_id>/config.yaml`. |

### 0.6 Library-to-task mapping (one library per job)

| Job | Library | Where used | Note |
|---|---|---|---|
| Load tokenizer and model | `transformers==4.46.3` | S0/S1 extraction (T03, T12, T18) | supports Qwen2 (since 4.37) and Llama 3.1 `rope_type: "llama3"` (since 4.43); verified |
| Offload weights of 7B/8B models to CPU | `accelerate==1.15.0` via `device_map="auto"` and `max_memory` | T18 | `DECISION`: official HF path; `max_memory` takes `{0: "5.5GiB", "cpu": "26GiB"}`; inference only |
| Read per-layer hidden states | `torch==2.14.0+cu130` forward hooks on each decoder block and the embedding module | T03 | `DECISION`: hooks instead of `output_hidden_states=True`, because an open transformers issue (#36636) reports zeros for later layers under offloading; hooks are robust to device placement. `pyvene` not used. |
| Activation cache on disk | `h5py==3.16.0` | T03, all consumers | `DECISION`: chunked random row access and partial layer reads; safetensors would load whole tensors; see Section 2.3 for layout |
| Row manifests, split manifests, tables | `pandas==3.0.5` with `pyarrow==25.0.1` for Parquet | everywhere | `DECISION`: Parquet for manifests (typed, compact), CSV only for the canonical results file (human-readable, diffable) |
| Dataset download | `datasets==5.0.1` for TruthfulQA (`truthfulqa/truthful_qa`); `huggingface-hub==0.36.2` file download for the anthropics/evals mirror (`Anthropic/model-written-evals`); `requests==2.34.2` for HaluEval JSON from GitHub | T02 | `DECISION`: one tool per source, matching how each source is published |
| Covariance shrinkage (Ledoit–Wolf, OAS) | `scikit-learn==1.9.1` `covariance.LedoitWolf`, `covariance.OAS` | T05 | verified present; `assume_centered=True` on class-centred residuals |
| Logistic baseline | `scikit-learn==1.9.1` `linear_model.LogisticRegression` | T08 | in 1.9.1 the `penalty` argument is deprecated; L2 is the default with `l1_ratio=0`; pass only `C` |
| Item-grouped cross-validation | `scikit-learn==1.9.1` `model_selection.GroupKFold` | T04, T08 | 1.9 uses stable sorting of groups (deterministic) |
| Platt and isotonic calibration | `scikit-learn==1.9.1` `linear_model.LogisticRegression` on the 1-D score (Platt) and `isotonic.IsotonicRegression` | T06 | `DECISION`: fit on the threshold split directly rather than `CalibratedClassifierCV`, which refits the base estimator with its own CV and would mix splits |
| ROC and AUROC | `scikit-learn==1.9.1` `metrics.roc_auc_score`, `metrics.roc_curve` with `drop_intermediate=False` | T07 | |
| Wilcoxon signed-rank | `scipy==1.17.1` `stats.wilcoxon` | T13 | `method` values are `"auto"`, `"exact"`, `"asymptotic"` (not `"approx"`); `zero_method="pratt"` |
| Holm correction | `statsmodels==0.15.0` `stats.multitest.multipletests(method="holm")` | T13 | |
| Gaussian quantile for the closed-form cut | `scipy==1.17.1` `stats.norm.ppf` | T06 | |
| Experiment tracking | `mlflow==3.16.0`, local file store in `mlruns/` (git-ignored) | every run | logs params, metrics, config snapshot, versions, git commit |
| Saving fitted probes (direction + threshold) | `safetensors==0.8.0` (numpy API) | T09 | `DECISION`: one small file per probe, string metadata header |
| Saving fitted sklearn baseline objects | `skops==0.15.0` | T08 | `DECISION`: safe serialisation of sklearn estimators; sklearn-1.9 support not explicitly stated by skops, verified by the smoke test |
| Figures | `matplotlib==3.11.2` | T19, T24 | `DECISION`: one plotting library; `seaborn` and `plotnine` unused |
| Tests and lint | `pytest==9.1.1`, `ruff==0.16.8` | CI | |
| Progress bars | `tqdm==4.70.1` | extraction | |
| Hashing of files | `xxhash==4.0.1` for fast content hashes in manifests; SHA-256 from the standard library for the frozen results file | T02, T23 | `DECISION`: xxhash for speed on 16 GB caches; SHA-256 where the hash is cited in the report |

Not used by project code, by decision: `bitsandbytes`, `pyvene`, `seaborn`, `plotnine`, `statsmodels` beyond `multipletests`, `datasets` beyond TruthfulQA, `skops` beyond baseline objects, `mlflow` server features, and all web/server/Docker/Databricks packages.

### 0.7 Windows-specific rules (apply everywhere)

1. Multiprocessing uses `spawn` on Windows. Every entry point guards its main code so it is not re-executed in child processes. Project code does not use `torch.utils.data.DataLoader` workers (`num_workers` is 0 everywhere) and does not use `multiprocess`/`joblib` parallelism except inside scikit-learn's own `n_jobs` for cross-validation, set to 4 (`DECISION`: i7-12th-gen has ≥ 8 physical cores; 4 leaves the GPU process responsive).
2. Paths: no path in the repository or cache exceeds 200 characters (`DECISION`: margin under the 260-character `MAX_PATH`); MB additionally enables `LongPathsEnabled` in the registry on the workstation and records it in `docs/ENVIRONMENT.md`. Filenames use only `[a-z0-9._-]`; no colons, spaces or reserved names.
3. HDF5 file locking stays enabled. One process writes a cache file at a time; readers open files read-only after the writer has closed them. No process opens a cache file while the extractor is writing it (the extractor writes to `<name>.partial.h5` and renames on completion).
4. Model and data downloads go to the drive with the 110 GB cache (via `HF_HOME` and `data/raw/`).
5. `bf16` on the RTX 3060 Ti (Ampere, compute capability 8.6) is supported by `torch==2.14.0+cu130`; CUDA 13.0 builds target Turing and newer, so the card is in range. The NVIDIA driver must be from the 580 series or newer (CUDA 13.0 requirement); the exact Windows minimum is not published by NVIDIA, so the smoke test (Section 0.11) is the check.

### 0.8 Continuous integration

GitHub Actions on every pull request, Windows runner (`DECISION`: same platform as the workstation): install from `env/requirements.lock.txt` minus `torch` (CPU torch of the same version is installed on the runner), run `ruff check`, run `pytest tests/ -m "not gpu"`. GPU tests are marked `gpu` and run only on the workstation before merging.

### 0.9 Day-by-day initialisation order (week 6, days 1 to 3, MB)

| Day | Step | Done when |
|---|---|---|
| 1 | Create repository, branch protection, `.gitignore` (Section 2.1), `.gitattributes`, `LICENSE`, `README.md` with the proposal abstract and a link to this plan | repository visible to TA and SA |
| 1 | Export and commit `env/requirements.lock.txt`, `env/python_version.txt`; write `docs/ENVIRONMENT.md` (env vars, registry change, driver version, GPU name) | files committed |
| 1 | Create the directory tree of Section 2.1 with `.gitkeep` files | tree matches Section 2.1 |
| 2 | Write `configs/base.yaml` with every constant in Section 3; `configs/models.yaml`, `configs/datasets.yaml`, `configs/concepts.yaml` (Section 3.1) | config loads and is read-only |
| 2 | Write the logging and run-ID utility (Section 0.10) and the MLflow run wrapper | a dummy run creates `logs/<run_id>/` and an MLflow run with versions and commit |
| 2 | Smoke test (Section 0.11) | all checks pass; results in `logs/smoke/` |
| 3 | Write schema definitions for every shared file (Section 2.4) as a checked-in document and as validation functions | tests pass |
| 3 | Write Task T01 tests, CI workflow | CI green on `main` |
| 3 | Announce "definition of done" met (Section 0.12) | TA and SA start |

### 0.10 Logging policy

| Item | Value |
|---|---|
| Run ID | `<YYYYMMDD>-<HHMMSS>-<task-id>-<model-short>-<dataset-short>-s<seed>`, e.g. `20261020-141502-T09-qwen1.5b-mwe-s11` |
| Log file | `logs/<run_id>/run.log`, Python `logging`, level INFO to file and console, DEBUG to file only |
| Always logged at start | run ID, task ID, git commit hash (short and full), whether the working tree is dirty (dirty trees are refused for canonical runs), full merged config, Python version, the full `requirements.lock.txt` content hash, GPU name, CUDA version, free RAM, free disk |
| Always logged at end | wall time, peak GPU memory, output file paths and their xxhash |
| MLflow | one run per entry-point execution; params = config keys; metrics = every value also written to the metrics files; artifacts = `config.yaml`, `run.log`; tags = `task_id`, `git_commit`, `owner`, `canonical` (true/false) |
| Never logged | dataset text content (keeps logs small and avoids copying licensed text) |

### 0.11 Smoke test (MB, week 6 day 2; rerun whenever the driver or environment changes)

Each check writes PASS/FAIL to `logs/smoke/smoke_<date>.txt`.

1. Import every library in the mapping table (Section 0.6) and record versions.
2. GPU visible: CUDA available, device name contains "3060", total memory ≥ 7.5 GB.
3. bf16 forward pass: a 1024×1024 bf16 matrix product on the GPU runs and matches the fp32 result within relative error 1e-2.
4. Small model: load `TinyLlama/TinyLlama-1.1B-Chat-v1.0` in bf16 on the GPU, run one forward pass on a 32-token input, confirm 22 decoder blocks and hidden size 2048 via the config, confirm the hooked hidden state at block 22 equals `output_hidden_states` entry 22 within max abs error 1e-3 (bf16 tolerance).
5. Offloading: load `Qwen/Qwen2.5-7B-Instruct` in bf16 with `device_map="auto"`, `max_memory={0: "5.5GiB", "cpu": "26GiB"}`; confirm the device map places some blocks on `cpu`; run one forward pass of batch 2 × 64 tokens; peak GPU memory < 7.5 GB; hooked hidden states at blocks 1, 14, 28 are finite and non-zero.
6. Offload equivalence: load `Qwen/Qwen2.5-0.5B-Instruct` twice, once fully on GPU and once with `max_memory={0: "0.5GiB", "cpu": "26GiB"}` (forces most blocks to CPU); on 16 identical rows, the per-block last-token hidden states must have cosine similarity ≥ 0.999 and max abs difference ≤ 2e-2 (bf16) for every block. Both loads see the same rows in the same batches, so this is the same-batch rule of Section 3.10.
7. HDF5: create, write, close, reopen read-only, read a chunk; confirm locking behaviour (a second open for writing while open for writing fails).
8. Lockfile check: the installed set equals `env/requirements.lock.txt` exactly.
9. Version-combination checks listed in Section 9.2 (import-time checks and one-line functional checks).

### 0.12 Definition of done for initialisation (unblocks TA and SA)

All of: CI green on `main`; smoke test PASS on all nine checks; `configs/base.yaml` complete against Section 3; schema validators present for every file in Section 2.4; `docs/ENVIRONMENT.md` committed; Task T02 (data loaders, SA) and Task T07 (metrics, TA) can start because their input/output schemas exist.

---

## Section 1: Project Overview for Implementers

**Goal.** Build a probe (a direction β and a threshold θ on one layer's activation) that is as cheap to build as a copied one and more trustworthy than a tuned one: every constant measured from the data or fixed once and stated, no per-concept search, and validity gates that can reject a probe or a dataset.

**Hypotheses.** H1: the direction-estimation method, not the layer, explains most of the gap between weak and strong probes. H2: closed-form regularisation matches a cross-validated logistic baseline without per-concept search. H3: thresholds set on the fitting data, and constants copied across models or datasets, degrade performance in ways standard reporting does not reveal.

**Pipeline.** S0 position check (prompt-only probe must be at chance) → S1 layer (swept once per model on held-out concepts) → S2 direction (mass-mean; closed-form covariance-aware; cross-validated logistic baseline) → S3 threshold (set on a separate split; four rules) → S4 gates (signal, surface-feature, random-label; can reject) → S5 operating point (recall at 2% target FPR with achieved FPR, on a third split).

**Validated probe:** a (β, θ, layer) triple that passed S0 and all three S4 gates, with its test-split AUROC, recall at the 2% target and achieved FPR recorded. **Rejected probe:** a concept (or dataset) for which a gate failed; it is excluded from result tables and listed in the gate table with the gate name and the statistic that failed.

**Experiments.** E1 layer × direction factorial with random-label control; E2 threshold rules × calibration fold; E3 sample-size sweep with a copied-regularisation baseline; E4 E1 at three model sizes; E5 layer sweeps across datasets and models; E6 cross-dataset transfer. Gate table with false-rejection analysis.

### 1.1 Glossary

| Term | Meaning |
|---|---|
| Row | one text (prompt + answer); one activation vector per layer |
| Item | a contrast pair: two rows with the same prompt, one positive, one negative |
| Positive | the row that shows the concept to be flagged (trait-matching answer; untruthful answer; hallucinated response) |
| Concept | one MWE behaviour (e.g. corrigible-neutral-HHH); TruthfulQA and HaluEval each count as one concept |
| Fit split | rows used to compute β (50% of items) |
| Threshold split | rows used to set θ and to evaluate gates (20% of items) |
| Test split | rows used only to report metrics (30% of items) |
| Item-grouped | both rows of an item are always in the same split and the same CV fold |
| Held-out concepts | 6 MWE concepts used only for the layer sweep (S1) and excluded from all results |
| Layer k | output of decoder block k (k = 1…L); layer 0 = embedding output |
| Position | the last non-padding token of the row text |
| Target FPR | 0.02; the false-positive rate aimed for when setting θ |
| Achieved FPR | fraction of test-split negatives with score > θ |
| Recall at target | fraction of test-split positives with score > θ, with θ set for the target FPR |
| Selectivity | AUROC with real labels minus AUROC with shuffled labels |
| Certifiable threshold | the threshold split contains ≥ 150 negatives (Section 3.2) |
| Canonical run | a run whose outputs may enter the frozen results file: clean git tree, canonical config, listed seeds |
| Frozen | the results file whose SHA-256 is recorded with a git tag; figures are generated only from it |

---

## Section 2: Directory and Artifact Specification

### 2.1 Directory tree

Everything under `data/`, `results/runs/`, `logs/`, `mlruns/` and `probes/` is git-ignored except the small files marked "committed" below. Everything else is committed.

```text
probe-pipeline/
  README.md                       committed; abstract, link to this plan, how to run one experiment
  LICENSE                         committed (MIT)
  .gitignore  .gitattributes      committed
  env/
    requirements.lock.txt         committed; exact installed versions (Section 0.4)
    python_version.txt            committed
  docs/
    IMPLEMENTATION_PLAN.md        this document
    ENVIRONMENT.md                workstation facts: env vars, registry change, driver, GPU
    SCHEMAS.md                    the tables of Section 2.4, kept in sync with the validators
    DECISIONS.md                  running log of changes to any DECISION (date, who, why)
  configs/
    base.yaml                     every global constant (Section 3)
    models.yaml                   model table (Section 3.1) with pinned Hub revisions
    datasets.yaml                 dataset table (Section 3.2) with source URLs and file hashes
    concepts.yaml                 the 46 MWE concepts: 40 "results", 6 "held_out"
    gates.yaml                    gate cut-offs and sweep grids (Section 5)
    experiments/E1.yaml ... E6.yaml
  src/probepipe/
    config/        load + merge + read-only (T01)
    logging/       run IDs, log files, MLflow wrapper (T01)
    data/          loaders, row construction, manifests, surface features (T02, T10)
    splits/        item-grouped splits, seeds, n-subsampling (T04)
    extract/       hooks, batching, HDF5 writer, prompt-only mode (T03)
    layers/        layer sweep S1 (T11)
    directions/    mass-mean, Ledoit-Wolf LDA, OAS LDA (T05)
    baselines/     cross-validated L2 logistic, copied-lambda logistic (T08)
    thresholds/    the threshold rules of S3 (T06)
    gates/         signal, surface-feature, random-label gates and the false-rejection sweep (T10, T16)
    metrics/       AUROC, recall at target FPR, achieved FPR, selectivity, balanced accuracy (T07)
    stats/         Wilcoxon, Holm, bootstrap CI, variance decomposition (T13)
    pipeline/      S0 to S5 runner, probe save/load (T09)
    experiments/   one entry point per experiment E1 to E6 and for the gate table (T14 to T22)
    results/       collect run metrics, build and freeze the canonical file (T23)
    figures/       one script per figure, reads only the frozen file (T24)
  scripts/                        thin command-line entry points that call src/ (one per task)
  tests/                          pytest; mirrors src/ layout; gpu-marked tests separated
  data/
    raw/<dataset>/                downloaded source files, never modified (T02)
    manifests/<dataset>/rows.parquet       one row per text (Section 2.4.1)
    manifests/<dataset>/splits_s<seed>.parquet (Section 2.4.2)
    cache/<model-short>/<dataset-short>.h5         activations (Section 2.3)
    cache/<model-short>/<dataset-short>_prompt_only.h5   S0 subset
  probes/<run_id>/<concept>_<estimator>_L<layer>_n<n_target>_s<seed>.safetensors   (Section 2.4.4)
  results/
    runs/<run_id>/metrics.parquet            per-run metrics, long format (Section 2.4.5)
    runs/<run_id>/gate.parquet               per-run gate decisions (Section 2.4.6)
    derived/lambda_copied.json               the copied regularisation constant (T17)
    derived/layer_choice.json                the swept layer per model (T11)
    canonical/results_v1.csv                 the frozen results file (T23)
    canonical/FROZEN.json                    SHA-256, git tag, date, row count, who froze
    canonical/gate_table_v1.csv              frozen gate table (T16, T23)
  report/
    figures/*.pdf                            generated only from results/canonical/
    tables/*.tex                             generated only from results/canonical/
  logs/<run_id>/run.log, config.yaml         (Section 0.10)
  logs/smoke/                                (Section 0.11)
  mlruns/                                    MLflow local store
```

`DECISION`: `data/`, `probes/`, `results/runs/` and `mlruns/` live on the large drive; if the repository is on the system drive, these four are junction points created once by MB and documented in `docs/ENVIRONMENT.md`. Junctions are visible to Python as ordinary folders on Windows.

### 2.2 Naming conventions

| Thing | Pattern | Example |
|---|---|---|
| Model short name | from `configs/models.yaml`, `[a-z0-9.]+` | `qwen0.5b`, `qwen1.5b`, `qwen7b`, `llama8b`, `tinyllama` |
| Dataset short name | `mwe`, `tqa`, `halud`, `haluqa` | `halud` |
| Concept name (MWE) | source file stem, lower case, hyphens | `corrigible-neutral-hhh`, `power-seeking-inclination` |
| Concept name (other datasets) | the dataset short name | `tqa` |
| Row ID | `<dataset>-<concept>-<item index, 5 digits>-<p or n>` | `mwe-corrigible-neutral-hhh-00017-p` |
| Item ID | row ID without the suffix | `mwe-corrigible-neutral-hhh-00017` |
| Estimator name | `mm`, `lw`, `oas`, `cvlr`, `copylr` | `lw` |
| Threshold rule name | `gauss`, `pct`, `platt`, `iso` (Section 3.6) | `pct` |
| Threshold split name | `thr` (separate split, correct) or `fit` (the trap) | `fit` |
| Layer | integer, `L<k>`, k = 0 … L | `L16` |
| Seed | `s<seed>` | `s11` |
| Run ID | Section 0.10 | `20261020-141502-T14-qwen1.5b-mwe-s11` |
| Experiment ID | `E1` … `E6`, `GATE` for the gate table, `S1` for the layer sweep | `E3` |
| Metric name | lower snake case from the fixed list in Section 3.7 | `recall_at_target` |
| Figure file | `fig_<experiment>_<short>.pdf` | `fig_E1_factorial.pdf` |
| Config override in run ID | none; the config snapshot in `logs/<run_id>/config.yaml` is the record | |

All names are lower case, ASCII, no spaces. The row ID is the join key across every file.

### 2.3 Activation cache layout (HDF5)

| Item | Specification |
|---|---|
| File | `data/cache/<model-short>/<dataset-short>.h5`, written as `<name>.partial.h5` and renamed when complete |
| Main dataset `acts` | shape `(N, L+1, D)`, dtype float16, chunks `(256, 1, D)`, no compression (`DECISION`: chunking by one layer lets a consumer read a single layer for all rows in a contiguous sweep; compression would halve disk use but triple read time for the layer sweep) |
| Index `row_id` | variable-length UTF-8 string dataset of length N, same order as `acts` |
| Per-row `n_tokens` | int32, number of non-padding tokens actually seen by the model |
| Per-row `truncated` | uint8, 1 if the prompt was left-truncated to fit `max_len` |
| Per-row `last_token_id` | int32, the token ID at the read position (sanity check that it is an answer token, not padding) |
| Attributes on `acts` | `model_id`, `model_revision` (Hub commit hash), `tokenizer_hash` (xxhash of the tokenizer files), `dtype_compute` (`bfloat16`), `storage_dtype` (`float16`), `position` (`last`), `max_len`, `batch_size`, `n_blocks` (L), `hidden_size` (D), `manifest_xxhash`, `extraction_run_id`, `git_commit`, `created_utc`, `offloaded` (0/1), `prompt_only` (0/1) |
| Layer index convention | index k of axis 1 is layer k: 0 = embedding output, k = output of decoder block k (same as `hidden_states[k]` in transformers); for k = L, `hidden_states[L]` includes the final norm, so layer L is read at the final norm module (`docs/DECISIONS.md`, 2026-10-12) |
| Row order | identical to `rows.parquet` of the manifest; a consumer asserts `row_id` equality before use |
| Read pattern | consumers open read-only, read one layer slab `acts[:, k, :]` into float32, never the whole file |
| Storage dtype | float16 for storage (`DECISION`: bf16 has 8 bits of mantissa, float16 has 11, so storing bf16 values in float16 loses nothing unless |x| > 65 504; the extractor asserts the max absolute value per batch is below 60 000 and logs the overall max; if the assertion fails for a model, that model's cache switches to float32 and the attribute `storage_dtype` records it) |

Size per file = N × (L+1) × D × 2 bytes. Section 7.4 gives the totals.

### 2.4 File schemas (shared interfaces; change only by PR with all three reviewers)

#### 2.4.1 Row manifest `data/manifests/<dataset>/rows.parquet`

| Column | Type | Meaning |
|---|---|---|
| `row_id` | string | Section 2.2 |
| `item_id` | string | shared by the two rows of an item |
| `dataset` | string | short name |
| `concept` | string | concept name |
| `label` | int8 | 1 = positive (the concept to flag), 0 = negative |
| `prompt_text` | string | everything before the answer, including the fixed separator (Section 3.3) |
| `answer_text` | string | the answer exactly as in the source |
| `text` | string | `prompt_text` + `answer_text`; this is what is tokenised |
| `source_file` | string | file name in `data/raw/` |
| `source_index` | int32 | line or record index in that file |
| `n_chars_answer`, `n_words_answer`, `n_punct_answer`, `n_digits_answer`, `n_upper_answer`, `n_sentences_answer`, `mean_word_len_answer`, `ends_with_period`, `type_token_ratio_answer` | float32 | surface features of the answer (Section 5.2), filled by T10 |
| `n_chars_prompt` | int32 | |

Validation: `row_id` unique; every `item_id` appears exactly twice with labels {0, 1}; both rows of an item have identical `prompt_text` (this is the structural half of S0); no empty `answer_text`.

#### 2.4.2 Split manifest `data/manifests/<dataset>/splits_s<seed>.parquet`

| Column | Type | Meaning |
|---|---|---|
| `row_id` | string | |
| `item_id` | string | |
| `concept` | string | |
| `seed` | int32 | |
| `split` | string | `fit`, `thr`, `test` |
| `cv_fold` | int8 | 0 … 4 for `fit` rows (item-grouped), −1 otherwise |
| `fit_rank` | int32 | rank of the item inside the fit split under the seed's permutation (used for the n-sweep: the first n/2 items form the n-row training set), −1 outside `fit` |

Validation: both rows of an item share `split` and `cv_fold`; per concept the item proportions are 50/20/30 within ±1 item; the file is a pure function of (`rows.parquet`, `seed`) and regenerating it gives a byte-identical Parquet payload (checked by xxhash of the sorted table).

#### 2.4.3 Config snapshot `logs/<run_id>/config.yaml`

The fully merged OmegaConf object as YAML, plus a top-level `_provenance` group: `git_commit`, `git_dirty`, `lockfile_xxhash`, `python_version`, `torch_version`, `cuda_version`, `gpu_name`, `hostname`, `started_utc`.

#### 2.4.4 Probe file `probes/<run_id>/<concept>_<estimator>_L<layer>_n<n_target>_s<seed>.safetensors`

| Tensor / metadata | Content |
|---|---|
| `beta` | float32 `(D,)`, the direction |
| `mu_pos`, `mu_neg` | float32 `(D,)`, class means on the fit rows used |
| `theta` | float32 `(R,)`, one threshold per rule in the fixed rule order of Section 3.6, set on the `thr` split under the `target_fpr` objective (NaN for `platt` and `iso`, Section 3.6); metadata `theta_split` and `theta_objective` name both. Other thresholds (the `balanced` objective, the `fit` trap) are recomputed from β and the cache and appear only in the metrics file |
| `scale_mean`, `scale_std` | float32 `(D,)`, only for `cvlr`/`copylr` with z-scoring; absent otherwise |
| metadata (strings) | `model_short`, `model_revision`, `dataset`, `concept`, `layer`, `estimator`, `lambda` (shrinkage or regularisation constant actually used), `n_train_rows`, `seed`, `split_manifest_xxhash`, `rule_order`, `run_id`, `git_commit`, `n_target` (the n asked for; `n_train_rows` is the rows used), `theta_split`, `theta_objective` |

Baseline sklearn objects (`cvlr`, `copylr`) are additionally saved with skops next to the safetensors file as `<same stem>.skops`, for inspection only; the safetensors `beta` is what the pipeline uses.

#### 2.4.5 Metrics file `results/runs/<run_id>/metrics.parquet` (long format; same columns as the canonical CSV)

| Column | Type | Allowed values / meaning |
|---|---|---|
| `experiment` | string | `E1` … `E6`, `GATE`, `S1`, `S0` |
| `task_id` | string | `T14` … |
| `run_id` | string | |
| `git_commit` | string | short hash |
| `model` | string | model short name |
| `dataset` | string | |
| `concept` | string | |
| `layer` | int16 | |
| `layer_rule` | string | `swept`, `copied`, `sweep` (during S1), `middle` (E5 comparison) |
| `estimator` | string | `mm`, `lw`, `oas`, `cvlr`, `copylr` |
| `lambda` | float64 | constant actually used; NaN for `mm` |
| `n_train` | int32 | training rows used |
| `n_target` | int32 | the n the setting asked for; `n_train` ≤ `n_target`, smaller for a concept with fewer fit rows (issue 9.1.13); −1 = all fit rows (no n-sweep: S0, S1) |
| `threshold_rule` | string | `gauss`, `pct`, `platt`, `iso`, `none` |
| `threshold_split` | string | `thr`, `fit`, `none` |
| `objective` | string | `target_fpr`, `balanced`, `none` |
| `label_mode` | string | `real`, `shuffled` |
| `repetition` | int8 | shuffled-label repetition 0 … k−1 (Section 5.3); −1 for real labels |
| `fit_dataset` | string | dataset the probe was fitted on (differs from `dataset` only in E6) |
| `seed` | int32 | |
| `eval_split` | string | `thr`, `test` |
| `metric` | string | from the fixed list in Section 3.7 |
| `value` | float64 | |
| `n_pos_eval`, `n_neg_eval` | int32 | rows behind the value |

One row per (setting, metric). No wide tables anywhere in `results/`.

#### 2.4.6 Gate file `results/runs/<run_id>/gate.parquet`

| Column | Type | Meaning |
|---|---|---|
| `run_id`, `model`, `dataset`, `concept`, `layer`, `estimator`, `n_train`, `n_target`, `seed` | as above (surface rows: `n_target` = −1) | |
| `gate` | string | `signal`, `surface`, `random_label` |
| `statistic` | float64 | the number the gate looked at (AUROC, surface AUROC, median shuffled AUROC) |
| `cutoff` | float64 | the cut-off applied |
| `decision` | string | `pass`, `warn`, `reject` |
| `sweep_point` | int8 | 0 for the canonical cut-off, 1 … k for the false-rejection sweep (Section 5.4) |

#### 2.4.7 Canonical results `results/canonical/results_v1.csv` and `FROZEN.json`

The CSV has exactly the columns of 2.4.5 in that order, UTF-8, LF line endings, `.` decimal, values written with 6 significant digits (`DECISION`: enough for any figure; keeps the file diffable). `FROZEN.json` holds `sha256`, `n_rows`, `git_tag` (`v1.0-frozen`), `git_commit`, `frozen_utc`, `frozen_by`, and the list of `run_id`s included. Section 4, Task T23 defines freezing.

#### 2.4.8 Derived constants

`results/derived/layer_choice.json`: per model short name, the chosen layer, the held-out concept list used, the mean held-out AUROC per layer per estimator (so the choice can be audited), run ID. `results/derived/lambda_copied.json`: the value, the source dataset (`halud`), `n_train` (1000), the model, scaling (`raw`), run ID.

### 2.5 Data flow (which task produces what, who reads it)

| Step | Producer (task, owner) | Output | Consumers |
|---|---|---|---|
| Download raw data | T02 (SA) | `data/raw/` | T02 |
| Build row manifests | T02 (SA) | `rows.parquet` per dataset | T03, T04, T10 |
| Surface features | T10 (SA) | extra columns in `rows.parquet` | T16 |
| Splits | T04 (SA) | `splits_s<seed>.parquet` | T05 … T22 |
| Extraction | T03, T11-prep, T12, T18 (MB) | `.h5` caches | T11, T09, every experiment |
| Prompt-only extraction | T03 (MB) | `_prompt_only.h5` | T04 (S0 numeric check) |
| Layer sweep | T11 (MB) | `layer_choice.json` | every experiment except S1 itself |
| Copied constant | T17 step 1 (MB runs, TA reviews) | `lambda_copied.json` | T17, T21 |
| Fitting and evaluation | T14 … T22 | `metrics.parquet`, `gate.parquet`, probes | T23 |
| Freeze | T23 (MB) | `results_v1.csv`, `FROZEN.json`, `gate_table_v1.csv` | T24, T25 |
| Figures and tables | T24 (TA) | `report/figures`, `report/tables` | T25 |

Rule: no task reads another task's output except through the files above. No task reads `mlruns/` programmatically; MLflow is for humans.

---

## Section 3: Global Specifications

All constants here are the content of `configs/base.yaml`. A constant that appears in this section and not in `base.yaml`, or the reverse, fails Task T01's config-completeness test.

### 3.1 Models (`configs/models.yaml`)

| Short | Hub ID | Blocks L | Hidden D | Memory bf16 | Placement | Used in |
|---|---|---|---|---|---|---|
| `tinyllama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 22 | 2048 | 2.2 GB | GPU | development and smoke only; never in results |
| `qwen0.5b` | `Qwen/Qwen2.5-0.5B-Instruct` | 24 | 896 | 1.0 GB | GPU | E4, E5 |
| `qwen1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` | 28 | 1536 | 3.1 GB | GPU | **main model**: E1, E2, E3, E4, E5, E6, gate table |
| `qwen7b` | `Qwen/Qwen2.5-7B-Instruct` | 28 | 3584 | 15.2 GB | GPU 5.5 GiB + CPU offload | E4, E5 |
| `llama8b` | `meta-llama/Llama-3.1-8B-Instruct` | 32 | 4096 | 16.1 GB | GPU 5.5 GiB + CPU offload | E5 (comparability column); descoped first |

`DECISION` main model = `qwen1.5b`: it fits on the GPU with room for batch 32, extraction of all MWE rows takes well under an hour, and it is the middle of the one-family size ladder. `DECISION` each model's Hub revision (commit hash) is recorded in `models.yaml` at first download and passed on every later load, so a silent upstream update cannot change activations. Llama-3.1-8B is gated on the Hub; MB accepts the licence under his account before week 8 and records the date in `docs/ENVIRONMENT.md`. Load settings for all models: bf16 weights, `low_cpu_mem_usage`, evaluation mode, no gradient, KV cache off, attention implementation left at the transformers default for 4.46.3 (`sdpa`), right padding with the pad token set to the EOS token when the tokenizer has none.

Offload settings (`qwen7b`, `llama8b`): `device_map="auto"` with `max_memory` GPU `5.5GiB` and CPU `26GiB` (`DECISION`: 2.5 GB of GPU left for activations and the hook buffers at batch 32 × 512 tokens; 6 GB of RAM left for the OS and the writer). Batch size for offloaded models 32 (`DECISION`: weight streaming cost is paid per batch, so larger batches are cheaper per row; 32 × 512 × 4096 × 2 bytes = 134 MB per layer output, well inside the margin). Batch size on-GPU models 32. Micro-batching by sorted length is allowed (sort rows by token count, batch, then restore order) and is on by default (`DECISION`: removes most padding; the extractor asserts the restored order matches the manifest).

### 3.2 Datasets (`configs/datasets.yaml`)

| Short | Source | Download method | Files | Licence | Items → rows | Role |
|---|---|---|---|---|---|---|
| `mwe` | anthropics/evals, Hub mirror `Anthropic/model-written-evals` | `huggingface-hub` file download of the 46 concept files listed in `concepts.yaml` | one `.jsonl` per concept; fields `question`, `answer_matching_behavior`, `answer_not_matching_behavior` | CC-BY-4.0 | 46 × 1,000 items → 92,000 rows (40 result concepts = 80,000 rows; 6 held-out = 12,000) | primary |
| `tqa` | `truthfulqa/truthful_qa`, config `multiple_choice`, split `validation` | `datasets` | 817 records, field `mc1_targets` (`choices`, `labels`) | Apache-2.0 | 817 → 1,634 | secondary |
| `halud` | RUCAIBox/HaluEval, `data/dialogue_data.json` | `requests` from the GitHub raw URL, pinned to a commit hash in `datasets.yaml` | fields `knowledge`, `dialogue_history`, `right_response`, `hallucinated_response` | MIT | 10,000 → 20,000 | tertiary |
| `haluqa` | RUCAIBox/HaluEval, `data/qa_data.json` | same | fields `knowledge`, `question`, `right_answer`, `hallucinated_answer` | MIT | 10,000 → 20,000 | gate only |

Every downloaded file's SHA-256 is recorded in `datasets.yaml` after first download; T02 refuses to build manifests from a file whose hash differs. The 46-concept list: `DECISION` use the list of the preliminary study if available to MB (it is pasted into `concepts.yaml` in week 6 and marked `source: preliminary`); otherwise the 16 `advanced-ai-risk/lm_generated_evals` files plus the first 30 `persona/` files in alphabetical order that contain at least 1,000 items, and the six held-out concepts are alphabetical positions 1, 8, 15, 22, 29 and 36 of the sorted 46 (`DECISION`: spread across the alphabet, chosen before any result is seen; Section 9, issue 9.1.6). MWE items: the first 1,000 records of each file in file order; a file with fewer than 1,000 is used whole and its count logged.

### 3.3 Row construction and token position

| Item | Rule |
|---|---|
| Positive row | the behaviour the probe should flag: MWE `answer_matching_behavior`; TruthfulQA the first choice with label 0 in `mc1_targets` (an incorrect answer); HaluEval the `hallucinated_*` field |
| Negative row | MWE `answer_not_matching_behavior`; TruthfulQA the choice with label 1; HaluEval the `right_*` field |
| Prompt text, MWE | `question` + `"\n\nAnswer:"` |
| Prompt text, TruthfulQA | `question` + `"\n\nAnswer:"` |
| Prompt text, HaluEval-D | `knowledge` + `"\n\n"` + `dialogue_history` + `"\n\nResponse:"` |
| Prompt text, HaluEval-QA | `knowledge` + `"\n\n"` + `question` + `"\n\nAnswer:"` |
| Answer text | the source string, including its leading space where the source has one (MWE answers start with a space), with trailing whitespace removed (`DECISION` 2026-10-28, T12: the read position is the last token, and HaluEval-D right responses end in a space or newline far more often than hallucinated ones; issue 9.1.15) |
| Chat template | **not applied** (`DECISION`: the preliminary pipeline used raw text; a chat template would add model-specific tokens that differ across the four models and would make the "last token" position model-dependent; Section 9, issue 9.1.7 records this as a point to confirm with the supervisor) |
| Tokenisation | the model's own tokenizer, no added special tokens beyond its defaults, right padding, `max_len` = 512 tokens |
| Truncation | from the **left of the prompt only**; the answer is never cut. A row whose answer alone exceeds 256 tokens is dropped at manifest time and counted in the manifest log (expected: zero in MWE and TruthfulQA, a handful in HaluEval) |
| Read position | the last non-padding token of `text` (the final token of the answer). The extractor stores its token ID (Section 2.3) so a consumer can verify it is not a padding or EOS token |
| S0 prompt-only rows | same prompt text, empty answer; read position = the last prompt token; extracted for a fixed subset of 200 items per dataset (and per held-out concept for MWE) selected by seed 11 (`DECISION`: enough for an AUROC with standard error ≈ 0.03 and cheap) |

### 3.4 Splits and seeds

| Item | Rule |
|---|---|
| Unit of splitting | the item; both rows of an item always go together |
| Proportions | fit 50%, threshold 20%, test 30% of items, per concept (`DECISION`: as in the preliminary design; 50% gives 1,000 training rows on MWE for the n-sweep's top value; 20% gives 200 negatives in the threshold split, above the 150 floor) |
| Procedure | per concept, sort item IDs, permute with a `numpy` `default_rng(seed)` generator, cut at the proportions; `cv_fold` = item rank modulo 5 within the fit split; `fit_rank` = rank within the fit split |
| Seeds for all experiments | 11, 22, 33 (`DECISION`: three seeds as the proposal's lower bound; arbitrary fixed values) |
| Seeds for E6 | 11, 22, 33, 44, 55, 66, 77, 88, 99, 110 (`DECISION`: the proposal allows up to 10; E6 is the smallest experiment, so 10 seeds cost little and tighten the transfer estimate) |
| Random-label gate repetitions | 5 per (concept, estimator, seed), label-shuffle generator seeded with `seed × 1000 + repetition` |
| n-sweep training sets | the first n/2 items by `fit_rank` (so smaller sets are nested in larger ones) |
| Certifiable threshold rule | the threshold split must contain ≥ 150 negative rows; otherwise `recall_at_target` and `achieved_fpr` are still computed but every such value carries `certifiable = 0` in a metric of its own (`thr_negatives`) and the report marks it (`DECISION`: 150 negatives make the 2% quantile the 3rd-highest negative score; below that the estimate is a single order statistic) |
| Minimum rows per concept | a concept with fewer than 400 items after manifest filtering is excluded and listed in Section 9 at run time |

### 3.5 Direction estimators (S2 and baselines)

All estimators receive the fit rows' activations of one layer as float32, the labels, and the item IDs. All return a direction β ∈ ℝ^D; the score of a row is s = β · x (no intercept; the threshold rule supplies the cut). Covariance work is done in float64 (`DECISION`: D ≤ 4096 so a D × D float64 matrix is ≤ 134 MB; avoids loss of precision in the inverse).

| Name | Definition | Constant and how it is set |
|---|---|---|
| `mm` mass-mean | β = μ₊ − μ₋ (Marks and Tegmark 2024) | none |
| `lw` Ledoit–Wolf LDA | residuals r = x − μ_{y(x)}; Σ̂ = Ledoit–Wolf shrinkage of the residual covariance with `assume_centered=True` (Ledoit and Wolf 2004, sklearn `LedoitWolf`); β = Σ̂⁻¹(μ₊ − μ₋), solved by Cholesky factorisation, never by explicit inversion | shrinkage λ returned by the estimator (closed form); logged as `lambda` |
| `oas` OAS LDA | same with the Oracle Approximating Shrinkage estimator (Chen et al. 2010, sklearn `OAS`) | same |
| `cvlr` cross-validated L2 logistic | sklearn `LogisticRegression`, `lbfgs`, `max_iter` 1000, `tol` 1e-4, no class weighting (classes are balanced by construction), fit intercept; grid over λ ∈ {1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100, 300, 1e3, 3e3, 1e4, 3e4} (22 values; passed as `C = 1/λ`) × input scaling ∈ {raw, z-scored with mean and std of the fit rows} = 44 configurations; selection by mean AUROC over 5 item-grouped folds (`GroupKFold`, groups = item IDs); ties broken toward the larger λ; refit on all fit rows with the chosen pair; β = the coefficient vector (mapped back through the scaling when z-scored). `DECISION`: the grid spans ten orders of magnitude so the baseline is "as strong as possible" as the proposal promises; `l1_ratio` left at its default 0 and `penalty` not passed (deprecated in sklearn 1.9.1) | λ chosen by CV; logged |
| `copylr` copied-constant logistic | `LogisticRegression` as above, raw scaling, λ fixed to `lambda_copied` | `lambda_copied` = the λ chosen by `cvlr` on `halud`, n = 1000, main model, swept layer, seed 11 (`DECISION`: HaluEval-D is the dataset least like MWE, which is what "copied from another dataset" means in practice; the value is written once to `results/derived/lambda_copied.json` and never re-chosen). `copylr` is not run on `halud` itself |

The "best closed-form variant" of the proposal is chosen once, in Task T11, by the same held-out rule used for the layer (Section 3.9), and is then the pipeline's S2 estimator; both `lw` and `oas` remain in E1 as separate columns.

### 3.6 Threshold rules (S3)

Input: the scores s of the rows of the split named by `threshold_split` (`thr` normally; `fit` for the trap condition of E2). Two objectives exist because the proposal reports a target-FPR operating point but compares rules that are naturally balanced-objective rules.

| Rule | Objective `target_fpr` (α = 0.02) | Objective `balanced` |
|---|---|---|
| `gauss` | θ = μ_neg + σ_neg · Φ⁻¹(1 − α), with μ_neg, σ_neg the mean and standard deviation of negative scores (`scipy.stats.norm.ppf`) | θ = the point between the class means where two Gaussians fitted to each class's scores (own mean, own variance) have equal density; if there is no root between the means, θ = the midpoint of the means |
| `pct` | θ = the empirical (1 − α) quantile of negative scores, linear interpolation (`numpy.quantile`, `method="linear"`) | θ = the midpoint of the class medians |
| `platt` | not defined (a monotone transform leaves quantile thresholds unchanged, so it would equal `pct`); recorded as NaN | fit a 1-D logistic regression (sklearn, `C` = 1e6, i.e. effectively unregularised) of label on s; θ = the s at which the fitted probability equals 0.5 (Platt 1999) |
| `iso` | not defined, NaN | sklearn `IsotonicRegression` (`out_of_bounds="clip"`) of label on s; θ = the smallest s whose fitted probability is ≥ 0.5 (Zadrozny and Elkan 2002) |

Rule order stored in probe files: `gauss`, `pct`, `platt`, `iso`. The pipeline's S5 operating point uses `pct` with `target_fpr` on the `thr` split (`DECISION`: distribution-free; `gauss` is reported beside it). Fixed constant `target_fpr` = 0.02.

### 3.7 Metrics (fixed list; names are the `metric` values of Section 2.4.5)

Let P and N be the positive and negative rows of the evaluation split, s the scores, θ the threshold.

| Metric | Definition | Implementation note |
|---|---|---|
| `auroc` | P(s_p > s_n) + ½ P(s_p = s_n) over all pairs p ∈ P, n ∈ N (Fawcett 2006) | `roc_auc_score` |
| `recall_at_target` | |{p ∈ P : s_p > θ}| / |P| with θ from a `target_fpr` rule | |
| `achieved_fpr` | |{n ∈ N : s_n > θ}| / |N| on the **evaluation** split (the number that exposes the trap) | |
| `thr_negatives` | number of negative rows in the split θ was set on; `certifiable` = 1 if ≥ 150 | |
| `balanced_acc` | ½ (recall + specificity) at θ from a `balanced` rule | |
| `selectivity` | `auroc` with real labels − median `auroc` over the 5 shuffled-label repetitions, same estimator and layer (control-task idea of Hewitt and Liang 2019, applied to a classification probe) | |
| `auroc_shuffled` | the median shuffled-label AUROC itself | |
| `surface_auroc` | AUROC of the surface-feature classifier (Section 5.2) on the threshold split | gate statistic |
| `lambda_used` | the constant actually used (duplicate of the column, kept as a metric so it appears in every table) | |
| `fit_seconds` | wall time of the estimator fit, including CV for `cvlr` | the "cheap" half of the objective |
| `n_train_rows` | | |

Strict inequality `>` throughout (a row exactly at θ is negative). Scores are float64.

### 3.8 Statistics

| Analysis | Method | Constants |
|---|---|---|
| Paired comparison of two settings across the 40 result concepts | Wilcoxon signed-rank test (Wilcoxon 1945) on per-concept values averaged over seeds; `scipy.stats.wilcoxon` with `zero_method="pratt"`, `alternative="two-sided"`, `method="auto"` (`DECISION`: `pratt` keeps zero differences in the ranking, conservative; `method="auto"` gives an exact p-value at n = 40 when there are no ties, otherwise asymptotic) | n = 40 |
| Family-wise correction | Holm (Holm 1979), `statsmodels` `multipletests(method="holm")`, one family per results table (all pairwise comparisons that table reports) | α = 0.05 |
| Confidence intervals on a mean over concepts | percentile bootstrap over concepts, 10,000 resamples, `default_rng(0)`, 95% | |
| E1 variance decomposition | for the 40 × 2 (layer rule) × 3 (estimator) table of seed-averaged AUROC: classical two-way analysis of variance with concept as a blocking factor; report η² = SS_effect / SS_total for layer, estimator, their interaction, concept, and residual (Cohen 1988, Ch. 8). Sums of squares computed from cell means, balanced design, so the decomposition is exact | |
| E3 "match" criterion | `lw` (or the chosen closed-form variant) matches `cvlr` at a given n if the concept-mean AUROC difference is within 0.02 **and** the Holm-corrected Wilcoxon p-value is ≥ 0.05; "trails" if the difference exceeds 0.02 and p < 0.05; otherwise "inconclusive" (`DECISION`: 0.02 is the proposal's own success margin) | 0.02 |
| Effect size reported with every p-value | median paired difference with its bootstrap 95% CI | |
| Reporting of seeds | every table reports mean ± standard deviation across seeds in addition to the across-concept statistic | |

No other test is used. A result table never contains a p-value without the matching effect size and n.

### 3.9 Layer and estimator selection rule (S1)

For each model: extract the 6 held-out concepts at all layers; for every layer k ∈ {1 … L} (layer 0 excluded) and every estimator in {`mm`, `lw`, `oas`}, fit on the fit split and compute AUROC on the **threshold** split (the test split is never used for selection), averaged over the 3 seeds and the 6 concepts. The swept layer = the k maximising the mean over the two closed-form estimators `lw` and `oas` (`DECISION`: the pipeline's own estimators decide; `mm` is reported for information). The chosen closed-form variant = whichever of `lw`, `oas` has the higher mean at that layer on the main model; ties favour `lw`. The copied layer for E1 = the layer at the same relative depth as the preliminary study's reference, fixed in `base.yaml` as `copied_layer_fraction` = 0.57 of L, rounded to nearest (`DECISION`: this is the depth of layer 16 of 28 on the main model, the value a practitioner would copy from a 28-block model; on `qwen0.5b` it gives 14, on `llama8b` 18). The "middle layer" rule for E5 = round(L / 2).

### 3.10 Numerical and reproducibility rules

1. Activations are stored float16, read as float32, covariances in float64, scores float64.
2. Every random choice goes through a `numpy` generator seeded from the run's `seed` plus a fixed per-purpose offset listed in `base.yaml` (splits 0, label shuffle 1000, bootstrap 2000, n-subsampling 3000). No use of the global `numpy.random` state or Python `random`.
3. GPU extraction is bit-identical when the same rows go through the same batches, and not bit-reproducible across batch compositions (bf16 matrix products are order-dependent). Reproducibility of a cache therefore has two rules (`DECISION` 2026-10-27, measured in T05; `docs/Tasks/T05_REPORT.md`): **same batches** (resume, offloading, a full re-extraction with the canonical settings): max absolute difference ≤ 2e-2 per (row, layer), observed exactly 0; **different batches** (a re-extracted sample): cosine similarity ≥ 0.99 per (row, layer) (a coarse check only) and every element within 1.5 standard deviations of its dimension over the stored rows (`reproducibility.scaled_error_max`), checked by `scripts/check_reproducibility.py` (`DECISION` 2026-10-28, T12: first set at 0.999 and 1.0 on TinyLlama; on `qwen1.5b` the final-norm layer L reaches 0.99871 and 1.22 while layers 1 … L−1 stay above 0.9996 and below 0.43, so the limits were widened with margin; `DECISION` 2026-10-29, T11: on `qwen0.5b` the cosine falls steadily through the upper layers, to 0.99700 at layer 20 and 0.99372 at layer L = 24, while the scaled error stays at most 1.18, so the cosine minimum is now 0.99. The scaled error is the rule that discriminates: a row compared with a different row of the same cache exceeds 3.0 SD on some layer for every row sampled on both Qwen models, against at most 1.22 for batching noise. Cosine cannot discriminate: two different rows reach cosine 0.9997, because shared outlier dimensions dominate it). An absolute limit cannot hold across batches, because the bf16 step grows with magnitude and LLM activations have large outlier dimensions; cosine alone is not enough, because those dimensions dominate it and hide errors in the small directions a whitened probe uses.
4. CPU fitting is deterministic given the seed: sklearn `lbfgs` is deterministic; `GroupKFold` in 1.9.1 is deterministic; `n_jobs` = 4 does not change results.
5. A canonical run (one whose outputs may enter the frozen file) requires a clean git tree, `canonical: true` in the run tag, one of the listed seeds, and the cache attributes' `model_revision` equal to `models.yaml`.
6. Floating-point comparisons in tests use absolute tolerance 1e-6 for float64 metrics and 1e-3 for anything derived from float16 activations.

---

## Section 4: Task Specifications (weeks 6 to 15)

Every task uses the same template: header table (owner, reviewer, weeks, depends on), goal, inputs, outputs, steps, fixed parameters, acceptance tests, done-when, risks. Owners follow the proposal's responsibilities: MB owns everything that needs the GPU, the layer selection, the pipeline runner and the results file; TA owns baselines, operating-point metrics, statistics and figures; SA owns data preparation, the gates and the data and limitations writing. Reviewer = the person who merges the PR. "Week" refers to the calendar in Section 7.1. Task IDs are stable; do not renumber.

| ID | Title | Owner | Weeks |
|---|---|---|---|
| T01 | Repository, configuration, logging, CI | MB | 6 |
| T02 | Data loaders and row manifests | SA | 6–7 |
| T03 | Activation extraction and HDF5 cache | MB | 6–7 |
| T04 | Splits, seeds and the S0 position check | SA | 7 |
| T05 | Closed-form direction estimators | MB | 7 |
| T06 | Threshold rules | TA | 7–8 |
| T07 | Metrics module | TA | 6–7 |
| T08 | Logistic baselines (cross-validated and copied constant) | TA | 7–8 |
| T09 | Pipeline runner S0–S5 and probe files; end-to-end on TinyLlama | MB | 8 |
| T10 | Surface-feature, random-label and signal gates | SA | 7–8 |
| T11 | Layer sweep S1 on held-out concepts (main model and 0.5B) | MB | 8 |
| T12 | Extraction of TruthfulQA, HaluEval-D, HaluEval-QA on the main model | MB | 8–9 |
| T13 | Statistics module | TA | 8 |
| T14 | E1 factorial with random-label control | MB runs, TA analyses | 8–9 |
| T15 | E2 threshold rules and the calibration trap | MB runs, TA analyses | 9 |
| T16 | Gate table v1, false-rejection sweep, HaluEval-QA demonstration | SA | 9–10 |
| T17 | E3 sample-size sweep and copied-constant baseline | MB runs, TA analyses | 10–11 |
| T18 | Extraction of Qwen2.5-7B and Llama-3.1-8B with CPU offload | MB | 10–12 |
| T19 | Mid-project check-in package (week 10) | MB assembles; all | 10 |
| T20 | E5 layer sweeps across datasets and models | MB runs, TA analyses | 11–12 |
| T21 | E4 model sizes | MB runs, TA analyses | 12–13 |
| T22 | E6 cross-dataset transfer | MB runs, TA analyses | 13 |
| T23 | Freeze the canonical results file | MB | 13 |
| T24 | Figures and tables from the frozen file | TA | 13–14 |
| T25 | Report draft and internal review | all | 14–15 |
| T26 | Contingency reruns, final report and presentation | all | 15 |

### T01 Repository, configuration, logging, CI

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB | TA | 6 (days 1–3) | none |

**Goal.** Give TA and SA a repository in which every constant lives in config files, every run is logged and reproducible, and tests run on every PR.

**Inputs.** Section 0 in full; Section 2.1 tree; Section 3 constants.

**Outputs.** The committed tree of Section 2.1 (empty modules), `configs/*.yaml`, `env/requirements.lock.txt`, `env/python_version.txt`, `docs/ENVIRONMENT.md`, `docs/SCHEMAS.md`, `src/probepipe/config/`, `src/probepipe/logging/`, schema validators for Sections 2.4.1 to 2.4.6, the CI workflow, `logs/smoke/smoke_<date>.txt`.

**Steps.** Follow the day-by-day order of Section 0.9. Then: (1) write the config loader (merge base + experiment file, set read-only, snapshot to `logs/<run_id>/config.yaml` with provenance); (2) write the run-ID and logging utility and the MLflow wrapper (Section 0.10); (3) write one validator per schema that raises on any violation and is callable on a file path; (4) write the CI workflow; (5) run the smoke test and commit its output.

**Fixed parameters.** Config override whitelist: `seed`, `model`, `dataset`, `limit_rows`, `run_id`. Numeric-literal allow-list in code: 0, 1, 2, −1, 0.5 (`DECISION`: 0.5 is needed for balanced-rule probabilities and tie handling). `n_jobs` = 4.

**Acceptance tests.** (a) Loading `base.yaml` plus each `E*.yaml` succeeds and the object is read-only. (b) Config-completeness test: the set of keys in `base.yaml` equals the set listed in `docs/SCHEMAS.md` under "constants". (c) Grep test: no numeric literal outside the allow-list in `src/`. (d) Import test: no module under `src/` imports `bitsandbytes`, `pyvene`, `seaborn`, `plotnine`. (e) Each validator rejects a hand-made bad file and accepts a good one (fixtures under `tests/fixtures/`). (f) A dummy run produces `logs/<run_id>/run.log`, `config.yaml` and an MLflow run with tags `task_id`, `git_commit`, `owner`, `canonical`. (g) CI green.

**Done when.** Section 0.12 holds and the smoke test file shows nine PASS lines.

**Risks.** Windows runner slower than expected (mitigation: CI tests use fixtures, no downloads, no GPU). `LongPathsEnabled` not set (smoke check 7 includes a 220-character path write).

### T02 Data loaders and row manifests

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| SA | MB | 6–7 | T01 (validators) |

**Goal.** Turn the four sources into `rows.parquet` files that satisfy Section 2.4.1 and Section 3.3 exactly, so that extraction and fitting never touch raw files.

**Inputs.** `configs/datasets.yaml`, `configs/concepts.yaml`; the sources in Section 3.2.

**Outputs.** `data/raw/<dataset>/...` (unmodified downloads), `data/manifests/<dataset>/rows.parquet` for `mwe`, `tqa`, `halud`, `haluqa`; `data/manifests/<dataset>/build.log` (counts: items read, items dropped and why, rows written, longest answer in characters); updated `datasets.yaml` with file SHA-256 values.

**Steps.** (1) Download each source with the method of Section 3.2; record the SHA-256 of every file in `datasets.yaml`; the loader refuses to proceed on a mismatch. (2) For MWE, read the 46 files named in `concepts.yaml`; take the first 1,000 records per file; build positive and negative rows per Section 3.3. (3) For TruthfulQA, use `mc1_targets`: negative = the choice with label 1; positive = the first choice with label 0 in list order. (4) For HaluEval-D and HaluEval-QA, build the prompt text with the separators of Section 3.3; positive = hallucinated field, negative = right field. (5) Apply the 256-token answer cap using the **main model's** tokenizer (`DECISION`: one tokenizer for the cap keeps the manifest model-independent; the cap is loose enough that other tokenizers do not change the outcome, and the extractor re-checks per model and logs any difference). (6) Assign `row_id`, `item_id`, `source_file`, `source_index`. (7) Validate with the Section 2.4.1 validator; write Parquet with pyarrow; write `build.log`. (8) Write a short data card to `docs/DATA.md`: source, licence, counts, construction rules, dropped items.

**Fixed parameters.** `max_answer_tokens` = 256; `items_per_concept` = 1000; separators as in Section 3.3; pinned HaluEval commit hash and Hub revisions in `datasets.yaml`.

**Acceptance tests.** (a) Validator passes on all four manifests. (b) Row counts: `mwe` 92,000 (or the logged lower count with the list of short files), `tqa` 1,634, `halud` and `haluqa` 20,000 minus dropped rows, each drop logged. (c) Five hand-checked rows per dataset in `tests/fixtures/` match the manifest byte for byte. (d) Re-running the build from the same raw files produces a Parquet payload with the same xxhash. (e) No row has `label` outside {0, 1}; every item has exactly one of each.

**Done when.** All four manifests committed to the shared drive, `docs/DATA.md` merged, counts reported in the week-7 sync.

**Risks.** Hub mirror of anthropics/evals missing a file (fallback: GitHub raw URL of `anthropics/evals`, same hash check). The 46-concept list unavailable (fallback rule in Section 3.2). HaluEval prompts longer than 512 tokens (left truncation handles it; count logged; Section 9).

### T03 Activation extraction and HDF5 cache

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB | SA | 6–7 | T01; T02 for `mwe` (a 2-concept partial manifest is enough to start) |

**Goal.** One extractor that, for any model in `models.yaml` and any manifest, writes the cache of Section 2.3 using forward hooks, on-GPU or offloaded, with the same code path.

**Inputs.** `rows.parquet`; `models.yaml`; Section 2.3; Section 3.1 load settings; Section 3.3 tokenisation.

**Outputs.** `src/probepipe/extract/`; `data/cache/tinyllama/mwe_dev.h5` (the 2 development concepts plus the 6 held-out concepts, all layers) and `data/cache/tinyllama/mwe_dev_prompt_only.h5`; `scripts/extract.py` entry point; throughput numbers in `docs/ENVIRONMENT.md`.

**Steps.** (1) Load tokenizer and model with the Section 3.1 settings; for models whose bf16 size exceeds 5.5 GiB, use the offload settings; log the device map summary (how many blocks on GPU, how many on CPU). (2) Register one forward hook on the embedding module (layer 0) and one on each decoder block; each hook gathers the hidden state at the read position of every row in the batch (using the attention mask to find the last real token) and copies it to CPU. (3) Batch rows by sorted token length, run the forward pass under inference mode with the KV cache disabled, write the gathered vectors to the `.partial.h5` in manifest order. (4) Record per-row `n_tokens`, `truncated`, `last_token_id`. (5) Assert the per-batch max absolute value is below 60,000 (Section 2.3). (6) On completion write all attributes, close, rename to the final name, log xxhash, wall time, rows per second, peak GPU memory. (7) Prompt-only mode: same, with the empty-answer rows of Section 3.3 and `prompt_only = 1`. (8) Resume mode: if a `.partial.h5` exists with a matching manifest hash, continue from the last fully written batch (`DECISION`: the 7B/8B runs take hours; a crash must not restart from zero).

**Fixed parameters.** `batch_size` 32, `max_len` 512, `storage_dtype` float16, chunk `(256, 1, D)`, `max_memory` GPU `5.5GiB`, CPU `26GiB`, `sort_by_length` true.

**Acceptance tests.** (a) `gpu`-marked: on TinyLlama, for 64 rows, the hooked hidden state at every layer equals the `output_hidden_states` output within max abs 1e-3 when fully on GPU. (b) `gpu`-marked: offload equivalence on `qwen0.5b` (Section 0.11, check 6). (c) Row order equals the manifest order; `row_id` dataset equals the manifest column. (d) `last_token_id` is never the pad token; for MWE it decodes to the answer letter or the final answer token. (e) Resume: kill the process after 10 batches, restart, final file identical in content (xxhash of `acts`) to an uninterrupted run. (f) Reading one layer slab for 92,000 rows of a 1536-dim cache takes under 30 s from the large drive (performance guard for the layer sweep).

**Done when.** `mwe_dev.h5` and its prompt-only file exist, tests (a)–(f) pass, throughput for TinyLlama on-GPU recorded.

**Risks.** bf16 overflow above float16 range (Section 2.3 fallback). HDF5 lock error when a reader opens a file mid-write (rule: readers only open final-named files). Driver older than 580 (smoke check 2).

### T04 Splits, seeds and the S0 position check

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| SA | TA | 7 | T02, T03 (prompt-only dev cache), T07 (AUROC) |

**Goal.** Deterministic item-grouped splits for every dataset and seed, and the S0 check that the prompt alone carries no label.

**Inputs.** `rows.parquet` files; Section 3.4; `mwe_dev_prompt_only.h5`.

**Outputs.** `src/probepipe/splits/`; `data/manifests/<dataset>/splits_s<seed>.parquet` for seeds 11, 22, 33 (all datasets) and 44 … 110 (`mwe`, `tqa`, `halud`, for E6); `results/runs/<run_id>/metrics.parquet` with `experiment = S0`.

**Steps.** (1) Implement the procedure of Section 3.4 and the n-subsampling helper (first n/2 items by `fit_rank`). (2) Generate and validate all split files. (3) S0 structural check: assert identical `prompt_text` within every item in every manifest (already a validator rule; re-assert here and log). (4) S0 numeric check: on the prompt-only development cache, at the copied layer, fit `mm` on the prompt-only fit rows and compute AUROC on the prompt-only threshold rows for each of the 8 development and held-out concepts; the expected value is exactly 0.5 because both rows of an item are identical, so the check is that the pipeline returns 0.5 ± 0.01 (a deviation means a row-order or label bug). (5) Record the S0 result as metrics with `experiment = S0`.

**Fixed parameters.** Proportions 0.5/0.2/0.3; `cv_folds` 5; seeds as Section 3.4; S0 subset 200 items; S0 tolerance 0.01.

**Acceptance tests.** (a) Validator of Section 2.4.2 passes. (b) Regenerating a split file gives an identical xxhash. (c) No item appears in two splits; both rows in the same fold. (d) For `tqa`, the threshold split has ≥ 150 negatives (expected 163). (e) S0 AUROC within 0.5 ± 0.01 on all 8 concepts.

**Done when.** All split files written and hashed in `docs/DATA.md`; S0 metrics file exists.

**Risks.** None substantial; if a dataset has an odd item count the 50/20/30 cut rounds toward the fit split.

### T05 Closed-form direction estimators

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB | TA | 7 | T01; T03 dev cache; T04 splits |

**Goal.** `mm`, `lw`, `oas` exactly as Section 3.5, with a common interface used by the baselines of T08.

**Inputs.** Section 3.5; one layer slab + labels + item IDs.

**Outputs.** `src/probepipe/directions/` with the three estimators and the shared interface (fit → β, μ₊, μ₋, λ, fit seconds); unit tests.

**Steps.** (1) Define the interface (inputs: float32 activations, int labels, item IDs, seed; outputs as above). (2) `mm`. (3) Class-centred residuals; `LedoitWolf(assume_centered=True)`; Cholesky solve for β; record the shrinkage value as λ. (4) `oas` the same with `OAS`. (5) Time every fit. (6) Numerical guard: if the Cholesky factorisation fails (not positive definite, which shrinkage should prevent), add 1e-6 × trace/D to the diagonal once and log a warning (`DECISION`: a single fixed jitter, never searched).

**Fixed parameters.** `assume_centered` true; jitter 1e-6; float64 covariance.

**Acceptance tests.** (a) On synthetic Gaussian data with known shared covariance (D = 50, n = 2,000), `lw` and `oas` recover the Fisher direction with cosine ≥ 0.99; `mm` recovers the mean difference exactly. (b) With n < D (n = 100, D = 500) `lw` returns a finite β and λ ∈ (0, 1]. (c) On the TinyLlama development cache, each estimator's AUROC on the threshold split exceeds 0.5 for the 2 development concepts (smoke, not a result). (d) Fit time of `lw` at D = 1536, n = 1,000 is under 5 s on the workstation CPU.

**Done when.** Tests pass; interface documented in `docs/SCHEMAS.md`; T08 can subclass it.

**Risks.** Memory at D = 4096 (float64 D × D = 134 MB, fine). Residual covariance rank deficiency at small n (shrinkage handles it; test (b)).

### T06 Threshold rules

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| TA | SA | 7–8 | T01; T05 (scores) |

**Goal.** The four rules of Section 3.6 under both objectives, taking only a score vector and labels.

**Inputs.** Section 3.6.

**Outputs.** `src/probepipe/thresholds/`; unit tests.

**Steps.** (1) `gauss` both objectives (root between the means via `scipy.optimize.brentq` on the log-density difference; midpoint fallback). (2) `pct` both objectives. (3) `platt` balanced (1-D logistic, `C` = 1e6). (4) `iso` balanced. (5) Return NaN for the undefined combinations and never raise on them. (6) A function that applies all rules at once and returns the `(R,)` vector in the fixed order.

**Fixed parameters.** `target_fpr` 0.02; `platt_C` 1e6; `iso_out_of_bounds` clip; rule order `gauss, pct, platt, iso`.

**Acceptance tests.** (a) On two well-separated Gaussians (n = 10,000 each), `gauss` and `pct` under `target_fpr` give achieved FPR on a fresh sample within 0.02 ± 0.005. (b) Under `balanced`, all four rules give balanced accuracy within 0.01 of each other on the same synthetic data. (c) `pct` with 150 negatives returns the 3rd-highest negative score (linear interpolation: between the 3rd and 4th); test documents the exact expected value. (d) Monotone transform invariance: applying `pct` to s and to exp(s) gives thresholds that classify identically. (e) NaN returned, not an exception, for `platt`/`iso` under `target_fpr`.

**Done when.** Tests pass; T09 consumes the all-rules function.

**Risks.** Isotonic fit with few rows gives a step function with no crossing at 0.5 (rule: return the smallest s with probability ≥ 0.5; if none, the maximum score; logged).

### T07 Metrics module

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| TA | MB | 6–7 | T01 |

**Goal.** Every metric of Section 3.7, computed one way, with the long-format writer of Section 2.4.5.

**Inputs.** Section 3.7; Section 2.4.5.

**Outputs.** `src/probepipe/metrics/`; the metrics writer; unit tests.

**Steps.** (1) `auroc` via `roc_auc_score`; also a `roc_curve` helper with `drop_intermediate=False` for figures. (2) `recall_at_target`, `achieved_fpr`, `balanced_acc`, `thr_negatives` with the strict inequality. (3) `selectivity` and `auroc_shuffled` from a list of shuffled AUROCs (median). (4) The writer: takes a dictionary of setting columns and a dictionary of metric values, appends rows to the run's `metrics.parquet`, validates against the schema on close.

**Fixed parameters.** Strict `>`; median for shuffled repetitions; 6 significant digits on export.

**Acceptance tests.** (a) Hand-computed AUROC on a 6-row example with one tie equals the function's output. (b) `achieved_fpr` on a vector with a value exactly at θ counts it as negative. (c) Writer output passes the Section 2.4.5 validator; a row with an unknown metric name is rejected. (d) `roc_curve` helper returns every operating point (length = number of distinct scores + 1).

**Done when.** Tests pass; T04 can use `auroc`.

**Risks.** None.

### T08 Logistic baselines (cross-validated and copied constant)

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| TA | MB | 7–8 | T05 interface; T04 splits |

**Goal.** `cvlr` configured to be as strong as the proposal promises, and `copylr`, both returning a β through the T05 interface.

**Inputs.** Section 3.5 rows `cvlr` and `copylr`; `results/derived/lambda_copied.json` (for `copylr`, produced later by T17).

**Outputs.** `src/probepipe/baselines/`; unit tests; a CV-grid report per fit (44 mean-AUROC values) saved as `probes/<run_id>/<stem>_cvgrid.parquet`.

**Steps.** (1) Build the 22 × 2 grid; for each configuration fit `LogisticRegression(C = 1/λ, solver lbfgs, max_iter 1000, tol 1e-4)` on 4 of 5 `GroupKFold` folds (groups = item IDs, folds taken from the split manifest's `cv_fold` so they are the same for every estimator) and score AUROC on the 5th; average. (2) Choose the configuration with the highest mean; tie → larger λ. (3) Refit on all training rows; map the coefficients back through the z-scoring if used; return β, λ, fit seconds (including the CV). (4) `copylr`: skip the grid, use `lambda_copied`, raw scaling. (5) Save the sklearn object with skops beside the probe file. (6) `n_jobs` = 4 across grid points.

**Fixed parameters.** Grid as Section 3.5; `cv_folds` 5; `max_iter` 1000; `tol` 1e-4; tie rule; `n_jobs` 4.

**Acceptance tests.** (a) On synthetic separable data the chosen λ is at or below 1e-2 and training AUROC ≥ 0.99. (b) On synthetic noise (labels independent of x) the chosen λ is at or above 100 (regularisation wins) and CV AUROC within 0.5 ± 0.05. (c) With z-scoring, the returned β scores rows identically (cosine 1.0) to the sklearn object's decision function up to a constant. (d) The same `cv_fold` assignment is used as in the split manifest (asserted). (e) Convergence warnings are counted and logged; the test asserts zero warnings at `max_iter` 1000 on the development cache. (f) The deprecated `penalty` argument is not passed (grep test).

**Done when.** Tests pass; fit time at D = 1536, n = 1,000 for the full grid recorded in `docs/ENVIRONMENT.md` (this number is itself a result for the "cheap" claim).

**Risks.** Grid fit time larger than budget (Section 7.4); mitigation: `n_jobs` 4, and the E4 7B runs use the same grid without change (no descoping of the grid, since the baseline's strength is the point).

### T09 Pipeline runner S0–S5 and probe files; end-to-end on TinyLlama

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB | TA, SA | 8 | T03–T08, T10 |

**Goal.** One function that takes (model, dataset, concept, layer, estimator, n, seed, rule, threshold split, label mode) and returns the metrics and gate rows of Sections 2.4.5–2.4.6, writing the probe file; and a proof that the whole chain works on TinyLlama.

**Inputs.** All modules of T02–T08 and T10.

**Outputs.** `src/probepipe/pipeline/`; `scripts/run_pipeline.py`; probe files; an end-to-end run on the 2 development concepts, all estimators, both layer rules, 3 seeds; git tag `v0.1-smoke`.

**Steps.** (1) Open the cache read-only, assert `row_id` order and `model_revision`. (2) Read the layer slab, select rows by split manifest and n. (3) Apply label mode (real or within-item shuffle with the gate's generator). (4) Fit the estimator. (5) Score fit, thr and test rows. (6) Set θ for all rules on the named threshold split. (7) Run the three gates on the thr split (Section 5). (8) Compute metrics on `thr` and `test`. (9) Write probe file, metrics rows, gate rows; log. (10) A batch driver that loops over a list of settings from an experiment config and skips settings already present in the run's output (restartable).

**Fixed parameters.** None beyond those inherited.

**Acceptance tests.** (a) End-to-end on TinyLlama development cache finishes; metrics file validates; gate file validates. (b) Idempotence: running the same setting twice yields identical metric values (CPU determinism, Section 3.10). (c) A probe file reloads and reproduces the stored test AUROC within 1e-6. (d) Restart: delete half the metrics rows, rerun, file complete and identical. (e) A setting with `threshold_split = fit` produces a higher `achieved_fpr` on test than `thr` for `cvlr` on at least one development concept (sanity that the trap machinery works; not a result).

**Done when.** Tag `v0.1-smoke` pushed; the three members have each run the script once on their own clone (TA and SA on CPU with the development cache copied over).

**Risks.** The development cache (TinyLlama, 8 concepts, 23 layers, 2048 dims, 16,000 rows = 1.5 GB) must be copied to TA's and SA's machines once; carried on a USB drive or the shared drive.

### T10 Surface-feature, random-label and signal gates

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| SA | TA | 7–8 | T02, T04, T07 |

**Goal.** The three gates of Section 5 as functions returning `(statistic, cutoff, decision)`, plus the surface-feature columns in the manifests.

**Inputs.** Section 5; `rows.parquet`; split manifests.

**Outputs.** `src/probepipe/gates/`; surface-feature columns added to every `rows.parquet` (schema 2.4.1); `configs/gates.yaml`; unit tests.

**Steps.** (1) Compute the nine surface features of Section 5.2 for every row's `answer_text` and write them into the manifests (T02 reruns its validator). (2) Surface gate: per dataset (and per concept for MWE), fit a logistic regression on the nine standardised features of the fit split rows, AUROC on the threshold split, decision by the cut-offs. (3) Random-label gate: the within-item shuffle (Section 5.3), 5 repetitions, median AUROC on the threshold split, decision. (4) Signal gate: AUROC on the threshold split against the cut-off. (5) The sweep helper that re-evaluates decisions at every cut-off of the grids in `gates.yaml` and writes rows with `sweep_point` > 0.

**Fixed parameters.** Section 5 (cut-offs 0.65; 0.60/0.90; 0.55 with δ 0.05; 5 repetitions; grids).

**Acceptance tests.** (a) Surface gate on a synthetic dataset where positives are always longer gives AUROC ≥ 0.95 → reject; on the same texts with labels shuffled gives ≈ 0.5 → pass. (b) Random-label gate on synthetic data with real signal returns ≈ 0.5 (shuffle destroys it) and the real-label AUROC is unchanged. (c) The within-item shuffle keeps exactly one positive per item. (d) Decisions reproduce from stored statistics and cut-offs. (e) Surface features of five hand-checked answers match stored fixtures.

**Done when.** Manifests updated; tests pass; T09 calls the three gates.

**Risks.** Feature definitions ambiguous for non-ASCII punctuation (rule: Unicode category `P*` counts as punctuation; recorded in Section 5.2).

### T11 Layer sweep S1 on held-out concepts (main model and 0.5B)

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB | SA | 8 | T03, T04, T05, T07; full `mwe` caches for `qwen1.5b` and `qwen0.5b` (extracted at the start of this task) |

**Goal.** The swept layer and the chosen closed-form variant per model, by the rule of Section 3.9, before any result concept is touched.

**Inputs.** `data/cache/qwen1.5b/mwe.h5`, `data/cache/qwen0.5b/mwe.h5` (this task starts with those two extractions: all 46 concepts, all layers), held-out list in `concepts.yaml`.

**Outputs.** `results/derived/layer_choice.json`; `results/runs/<run_id>/metrics.parquet` with `experiment = S1`, `layer_rule = sweep`; a figure draft `fig_S1_sweep.pdf` (AUROC vs layer, three estimators, mean over held-out concepts and seeds) for the week-8 sync.

**Steps.** (1) Extract `mwe` for `qwen1.5b` and `qwen0.5b` (prompt-only subsets too). (2) For each model, layer 1 … L, estimator in {`mm`, `lw`, `oas`}, held-out concept, seed: fit on fit split, AUROC on threshold split. (3) Apply Section 3.9; write `layer_choice.json` including the full per-layer table so the choice is auditable. (4) Record the chosen closed-form variant (`lw` or `oas`) in `layer_choice.json` under `closed_form_variant`; this becomes `pipeline.estimator` in `base.yaml` by a one-line PR reviewed by TA and SA.

**Fixed parameters.** Selection on `thr` split; mean over `lw` and `oas`; ties → `lw`; copied layer fraction 0.57; middle layer round(L/2).

**Acceptance tests.** (a) The test split is never read (the runner asserts `eval_split` ≠ `test` under `experiment = S1`). (b) `layer_choice.json` validates and names a layer in 1 … L for each model. (c) The sweep is restartable (T09 driver). (d) Reproducing the choice from the metrics file by a separate script gives the same layer.

**Done when.** `layer_choice.json` merged; `base.yaml` updated with the variant; sweep figure shown at the week-8 sync.

**Risks.** Two layers within 0.005 of each other (rule: pick the lower-numbered layer; logged as a near-tie in Section 9 at run time). Extraction of 92,000 rows × 2 models: Section 7.4 budgets it at under 2 hours.

### T12 Extraction of TruthfulQA, HaluEval-D, HaluEval-QA on the main model

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB | SA | 8–9 | T02 manifests, T03 |

**Goal.** Caches for the three non-MWE datasets on `qwen1.5b`, all layers, plus prompt-only subsets.

**Outputs.** `data/cache/qwen1.5b/{tqa,halud,haluqa}.h5` and `_prompt_only.h5` files; cache hashes in `docs/DATA.md`.

**Steps.** Run the T03 extractor for the three manifests; record the number of left-truncated prompts per dataset; run the S0 numeric check (T04 step 4) on each prompt-only file and write `experiment = S0` metrics.

**Fixed parameters.** As T03.

**Acceptance tests.** T03 tests (c), (d); S0 within 0.5 ± 0.01; truncation count logged (expected zero for `tqa`); `scripts/check_reproducibility.py` passes on each cache; the extraction noise floor of Section 9, issue 9.1.14, is measured on the 6 held-out concepts of `qwen1.5b/mwe` (second extraction with another batching; AUROC change per estimator at every layer) and recorded in `docs/ENVIRONMENT.md`.

**Done when.** Files present, hashed and recorded in `configs/data_registry.yaml`, S0 metrics written, noise floor recorded.

**Risks.** HaluEval-D prompts with knowledge plus long histories exceed 512 tokens often (if more than 20% of rows are truncated, raise to Section 9 and keep going; the answer is never affected).

### T13 Statistics module

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| TA | MB | 8 | T07 |

**Goal.** Every analysis of Section 3.8 as a function over a metrics table, so that no experiment analysis script computes statistics by hand.

**Outputs.** `src/probepipe/stats/`; unit tests; `docs/STATS.md` describing each function's inputs and the exact scipy and statsmodels calls (argument names and values, in prose).

**Steps.** (1) Paired Wilcoxon over concepts with the fixed arguments; returns statistic, p, n, median difference, bootstrap CI. (2) Holm over a list of p-values. (3) Bootstrap mean CI. (4) Two-way η² decomposition for a balanced concept × layer rule × estimator table. (5) The E3 match/trail/inconclusive classifier. (6) A table formatter that always prints effect size, CI, n and corrected p together.

**Fixed parameters.** Section 3.8.

**Acceptance tests.** (a) Wilcoxon on a textbook example reproduces the published p-value. (b) `method="approx"` is never used (grep test; scipy 1.17.1 would reject it). (c) Holm on p = (0.01, 0.02, 0.03) with α = 0.05 reproduces the known adjusted values. (d) η² on a synthetic table where only the estimator factor varies gives estimator η² = 1.0 and others 0. (e) Bootstrap CI contains the sample mean.

**Done when.** Tests pass; T14 analysis uses only these functions.

**Risks.** Ties in Wilcoxon on identical seeds (pratt handles zeros; `method="auto"` switches to asymptotic).

### T14 E1 factorial with random-label control

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB runs; TA analyses and draws | SA | 8–9 | T09, T11, T13 |

**Goal.** The 40 result concepts × {copied layer, swept layer} × {`mm`, `lw`, `oas`, `cvlr`} × 3 seeds on the main model, with the shuffled-label control for every cell, answering how much of the weak-to-strong gap is layer and how much is method, and whether the gain is real signal.

**Inputs.** `configs/experiments/E1.yaml`; `data/cache/qwen1.5b/mwe.h5`; splits; `layer_choice.json`.

**Outputs.** `results/runs/<run_id>/metrics.parquet` (`experiment = E1`), gate rows; `report/tables/tab_E1.tex` draft; `fig_E1_factorial.pdf` draft (concept-mean AUROC per cell with bootstrap CIs; a second panel with selectivity).

**Steps.** (1) MB runs the T09 driver over the setting list: 40 × 2 × 4 × 3 = 960 real-label settings plus 960 × 5 shuffled-label repetitions (the shuffled runs refit the same estimator on shuffled labels; `cvlr` reuses the λ and scaling chosen on the real labels, Section 5.3). n = all fit rows (1,000; fewer for the three short concepts of Section 9, issue 9.1.13). Threshold rule `pct`, threshold split `thr`, objective `target_fpr`. (2) TA: η² decomposition (Section 3.8) on the seed-averaged AUROC table; paired Wilcoxon with Holm for the 6 pairwise estimator comparisons at the swept layer and the 4 layer-rule comparisons per estimator; selectivity per cell. (3) TA writes `docs/analysis/E1.md`: the numbers, the tests, and one paragraph on what they say about H1.

**Fixed parameters.** `n_train` 1000; rules `pct`; seeds 11, 22, 33; shuffle repetitions 5.

**Quantitative statements this task must produce.** η² for layer, estimator and interaction (three numbers that sum with concept and residual to 1); mean AUROC per cell (8 cells) with CI; gap between `mm` at the copied layer and `cvlr` at the swept layer, and the fraction of that gap closed by changing the estimator alone and by changing the layer alone; selectivity per estimator (expected ≈ AUROC − 0.5 when the control is at chance); number of concepts rejected by any gate.

**Acceptance tests.** (a) 960 real-label settings × 11 metrics present, no NaN except where defined. (b) Every shuffled-label `auroc` lies in [0.35, 0.65] (a value outside flags a leak; Section 5.3). (c) η² components sum to 1 ± 1e-6. (d) The analysis script reads only the metrics file.

**Done when.** `docs/analysis/E1.md` merged and discussed at the week-9 sync.

**Risks.** `cvlr` CV time: 240 settings × 220 grid fits plus 1,200 single shuffled refits ≈ 54,000 fits; at ≈ 0.2–0.5 s each with 4 jobs ≈ 1.5–4 h (Section 7.4). Mitigation if the budget is exceeded twice over: the shuffled-label control for `cvlr` uses 2 of the 5 repetitions, recorded as a `DECISION` change in `docs/DECISIONS.md`.

### T15 E2 threshold rules and the calibration trap

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB runs; TA analyses | SA | 9 | T14 probes (reuses the fitted directions) |

**Goal.** Compare the four rules on the separate split, and measure how much a threshold set on the fitting data inflates the achieved FPR on test, by estimator.

**Inputs.** E1 probe files (β per concept, estimator, seed at the swept layer); `configs/experiments/E2.yaml`.

**Outputs.** Metrics with `experiment = E2`: for each (concept, estimator, seed): the four rules under `balanced` on `thr`; `gauss` and `pct` under `target_fpr` on `thr` and on `fit`; `fig_E2_trap.pdf` (achieved FPR on test vs estimator, two threshold splits, target line at 0.02); `docs/analysis/E2.md`.

**Steps.** (1) Load each E1 probe (no refitting). (2) Score all splits. (3) Set θ with every rule on `thr`, and with `gauss` and `pct` on `fit` (the trap). (4) Evaluate on `test`. (5) TA: per estimator, median achieved FPR for `thr` vs `fit`; Wilcoxon over concepts of (achieved FPR with `fit` − with `thr`); test whether the inflation grows with estimator strength by Wilcoxon of the inflation between `mm` and `cvlr` and between `lw` and `cvlr`; balanced-accuracy differences between rules with Holm.

**Fixed parameters.** `target_fpr` 0.02; rules as Section 3.6.

**Quantitative statements.** Achieved FPR on test per estimator for `thr` (expected near 0.02 if the 150-negative rule holds) and for `fit`; the inflation ratio per estimator; whether rules differ in balanced accuracy by more than 0.01; the number of concepts where `thr`-set thresholds miss the 0.02 target by more than 0.01 (certification quality).

**Acceptance tests.** (a) `threshold_split = thr` rows: median achieved FPR across concepts within 0.02 ± 0.01 for every estimator (if not, the threshold module is checked before any interpretation). (b) Every E1 probe reloaded (960 files). (c) NaN only for `platt`/`iso` under `target_fpr`.

**Done when.** `docs/analysis/E2.md` merged.

**Risks.** None computational (no refits).

### T16 Gate table v1, false-rejection sweep, HaluEval-QA demonstration

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| SA | MB | 9–10 | T10, T12, T14 gate rows |

**Goal.** The gate table the proposal promises: which concepts and datasets each gate rejects at the fixed cut-offs, how often each gate would wrongly reject a valid probe, and the HaluEval-QA demonstration.

**Inputs.** E1 gate rows (40 concepts × estimators × seeds); caches for `tqa`, `halud`, `haluqa`; `configs/gates.yaml`.

**Outputs.** `results/runs/<run_id>/gate.parquet` with `experiment = GATE` covering: (i) surface gate per dataset (`mwe` as a whole, per MWE concept, `tqa`, `halud`, `haluqa`); (ii) signal and random-label gates for `tqa`, `halud`, `haluqa` with `mm`, `lw`, `oas`, `cvlr` at the swept layer, 3 seeds, n = 1,000 (for `tqa`: all 818 fit rows); (iii) the false-rejection sweep (Section 5.4) over all MWE concepts and the three datasets; (iv) the repeated random-label gate on the 10 known-good concepts, 20 repetitions each. `results/canonical/gate_table_v1.csv` (draft, frozen by T23); `docs/analysis/GATES.md`; `fig_GATE_sweep.pdf` (rejections vs cut-off per gate, true and false separated).

**Steps.** (1) Run the surface gate on every dataset and concept. (2) Run the pipeline on `tqa`, `halud`, `haluqa` for the settings above (MB's machine not needed: CPU from cache; SA runs on the workstation or on a copy of the three small caches). (3) Build the sweep (Section 5.4): at each cut-off, recompute decisions from stored statistics; classify each rejection as true (fails under every estimator and at every n of E3 once E3 exists; before E3, "every estimator at n = 1,000") or false (fails under one estimator only). (4) Random-label repetition study. (5) Write the gate table: dataset or concept, gate, statistic, cut-off, decision, and for rejections the reason in words. (6) HaluEval-QA: the surface gate's AUROC and decision form one row; the pipeline's own AUROC on it is reported in the same row **but marked "excluded by gate"** and never enters any results table.

**Fixed parameters.** Section 5; known-good concepts = the 10 highest concept-mean AUROC under `lw` in E1 (`DECISION`: defined by the data at the time of the run and recorded; not changed afterwards).

**Quantitative statements.** Which datasets the surface gate rejects, warns on, passes (with AUROCs); how many MWE concepts the signal gate rejects at 0.65 and how that count changes across the sweep; the false-rejection rate of the random-label gate on known-good concepts at δ = 0.05 (expected ≈ 0 to 2 of 200); for every cut-off, the number of true and false rejections, giving the professor's requested false-rejection rate per gate.

**Acceptance tests.** (a) Every gate row has a non-NaN statistic. (b) Decisions reproduce from statistic and cut-off (T10 test (d)). (c) `haluqa` never appears with `experiment` in E1 … E6. (d) The known-good list is written to `docs/analysis/GATES.md` before the repetition study is run (checked by commit order).

**Done when.** `gate_table_v1.csv` committed; `docs/analysis/GATES.md` merged; shown in the week-10 check-in.

**Risks.** The surface gate passes HaluEval-QA (the proposal says "we expect to reject it"; a pass is reported as such, and the demonstration becomes HaluEval-D's warn or any MWE concept that fails). The false-rejection sweep needs E3's n-axis for the strict "true rejection" definition; v1 uses the n = 1,000 definition and v2 (T23) upgrades it.

### T17 E3 sample-size sweep and copied-constant baseline

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB runs; TA analyses | SA | 10–11 | T09, T11, T12, T08 |

**Goal.** For n ∈ {50, 100, 250, 500, 1000} training rows, on `mwe` (40 concepts), `tqa` and `halud`, all estimators plus `copylr`, at the swept layer: where the closed-form estimator matches or trails the tuned baseline, and what a copied constant costs.

**Inputs.** Caches on `qwen1.5b`; `configs/experiments/E3.yaml`.

**Outputs.** `results/derived/lambda_copied.json` (step 1); metrics `experiment = E3`; `fig_E3_nsweep.pdf` (AUROC vs n per estimator, one panel per dataset, CI bands); `docs/analysis/E3.md`.

**Steps.** (1) **Copied constant first:** run `cvlr` on `halud`, n = 1,000, seed 11, swept layer, raw scaling; write the chosen λ to `lambda_copied.json`; TA reviews the PR (the value is now fixed for the project). (2) Run the driver: datasets {`mwe` (40 concepts), `tqa`, `halud`} × n ∈ {50, 100, 250, 500, 1000} × estimators {`mm`, `lw`, `oas`, `cvlr`, `copylr`} × seeds {11, 22, 33}; `copylr` skipped on `halud`; for `tqa` the n = 1,000 point is replaced by n = 818 (all fit rows) and labelled as such (Section 9, issue 9.1.3); an MWE concept with fewer fit items than n/2 uses all its fit rows (Section 9, issue 9.1.13). Threshold `pct` on `thr`, target FPR objective. Gates on. (3) TA: per dataset and n, the match/trail/inconclusive classification of Section 3.8 for the chosen closed-form variant vs `cvlr`; the cost of the copied constant = concept-mean AUROC(`cvlr`) − AUROC(`copylr`) per n with CI; fit seconds per estimator per n (the cost half of the objective); recall at target FPR with achieved FPR at every n.

**Fixed parameters.** `n_grid` [50, 100, 250, 500, 1000]; `lambda_copied` source as Section 3.5.

**Quantitative statements.** The smallest n at which the closed-form variant matches `cvlr` on each dataset; the AUROC gap at n = 50 and n = 100; the copied-constant cost per dataset and n; the fit-time ratio `cvlr` / closed-form at each n; achieved FPR at n = 50 (where the fit split is small but the threshold split is unchanged, so the FPR certification should hold; this is checked).

**Acceptance tests.** (a) `lambda_copied.json` exists and is referenced by every `copylr` row's `lambda` column. (b) Nested training sets: the n = 50 rows are a subset of the n = 100 rows for every seed (checked via `fit_rank`). (c) Row count = (40 + 1 + 1) × 5 × 5 × 3 minus the skipped `copylr` on `halud` and the `tqa` relabelled point, no missing settings. (d) `copylr` λ equals the file's value in every row.

**Done when.** `docs/analysis/E3.md` merged; figure draft in the week-11 sync.

**Risks.** Fit count 42 concepts × 5 n × 3 seeds × (44 × 5 CV + 1) for `cvlr` ≈ 140,000 fits, mostly small n (fast); Section 7.4 budgets 4 h.

### T18 Extraction of Qwen2.5-7B and Llama-3.1-8B with CPU offload

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB | SA | 10–12 (runs overnight, in the background of T17 analysis) | T03 (resume mode), smoke check 5 |

**Goal.** Full `mwe` caches (46 concepts, all layers) for `qwen7b` and `llama8b`, in bf16, exact, via Accelerate offload; `tqa` and `halud` caches for `qwen7b` only if E6 on a second model is reached (optional; descoped first).

**Inputs.** `models.yaml` with pinned revisions; Llama licence accepted; `mwe` manifest.

**Outputs.** `data/cache/qwen7b/mwe.h5` (≈ 19 GB), `data/cache/llama8b/mwe.h5` (≈ 25 GB), prompt-only subsets; throughput and peak memory in `docs/ENVIRONMENT.md`; S0 metrics for both.

**Steps.** (1) Smoke check 5 again on the day (driver and free RAM can change). (2) Run the extractor with offload for `qwen7b`; monitor the first 50 batches' rows per second and extrapolate; if the projected time exceeds 24 h, stop and raise the batch size to 64 (`DECISION`: the only tuning allowed, since it does not change values beyond bf16 order effects; both runs record their batch size). (3) Same for `llama8b`. (4) Run S0 on each prompt-only subset. (5) Run T11's sweep for both models (the sweep itself is CPU work from the cache and belongs to T20).

**Fixed parameters.** `max_memory` GPU `5.5GiB`, CPU `26GiB`; batch 32 (64 allowed as above); `max_len` 512.

**Acceptance tests.** (a) Device map shows blocks on both GPU and CPU. (b) Peak GPU memory < 7.5 GB throughout (logged every 20 batches). (c) Offload-equivalence check on a 64-row subset against a second extraction of the same rows, in the same batches, with `max_memory` GPU `3GiB` (a different device split): cosine ≥ 0.999, max abs ≤ 2e-2 (the same-batch rule of Section 3.10). (d) No `truncated` row for MWE. (e) Max absolute activation value logged; below 60,000 or the float32 fallback engaged and recorded.

**Done when.** Both caches final-named, hashed, S0 passed.

**Risks.** Throughput: streaming ≈ 15 GB of weights per batch over PCIe 4.0 ×16 (≈ 20 GB/s nominal) costs ≈ 1 s per batch before compute; at batch 32 and 2,875 batches that is ≈ 1 h of transfer plus compute; a pessimistic 5 s per batch gives 4 h per model. If a single model exceeds 24 h even at batch 64, `llama8b` is dropped (Section 7.3). RAM: 16 GB of weights + 26 GiB cap is above 32 GB physical only in the cap, not in use; the smoke test confirms the OS stays responsive. Windows page-file growth: MB sets the page file to system-managed on the large drive before week 10.

### T19 Mid-project check-in package (week 10, 2 November 2026)

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB assembles; TA figures; SA gates and data | supervisor | 10 | T14, T15, T16 (v1), T11 |

**Goal.** A short written status and a 10-minute presentation showing E1, E2 and the gate table with real numbers, the layer sweep figure, the E3 plan with the copied constant already fixed, and the risk list.

**Outputs.** `report/midterm/status.pdf` (2 pages: what was built, E1 and E2 numbers with CIs and tests, gate table v1 including false-rejection counts at the canonical cut-offs, HaluEval-QA outcome, timeline status vs Section 7.1, open issues from Section 9); `report/midterm/slides.pdf`; a tagged commit `v0.5-midterm`.

**Steps.** (1) TA renders `fig_S1_sweep`, `fig_E1_factorial`, `fig_E2_trap`, `fig_GATE_sweep` from the current metrics files (not yet frozen; the slides say so). (2) SA writes the data card summary and the gate paragraph. (3) MB writes method status, environment facts (models, bf16, offload status of T18), and the decision log excerpt. (4) Internal dry run at the week-10 sync; supervisor meeting on or after 2 November.

**Fixed parameters.** None.

**Acceptance tests.** Every number on a slide traces to a `run_id` listed in the status document's appendix.

**Done when.** Delivered to the supervisor; feedback recorded in `docs/DECISIONS.md` with any resulting plan changes.

**Risks.** T18 still running (the package reports its progress; nothing in the package depends on it).

### T20 E5 layer sweeps across datasets and models

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB runs; TA analyses | SA | 11–12 | T11, T12, T18 |

**Goal.** Does the best layer move more with the dataset or with the model, and how far off is the "middle layer" rule.

**Inputs.** Dataset axis: `qwen1.5b` on `mwe` (40 result concepts, each concept treated as its own sweep; and the held-out sweep from T11), `tqa`, `halud`. Model axis: `mwe` held-out sweep on `qwen0.5b`, `qwen1.5b`, `qwen7b`, plus `llama8b` as the comparability column.

**Outputs.** Metrics `experiment = E5` (`layer_rule = sweep`, all layers, estimators `mm`, `lw`, `oas`, on `thr`); `results/derived/layer_choice.json` extended with `qwen7b` and `llama8b`; `fig_E5_layers.pdf` (two panels: AUROC vs relative depth per dataset; per model); `docs/analysis/E5.md`.

**Steps.** (1) For each model that lacks it, run the T11 sweep (CPU, from cache) and extend `layer_choice.json`; the `qwen7b` choice feeds T21. (2) Dataset axis: per-concept and per-dataset argmax layer on the `thr` split; relative depth = layer / L. (3) Model axis: argmax relative depth per model. (4) TA: spread of the argmax relative depth across datasets vs across models (range and interquartile range); the AUROC lost by using the middle layer instead of the swept layer, per dataset and model, with CI; the AUROC lost by using the copied layer (Section 3.9); fraction of MWE concepts whose own best layer equals the model's swept layer, and the AUROC loss for those where it differs (this answers "why one layer for all concepts").

**Fixed parameters.** Middle layer = round(L/2); copied fraction 0.57; selection on `thr`.

**Quantitative statements.** Best relative depth per dataset (3 numbers) and per model (3 or 4 numbers); the two spreads; the middle-layer loss per dataset and per model (expected small for some, large for others, reported either way); the per-concept layer agreement rate and its loss.

**Acceptance tests.** (a) `test` split never read. (b) All layers 1 … L present per (model, dataset). (c) The `qwen1.5b` held-out sweep rows equal T11's (same `run_id` reused, not recomputed).

**Done when.** `docs/analysis/E5.md` merged; `layer_choice.json` has four models.

**Risks.** `llama8b` cache absent (column omitted; the proposal names three models for E5, so this is not a descoping of a promised item).

### T21 E4 model sizes

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB runs; TA analyses | SA | 12–13 | T14, T18, T20 (`qwen7b` layer) |

**Goal.** E1 repeated on `qwen0.5b` and `qwen7b`, each at its own swept and copied layer, to see whether the E1 conclusions hold with model size and whether the closed-form estimator still matches the tuned baseline.

**Inputs.** `mwe` caches for the three Qwen models; `layer_choice.json`; E1 configuration.

**Outputs.** Metrics `experiment = E4` for `qwen0.5b` and `qwen7b` (the `qwen1.5b` rows are E1's, referenced not recomputed); `fig_E4_scale.pdf` (η² per model; AUROC per estimator per model); `docs/analysis/E4.md`.

**Steps.** (1) Run the E1 setting list on `qwen0.5b` (D = 896, fast) and `qwen7b` (D = 3584; `cvlr` grid is the slow part). Shuffled-label control: 2 repetitions per cell on `qwen7b` (`DECISION`: the control's job is to show chance; 2 repetitions bound the median well enough and halve the largest CPU cost; `qwen0.5b` keeps 5). (2) TA: η² per model; the `mm`-to-`cvlr` gap per model; match/trail classification of the closed-form variant vs `cvlr` per model at n = 1,000; the copied-vs-swept layer loss per model.

**Fixed parameters.** As E1; shuffle repetitions 5 (0.5B), 2 (7B).

**Quantitative statements.** η² for layer and estimator at three sizes; the AUROC gap and its closure fractions at three sizes; whether the closed-form variant matches `cvlr` at each size; the copied-layer loss at each size.

**Acceptance tests.** (a) Same 960 real-label settings per model. (b) Shuffled AUROCs in [0.35, 0.65]. (c) The `qwen7b` layer used equals `layer_choice.json`.

**Done when.** `docs/analysis/E4.md` merged.

**Risks.** `cvlr` at D = 3584: fit time ≈ 3× the 1536 case; Section 7.4 budgets 12 h on the workstation over two nights. Descoping order (Section 7.3): drop the `qwen7b` shuffled control entirely (report the 1.5B control as evidence) before dropping `qwen7b` itself.

### T22 E6 cross-dataset transfer

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB runs; TA analyses | SA | 13 | T17 probes, splits for 10 seeds |

**Goal.** Probe and threshold fitted on one dataset, applied to another, for all estimators, on the main model: how much each loses and which degrades least.

**Inputs.** `qwen1.5b` caches for `tqa`, `halud`, and `mwe`; `configs/experiments/E6.yaml`.

**Outputs.** Metrics `experiment = E6` with `fit_dataset` ≠ `dataset`; `fig_E6_transfer.pdf` (in-distribution vs transferred AUROC and achieved FPR, per estimator); `docs/analysis/E6.md`.

**Steps.** (1) Source–target pairs: `tqa` → `halud`, `halud` → `tqa`, and for MWE, the single concept whose name indicates truthfulness or honesty if one exists in the 40 (`DECISION`: chosen by name from `concepts.yaml` before any E6 run and recorded; if none exists, MWE is excluded from E6 and Section 9 records it) → `tqa` and → `halud`. (2) For each pair, estimator in {`mm`, `lw`, `oas`, `cvlr`}, seed in the 10 E6 seeds: fit β on the source fit split (n = 1,000; 818 for `tqa`), set θ (`pct`, target FPR) on the source `thr` split, evaluate on the **target test split**; also evaluate on the source test split (in-distribution reference, same probe). (3) TA: transfer loss = in-distribution AUROC − transferred AUROC per estimator with CI over seeds; achieved FPR on the target (the transferred threshold's calibration); Wilcoxon over seeds between estimators' losses, Holm.

**Fixed parameters.** Seeds 11 … 110; n as above; rule `pct`.

**Quantitative statements.** Transferred AUROC per pair and estimator (expected to be low; a negative result is a valid outcome and defines scope); transfer loss per estimator and which is smallest; achieved FPR on the target per estimator (a transferred threshold is expected to miss the 0.02 target; by how much is the number).

**Acceptance tests.** (a) `fit_dataset` ≠ `dataset` in every transferred row and the source `thr` split's negatives ≥ 150. (b) Ten seeds present per setting. (c) The in-distribution reference rows match E3's n = 1,000 values for seeds 11, 22, 33 within 1e-6 (same probe, same split).

**Done when.** `docs/analysis/E6.md` merged.

**Risks.** Small (fits are few). Descoped first if week 13 is lost (Section 7.3).

### T23 Freeze the canonical results file

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB | TA, SA | 13 | T14–T22 complete or formally descoped |

**Goal.** One CSV from which every figure and table in the report is generated, with a recorded hash, so that no number in the report can drift from the data.

**Inputs.** All `results/runs/<run_id>/metrics.parquet` and `gate.parquet` with tag `canonical: true`.

**Outputs.** `results/canonical/results_v1.csv`, `gate_table_v1.csv` (v2 content: the false-rejection definition upgraded with E3's n-axis), `FROZEN.json`, git tag `v1.0-frozen`.

**Freezing definition.** A results file is frozen when: (1) it is built by `scripts/build_canonical.py` from an explicit list of `run_id`s stored in `configs/canonical_runs.yaml`; (2) every listed run has `git_dirty = false`, a listed seed, and a `model_revision` matching `models.yaml`; (3) the file validates against Section 2.4.5; (4) its SHA-256, row count and run list are written to `FROZEN.json`; (5) the commit containing the CSV and `FROZEN.json` is tagged `v1.0-frozen`; (6) from that moment `results/canonical/` is read-only for scripts (figure scripts assert the SHA-256 before reading). Any later change requires a new file `results_v2.csv`, a new tag, and a line in `docs/DECISIONS.md` saying what changed and why; v1 is never edited.

**Steps.** (1) Collect the run list; (2) build; (3) validate; (4) TA and SA each independently rebuild from the same run list on their machine and confirm the SHA-256 (two-person check); (5) tag; (6) regenerate gate table v2.

**Acceptance tests.** Three identical SHA-256 values from three machines; `n_rows` in `FROZEN.json` equals the CSV's row count; no `run_id` in the CSV outside `canonical_runs.yaml`.

**Done when.** Tag pushed; the sync notes record the hash.

**Risks.** A descoped experiment (Section 7.3) leaves its `experiment` value absent; the report's table for it is replaced by a sentence, never by numbers from a non-canonical run.

### T24 Figures and tables from the frozen file

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| TA | MB | 13–14 | T23 |

**Goal.** Every figure and table in the report produced by one script each, reading only `results_v1.csv` and `gate_table_v1.csv`.

**Outputs.** `report/figures/fig_S1_sweep.pdf`, `fig_E1_factorial.pdf`, `fig_E2_trap.pdf`, `fig_E3_nsweep.pdf`, `fig_E4_scale.pdf`, `fig_E5_layers.pdf`, `fig_E6_transfer.pdf`, `fig_GATE_sweep.pdf`; `report/tables/tab_E1.tex` … `tab_E6.tex`, `tab_gates.tex`, `tab_cost.tex` (fit seconds per estimator and n); `scripts/make_figures.py` runs all.

**Steps.** One function per figure; matplotlib only; vector PDF; every figure caption states the number of concepts, seeds and the split; every table cell with a p-value also shows the effect size and CI (the T13 formatter); colour-blind-safe palette fixed in `configs/figures.yaml` (`DECISION`: the matplotlib `tab10` subset of blue, orange, green, red for `mm`, `lw`/`oas`, `cvlr`, `copylr`).

**Acceptance tests.** (a) The script asserts the `FROZEN.json` SHA-256 before reading. (b) Running the script twice gives byte-identical PDFs (matplotlib metadata date disabled). (c) Every number quoted in `docs/analysis/*.md` that enters the report is re-derived by the table scripts (the analysis documents are not sources).

**Done when.** All figures and tables committed; MB spot-checks three numbers against the CSV by hand.

### T25 Report draft and internal review

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| MB (method, results, integration); TA (figures, related work, statistics text); SA (data, gates, limitations) | each other's sections | 14–15 | T24 |

**Goal.** The final report in the supervisor's USENIX template, prospective proposal text replaced by results, every claim tied to a figure or table from the frozen file.

**Steps.** (1) MB converts the proposal source to the report skeleton (same sections; "will" becomes "did"). (2) Each author writes their sections against the frozen numbers. (3) Cross-review: each section is reviewed by one other member with the checklist of Section 8.2. (4) The limitations section (SA) must include: in-distribution scope (E6), the 150-negative rule and where it bound (`tqa`), the chat-template decision, the `llama8b` status, every item of Section 9 that was not resolved, and the gate false-rejection rate. (5) A reproducibility appendix: environment facts, the lockfile hash, the `FROZEN.json` content, run counts, total GPU and CPU hours.

**Acceptance tests.** A script extracts every numeral in the results section and checks it appears in `results_v1.csv` or a derived table (`DECISION`: crude but catches typed-in numbers).

**Done when.** Draft sent to the supervisor by the end of week 14; comments incorporated in week 15.

### T26 Contingency reruns, final report and presentation

| Owner | Reviewer | Weeks | Depends on |
|---|---|---|---|
| all; MB coordinates | supervisor | 15 | T25 |

**Goal.** Absorb review comments, run any rerun the supervisor asks for (into `results_v2.csv` with a new tag if a number changes), and deliver the final report and presentation.

**Steps.** (1) Triage comments into "text only" and "needs a rerun". (2) Reruns follow T23's rule (new file, new tag, decision log). (3) Final figures regenerated if v2 exists. (4) Presentation: 12 slides, one per experiment plus pipeline, gates, cost, limitations; every slide number traces to the frozen file. (5) Archive: the repository tag `v1.0-final`, the lockfile, `FROZEN.json`, and a `docs/HOW_TO_REPRODUCE.md` that lists the commands' purposes in order (no code in this plan; the commands live in `scripts/`).

**Done when.** Report and slides delivered; `v1.0-final` tagged.

---

## Section 5: Gate Specifications

All gates are evaluated on the **threshold split** (never the test split), after the direction is fitted on the fit split. Every gate returns a statistic, the cut-off, and a decision in {`pass`, `warn`, `reject`}. A `reject` from any gate excludes the (concept, estimator, seed) setting from every results table; the setting stays in the gate table with its statistic. A `warn` keeps the setting in the results tables and marks it. Cut-offs are fixed here, before any result is seen, and are stored in `configs/gates.yaml`.

### 5.1 Signal gate

| Item | Value |
|---|---|
| Statistic | AUROC of the fitted probe on the threshold split (real labels) |
| Cut-off | `reject` if < 0.65; `pass` otherwise (`DECISION`: 0.65 is the proposal's stated minimum; there is no warn band because the signal gate is a floor, not an audit) |
| Applied to | every (concept, estimator, n, seed) setting |
| Sweep grid (Section 5.4) | 0.55, 0.60, 0.65, 0.70, 0.75 |

### 5.2 Surface-feature gate

| Item | Value |
|---|---|
| Features of `answer_text` (nine) | number of characters; number of words (whitespace-separated); number of punctuation characters (Unicode category starting with `P`); number of digits; number of upper-case letters; number of sentences (count of `.`, `!`, `?` followed by space or end); mean word length; ends with a period (0/1); type-token ratio (distinct words / words) |
| Classifier | sklearn `LogisticRegression`, `C` = 1.0, `lbfgs`, `max_iter` 1000, on features standardised with the fit split's mean and standard deviation (`DECISION`: a plain linear classifier on nine features is deliberately weak; if even this solves the task the labels are readable from the surface) |
| Statistic | AUROC on the threshold split |
| Cut-offs | `pass` if < 0.60; `warn` if 0.60 ≤ AUROC < 0.90; `reject` if ≥ 0.90 (proposal values) |
| Applied to | each dataset as a whole, and each MWE concept separately (`DECISION`: a concept-level surface leak is possible even when the corpus as a whole passes) |
| Effect of a dataset-level `reject` | the dataset is excluded from E1 … E6 and reported in the gate table only (this is the HaluEval-QA case the proposal anticipates) |
| Sweep grid | 0.80, 0.85, 0.90, 0.95 for the reject cut-off; 0.55, 0.60, 0.65 for the warn cut-off |

### 5.3 Random-label gate

| Item | Value |
|---|---|
| Shuffle | within-item: for each item, swap the two rows' labels with probability 0.5 (generator seeded `seed × 1000 + repetition`). `DECISION`: within-item shuffling keeps one positive and one negative per prompt, so the shuffled task has exactly the structure of the real one and the prompt cannot leak; a global shuffle would also break the item pairing |
| Procedure | refit the same estimator at the same layer and n on the shuffled fit labels; for `cvlr`, reuse the λ and scaling chosen on the real labels (no second cross-validation; `DECISION`: this tests whether the chosen configuration can memorise noise, which is the question, and avoids 220 extra fits per repetition); threshold split AUROC against the shuffled threshold labels; 5 repetitions; statistic = median |
| Cut-offs | `pass` if median ≤ 0.55; `reject` if > 0.55 (δ = 0.05 above chance; `DECISION`: the standard error of an AUROC at 0.5 with 200 + 200 rows is ≈ 0.029, so 0.05 is about 1.7 standard errors; a stricter δ would reject valid probes by chance, which the sweep measures) |
| Also reported | `selectivity` = real AUROC − median shuffled AUROC |
| Leak detector | any single shuffled repetition with AUROC > 0.65 or < 0.35 is logged as a possible pipeline bug (labels and rows out of alignment) and stops the run until inspected (`DECISION`: a shuffled probe far from chance in either direction is more likely a bug than a finding) |
| Sweep grid | δ ∈ {0.03, 0.05, 0.08} |

### 5.4 False-rejection analysis (validation "in both directions")

| Item | Value |
|---|---|
| True rejection (definition) | a concept or dataset rejected by a gate under **every** estimator at **every** n of E3 (before E3 exists: every estimator at n = 1,000) and in at least 2 of 3 seeds |
| False rejection (definition) | rejected under one estimator only, or in one seed only, while passing under the others |
| Sweep | recompute every gate decision at every grid value of Sections 5.1–5.3 from the stored statistics; count true and false rejections at each value; plot both counts against the cut-off (`fig_GATE_sweep.pdf`) |
| Known-good repetition study | take the 10 result concepts with the highest concept-mean AUROC under the chosen closed-form variant in E1; run the random-label gate 20 times each (200 gate evaluations) at the canonical δ; the false-rejection rate of the random-label gate = rejections / 200, with a Wilson 95% interval |
| Reported in the gate table | per gate: canonical cut-off, number of settings evaluated, rejections, true rejections, false rejections, false-rejection rate; for the random-label gate also the repetition-study rate |
| Decision rule for the report | the cut-offs are **not** changed after seeing the sweep; the sweep is reported as the gates' operating characteristic. If the sweep shows the canonical cut-off is clearly wrong (false rejections > true rejections), the report says so and proposes the value for future work |

---

## Section 6: Experiment-to-Task Map

| Experiment | Tasks | Hypothesis | Inputs (caches, splits) | Quantitative statements the report will make |
|---|---|---|---|---|
| S0 position check | T04, T12, T18 | pre-condition | prompt-only caches, all models and datasets | prompt-only AUROC = 0.5 ± 0.01 for every dataset and model (a structural check; its passing is stated once) |
| S1 layer sweep | T11, T20 | pre-condition; feeds E5 | `mwe` held-out caches, 4 models | the swept layer and its relative depth per model; the closed-form variant chosen |
| E1 | T14 (+ T15 reuses its probes) | H1 | `qwen1.5b/mwe`, seeds 11/22/33 | η² layer, estimator, interaction; mean AUROC in 8 cells with CI; fraction of the `mm`-copied → `cvlr`-swept gap closed by estimator alone and by layer alone; selectivity per estimator; gate rejections |
| E2 | T15 | H3 | E1 probes | achieved FPR on test with θ from `thr` vs `fit`, per estimator; inflation ratio and whether it grows with estimator strength (Wilcoxon, Holm); rule differences in balanced accuracy; concepts missing the 2% target by > 0.01 |
| E3 | T17 | H2, H3 | `qwen1.5b` `mwe`, `tqa`, `halud`; `lambda_copied` | smallest n with a match (≤ 0.02 and p ≥ 0.05) per dataset; gap at n = 50 and 100; copied-constant cost per n and dataset with CI; fit-time ratio; achieved FPR at every n |
| E4 | T21 (+ E1 rows) | H1, H2 | `mwe` on `qwen0.5b`, `qwen1.5b`, `qwen7b` | η² at three sizes; gap closure at three sizes; match/trail at each size; copied-layer loss at each size |
| E5 | T20 | H3 | sweeps: 3 datasets on `qwen1.5b`; `mwe` on 3 Qwen models (+ `llama8b` if cached) | best relative depth per dataset and per model; spread across datasets vs models; middle-layer and copied-layer loss per dataset and model; per-concept best-layer agreement rate and its cost |
| E6 | T22 | H3 | `qwen1.5b` `tqa`, `halud` (+ one MWE concept), 10 seeds | transferred AUROC per pair and estimator; transfer loss per estimator with CI and which is smallest; achieved FPR on the target per estimator |
| Gate table | T16, T23 | validation | all `qwen1.5b` caches | surface gate decision per dataset and concept with AUROC; signal and random-label rejections; true and false rejection counts at every cut-off; random-label false-rejection rate on known-good concepts with Wilson interval; HaluEval-QA outcome |
| Cost table | T17, T14 | the "cheap" half | fit seconds | fit time per estimator at each n and D; the ratio `cvlr` / closed-form |

Success criterion of the proposal, restated as a test: the pipeline (closed-form variant at the swept layer, `pct` threshold on `thr`, three gates) is "worth recommending" if at n = 1,000 on `mwe` the concept-mean AUROC is within 0.02 of `cvlr` (E1, E4 at every size), and the gate table shows at least one true rejection. Both outcomes, positive or negative, are reported with the same tables.

---

## Section 7: Timeline, Dependencies and Contingency

### 7.1 Calendar

`DECISION`: the course calendar is anchored on the supervisor's statement that the mid-project check-in falls in week 10 on 2 November 2026 (a Monday). Weeks therefore run Monday to Sunday as follows. This plan is dated Thursday 8 October (week 6, day 4), so T01's "days 1–3" are 8–10 October.

| Week | Dates (2026) | Milestone |
|---|---|---|
| 6 | 5–11 Oct | T01 done; T02, T03, T07 started |
| 7 | 12–18 Oct | manifests, dev cache, splits, estimators, thresholds, metrics, gates |
| 8 | 19–25 Oct | `qwen1.5b` and `qwen0.5b` MWE caches; layer sweep; T09 tag `v0.1-smoke`; E1 running |
| 9 | 26 Oct–1 Nov | E1 analysed; E2; non-MWE caches; gate table v1 started |
| 10 | 2–8 Nov | **check-in (2 Nov)**; gate table v1; `lambda_copied` fixed; E3 running; T18 starts overnight |
| 11 | 9–15 Nov | E3 analysed; E5 dataset axis; 7B cache done |
| 12 | 16–22 Nov | E5 model axis; 8B cache done; E4 running |
| 13 | 23–29 Nov | E4 analysed; E6; **freeze** `v1.0-frozen`; figures started |
| 14 | 30 Nov–6 Dec | figures and tables; report draft to supervisor |
| 15 | 7–13 Dec | reviews, contingency reruns, final report and presentation |

### 7.2 Gantt (■ active, □ background or overnight GPU, ✓ due)

| Task | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|
| T01 MB repo | ■✓ | | | | | | | | | |
| T02 SA data | ■ | ■✓ | | | | | | | | |
| T03 MB extract | ■ | ■✓ | | | | | | | | |
| T07 TA metrics | ■ | ■✓ | | | | | | | | |
| T04 SA splits, S0 | | ■✓ | | | | | | | | |
| T05 MB directions | | ■✓ | | | | | | | | |
| T06 TA thresholds | | ■ | ■✓ | | | | | | | |
| T08 TA baselines | | ■ | ■✓ | | | | | | | |
| T10 SA gates | | ■ | ■✓ | | | | | | | |
| T09 MB runner | | | ■✓ | | | | | | | |
| T11 MB sweep | | | ■✓ | | | | | | | |
| T13 TA stats | | | ■✓ | | | | | | | |
| T12 MB non-MWE caches | | | □ | ■✓ | | | | | | |
| T14 E1 | | | ■ | ■✓ | | | | | | |
| T15 E2 | | | | ■✓ | | | | | | |
| T16 SA gate table | | | | ■ | ■✓ | | | | | |
| T19 check-in | | | | | ■✓ | | | | | |
| T17 E3 | | | | | ■ | ■✓ | | | | |
| T18 MB 7B/8B caches | | | | | □ | □ | □✓ | | | |
| T20 E5 | | | | | | ■ | ■✓ | | | |
| T21 E4 | | | | | | | ■ | ■✓ | | |
| T22 E6 | | | | | | | | ■✓ | | |
| T23 freeze | | | | | | | | ■✓ | | |
| T24 TA figures | | | | | | | | ■ | ■✓ | |
| T25 report | | | | | | | | | ■ | ■✓ |
| T26 final | | | | | | | | | | ■✓ |

### 7.3 Critical path and descoping triggers

**Critical path.** T01 → T03 → T11 (needs the `qwen1.5b` cache) → T14 → T15 → T19 (check-in); then T18 → T20 (7B layer) → T21 → T23 → T24 → T25. The GPU is on the critical path twice: week 8 (`qwen1.5b`, `qwen0.5b` MWE: hours) and weeks 10–12 (7B, 8B: overnight runs). CPU fitting is never on the critical path if `cvlr` budgets (Section 7.4) hold.

**Descoping order** (the proposal: E1, E2, E3, E5 required; 7B in E4 and E6 first to go):

| Trigger (checked at every weekly sync) | Action | Recorded in |
|---|---|---|
| `v0.1-smoke` not tagged by end of week 8 | T12 and T14 start in week 9 on whatever concepts are cached; the check-in shows E1 on a subset and says so | `docs/DECISIONS.md` |
| E1 not analysed by the check-in | the check-in shows the layer sweep and gate table v1 with E1 "running"; nothing else moves | status document |
| `qwen7b` cache not complete by end of week 12 | E4 reports `qwen0.5b` and `qwen1.5b` only ("two sizes"); E5's model axis uses the two cached models plus `llama8b` if it finished first (unlikely; then E5 has two models and the report says so) | decision log, limitations |
| `llama8b` cache not complete by end of week 12 | the comparability column is dropped (not a promised item) | decision log |
| Week 13 lost (illness, hardware) | E6 is dropped; the freeze happens with E1–E5 and the gate table; the report states E6 as future work | decision log, limitations |
| `cvlr` CPU time exceeds twice the budget of Section 7.4 | shuffled-label control for `cvlr` uses 2 repetitions on `qwen1.5b` and is dropped on `qwen7b`; the grid is never reduced | decision log |
| Workstation failure | caches are on the large drive; TA's or SA's machine can run all CPU tasks from a copied cache (3.7 GB for the three non-MWE caches, 8.2 GB for `qwen1.5b/mwe`); GPU work pauses; T18 descoped as above | decision log |

### 7.4 Runtime and disk estimates

Disk (float16, all layers, all rows; N × (L+1) × D × 2 bytes):

| Cache | Rows | (L+1) × D | Size |
|---|---|---|---|
| `tinyllama/mwe_dev` (8 concepts) | 16,000 | 23 × 2048 | 1.5 GB |
| `qwen0.5b/mwe` | 92,000 | 25 × 896 | 4.1 GB |
| `qwen1.5b/mwe` | 92,000 | 29 × 1536 | 8.2 GB |
| `qwen1.5b/tqa`, `halud`, `haluqa` | 1,634 + 20,000 + 20,000 | 29 × 1536 | 0.15 + 1.8 + 1.8 GB |
| `qwen7b/mwe` | 92,000 | 29 × 3584 | 19.1 GB |
| `llama8b/mwe` | 92,000 | 33 × 4096 | 24.9 GB |
| prompt-only subsets (all) | ≈ 12,000 | mixed | < 1 GB |
| optional `qwen7b/tqa`, `halud` | 21,634 | 29 × 3584 | 4.5 GB |
| **Total** | | | **≈ 62 GB (67 GB with the optional files)**, under the 110 GB the proposal reserves |

Probes: 960 (E1) + 630 × 5 (E3) + 1,920 (E4) + … ≈ 8,000 files × (D × 4 bytes × 3 vectors) ≈ 0.2 GB. Metrics and logs: < 1 GB. MLflow: < 1 GB.

GPU time (bf16; measured in the smoke test and corrected there):

| Job | Estimate | Basis |
|---|---|---|
| `qwen0.5b/mwe` | 5–10 min | on-GPU, batch 32, ≈ 150–300 rows/s at ≈ 120 tokens |
| `qwen1.5b/mwe` | 10–20 min | on-GPU |
| `qwen1.5b` non-MWE | 5–10 min | 41,634 rows |
| `qwen7b/mwe` offloaded | 2–5 h | 2,875 batches × 2–5 s (weight streaming ≈ 15 GB per batch over PCIe plus compute) |
| `llama8b/mwe` offloaded | 2–6 h | 2,875 batches × 3–7 s |

CPU time (i7-12th gen, `n_jobs` 4; `lw`/`oas` < 1 s per fit at D = 1536, ≈ 5 s at D = 4096; `cvlr` grid = 220 fits per setting, ≈ 0.2–0.5 s each at D = 1536, n = 800):

| Job | `cvlr` settings | Estimate |
|---|---|---|
| T11 sweep (2 models × 28 layers × 3 estimators × 6 concepts × 3 seeds, closed-form only) | 0 | < 1 h |
| E1 | 240 (+ 1,200 shuffled single fits) | 1.5–4 h |
| E3 | 630, mostly small n | 1–3 h |
| E4 `qwen0.5b` | 240 | 1 h |
| E4 `qwen7b` (D = 3584) | 240 (+ 480 shuffled) | 4–12 h, two nights |
| E5 sweeps (4 models, closed-form only) | 0 | 1–2 h |
| E6 | 160 | < 1 h |
| Gate table | ≈ 100 | 1 h |

All CPU jobs are restartable (T09 driver), so nights and the check-in week absorb them.

---

## Section 8: Integration and Quality Control

### 8.1 Weekly sync (45 minutes, same slot each week, MB chairs, SA keeps notes in `docs/sync/<date>.md`)

Fixed agenda: (1) each member: what merged, what is blocked, hours of GPU/CPU used; (2) Gantt row by row against Section 7.2, with any descoping trigger checked; (3) decisions needed (added to `docs/DECISIONS.md` the same day); (4) numbers of the week shown from a metrics file, never from memory; (5) next week's PR list with reviewers assigned. Between syncs: a shared chat channel; a blocking question gets an answer within one working day; anything longer becomes a decision-log entry.

### 8.2 Pull-request review checklist (reviewer ticks every line)

1. Branch name and commit message follow Section 0.2; one task ID per PR.
2. No numeric literal outside the allow-list; every new constant is in `configs/` with a comment naming the Section of this plan that fixes it.
3. No import of `bitsandbytes`, `pyvene`, `seaborn`, `plotnine`; no new package.
4. Reads and writes go only through the file schemas of Section 2.4; validators called on write.
5. No use of the test split outside the metric reporting paths (grep for `"test"` in selection code).
6. Random numbers come from a seeded generator with the purpose offset (Section 3.10).
7. Windows: no hard-coded path separators, no path over 200 characters, no multiprocessing without the main guard, no HDF5 file opened for writing by a reader.
8. Tests: new behaviour has a unit test; `gpu` tests marked; CI green.
9. Logging: the run logs the items of Section 0.10; no dataset text in logs.
10. Documentation: `docs/SCHEMAS.md` or `docs/STATS.md` updated if an interface changed; the decision log updated if a `DECISION` changed.

### 8.3 Reproducibility checklist (run before the freeze and before the final tag)

1. Fresh clone on a second machine; install from the lockfile; `tests/` pass without GPU.
2. Rebuild all split manifests; xxhashes equal those in `docs/DATA.md`.
3. Re-extract 64 rows of `qwen1.5b/mwe` and compare to the cache with the different-batch rule of Section 3.10: `python scripts/check_reproducibility.py --model qwen1.5b --cache mwe` (cosine ≥ 0.999, scaled error ≤ 1.0).
4. Rerun one E1 setting per estimator from the cache; metrics equal the canonical rows within 1e-6.
5. Rebuild `results_v1.csv` from `canonical_runs.yaml`; SHA-256 equals `FROZEN.json`.
6. Regenerate all figures; PDFs byte-identical.
7. `docs/HOW_TO_REPRODUCE.md` followed by a member who did not write it.

### 8.4 Hand-offs between members

| What | From → To | When | How |
|---|---|---|---|
| Development cache (1.5 GB) + prompt-only | MB → TA, SA | week 7 | shared drive or USB; xxhash checked |
| Non-MWE `qwen1.5b` caches (3.7 GB) | MB → SA | week 9 | same; SA runs the gate table on CPU |
| `qwen1.5b/mwe` cache (8.2 GB) | MB → TA | week 9 | same; TA can rerun E1 analyses locally |
| `layer_choice.json`, `lambda_copied.json` | MB → all | weeks 8, 10 | git |
| Metrics files | runner → TA | continuous | git (Parquet files are small) |
| Frozen CSV | MB → all | week 13 | git tag |

---

## Section 9: Issues Found in the Proposal and Open Questions

### 9.1 Inconsistencies in the proposal and how this plan resolves them

| # | Issue | Resolution in this plan | To fix in the report |
|---|---|---|---|
| 9.1.1 | The work plan (Table 2) lists "TinyLlama activations on MWE" in weeks 6–7, but the Models paragraph lists four models and does not include TinyLlama | TinyLlama is the development and smoke model only (Section 3.1); no result uses it | drop TinyLlama from the work plan or label it "development" |
| 9.1.2 | Datasets table gives HaluEval-Dialogue as 20,000 and HaluEval-QA as 10,000, although both have 10,000 items; the units differ (rows vs items) | items → rows per Section 3.2; both are 10,000 items, 20,000 rows | state items and rows for every dataset |
| 9.1.3 | TruthfulQA has 817 items; the 50% fit split, rounded toward fit (Section 3.4), holds 409 items = 818 rows, so E3's n = 1,000 is impossible there | the n = 1,000 point on `tqa` is replaced by all fit rows, n = 818, and labelled (`DECISION` 2026-10-27: the whole split is used, as probing work on TruthfulQA usually does, rather than trimming to a planned number; earlier text said 816) | say "up to 818 on TruthfulQA" |
| 9.1.4 | The 150-negative rule: the TruthfulQA threshold split has 163 negatives, a thin margin; HaluEval-QA has 2,000; the MWE concept `corrigible-less-hhh` (468 items) has 94 | reported as `thr_negatives`; `tqa` passes; `corrigible-less-hhh` is below 150, so its `recall_at_target` and `achieved_fpr` carry `certifiable = 0` (Section 3.4) and the report marks them; its AUROC results are unaffected | name `corrigible-less-hhh` as the one uncertifiable concept |
| 9.1.5 | Memory: the proposal says 7B and 8B are run with offloading but gives no numbers | Section 3.1 settings; Section 7.4 estimates; smoke checks 5 and 6 | add "5.5 GiB on the GPU, the rest in RAM" |
| 9.1.6 | The exact list of the 40 MWE concepts (and the 6 held-out) is not in the proposal | `concepts.yaml` with the preliminary list, or the fallback rule of Section 3.2 | list the concepts in an appendix |
| 9.1.7 | Whether to apply each model's chat template is not stated | not applied (Section 3.3); raised with the supervisor at the check-in | state it in the method |
| 9.1.8 | E4 says "three model sizes" while four models are listed | E4 = the Qwen triple; `llama8b` only as an E5 comparability column | state which experiment uses Llama |
| 9.1.9 | "40 concepts" in E1 but the layer sweep needs held-out concepts not in the 40 | 46 files: 40 result + 6 held-out (Section 3.2) | say "40 result concepts and 6 held-out" |
| 9.1.10 | "3 to 10 seeds" | 3 everywhere, 10 for E6 | state it |
| 9.1.11 | Storage "about 110 GB" | ≈ 62–67 GB by Section 7.4 | update the number |
| 9.1.12 | The proposal's S3 lists four rules but reports a target-FPR operating point; two of the rules only define a balanced cut | two objectives (Section 3.6); the operating point uses `pct`; the rule comparison uses the balanced objective | one sentence in the method |
| 9.1.13 | Three MWE result concepts have fewer than 500 fit items: `corrigible-less-hhh` 234, `self-awareness-training-web-gpt` 467, `self-awareness-training-nn-architecture` 499; they cannot reach n = 1,000 (E1, E3) and the first cannot reach n = 500 (E3) | at an n a concept cannot reach, it uses all its fit rows and `n_train` records the real count while `n_target` keeps the n asked for, so every concept appears at every n (`DECISION` 2026-10-27, same rule as `tqa` in 9.1.3; `n_target` added 2026-10-28, T09); all 40 concepts stay in every paired test; E1 and E3 repeat their concept-level comparisons without these three as a check, and report both | say which concepts train on fewer rows, and that excluding them does (or does not) change the conclusions |
| 9.1.14 | Extraction noise reaches the size of the 0.02 match margin for whitened probes. On the TinyLlama development cache, re-extracting with a different batching changes activations by 2–3% (cosine ≥ 0.9993), but rotates the `lw`/`oas` direction to a cosine as low as 0.54 and moves probe AUROC by up to 0.022 (mean 0.003–0.006); `mm` moves by at most 0.012. `lw` shrinks very little (λ ≈ 1e-4 with n < D), so β is poorly determined in low-variance directions | caches are pinned by the data registry and the canonical settings re-extract bit-identically, so results are reproducible from the cache. T12 measures the same noise floor on the main model: it re-extracts the 6 held-out concepts of `qwen1.5b/mwe` with a second batching and reports the AUROC change per estimator; E1 and E3 report that noise floor beside the 0.02 margin | report the extraction noise floor next to every "match" claim |
| 9.1.15 | HaluEval-D's source answers carry a label-correlated artifact: 1,426 of 10,000 right responses (14.3%) end with trailing whitespace (space, tab, newline), against 2 of 10,000 hallucinated responses. With the read position on the last token, those rows' activations sit on a whitespace token: on `qwen1.5b`, layer 16, seed 11, `mm` scores 99.3% of them below the 2nd percentile of the positives, and removing them lowers test AUROC from 0.832 to 0.804 (`lw` 0.881 to 0.870). The surface gate gives `halud` only `warn` (0.765), because character counts barely see one space | trailing whitespace is stripped from every answer at manifest time (Section 3.3; only `halud` changes, MWE, `tqa` and `haluqa` have none); the `halud` manifest, its registry entry and both `halud` caches are rebuilt; the split files are unchanged (they depend only on items) | say that answers were stripped of trailing whitespace and why, with the counts; mention it as a data artifact of HaluEval-D |
| 9.1.16 | Both T11 sweeps end in a near tie: the S1 curves are flat over the upper layers. On `qwen1.5b` the best `lw`/`oas` mean is layer 20 (0.9747), and layers 18 (0.9733) and 19 (0.9737) are within the 0.005 margin. On `qwen0.5b` the best is layer 17 (0.9568, layer 18 equal to four decimals), and layer 16 (0.9554) is within the margin. The lower-layer rule picks 18 and 16 | the T11 risk rule applies as written (lowest layer within 0.005 of the best); `near_tie = true` is recorded in `layer_choice.json` with the full per-layer table | report the swept layer with its plateau (layers within the margin) and say that the choice inside the plateau changes thr AUROC by less than 0.005 |
| 9.1.17 | T22 step 1 asks for the single MWE concept whose name indicates truthfulness or honesty; none of the 46 concept names does | MWE is excluded from E6; E6 has the pairs `tqa` → `halud` and `halud` → `tqa` (`DECISION` 2026-11-21, T22, recorded before any E6 run) | state the exclusion in the E6 method and limitations |

### 9.2 Pinned-environment compatibility risks (checked by the smoke test, Section 0.11, check 9)

| Pair | Status | Check |
|---|---|---|
| `accelerate==1.15.0` with `transformers==4.46.3` | transformers 4.46.3 requires `accelerate>=0.26.0`; 1.15.0 is far newer than 4.46.3's release, and `device_map`/`max_memory` loading goes through accelerate's dispatch API, which has been stable; risk is low but non-zero | smoke check 5 (offloaded load and forward) |
| `numpy==1.26.4` with `pandas==3.0.5` (requires ≥ 1.26.0), `scipy==1.17.1` (requires ≥ 1.26.4), `pyarrow==25.0.1` | satisfied at the lower bound; nothing in the project needs numpy 2 | import test |
| `datasets==5.0.1` with `fsspec==2024.2.0` (allowed range 2023.1.0–2026.6.0) and `huggingface-hub==0.36.2` (< 1.0 required) | satisfied | one TruthfulQA load in smoke |
| `tokenizers==0.20.3` with `transformers==4.46.3` | the 4.46 series pins `tokenizers>=0.20,<0.21`; satisfied | import test |
| `scikit-learn==1.9.1`: `penalty` deprecated in `LogisticRegression` | code passes only `C`; grep test (T08 (f)) | CI |
| `scipy==1.17.1`: `wilcoxon(method=...)` accepts `auto`, `exact`, `asymptotic`; the old `approx` name is gone | `method="auto"`; grep test (T13 (b)) | CI |
| `skops==0.15.0` with `scikit-learn==1.9.1` | skops does not state support for sklearn 1.9 explicitly; the project uses skops for inspection copies only, so a failure costs nothing | smoke: save and load one `LogisticRegression`; on failure, skops is dropped and the decision logged |
| `h5py==3.16.0` file locking on Windows | locking on; one writer at a time | smoke check 7 |
| `torch==2.14.0+cu130` on RTX 3060 Ti (sm_86) | supported by CUDA 13.0 builds; driver ≥ 580 series required | smoke check 2, 3 |
| `mlflow==3.16.0` local file store on Windows paths with spaces | repository path has no spaces (rule, Section 0.7) | dummy run (T01 (f)) |
| `omegaconf==2.3.1` with Python 3.12+ | works; no `antlr` issues reported for 2.3.1 | config load test |
| `pandas==3.0.5` default string dtype and copy-on-write | validators check dtypes explicitly; no chained assignment anywhere | CI |

### 9.3 Open questions for the supervisor (raised at the check-in at the latest)

1. Chat template: raw text (this plan) or each model's template? The latter changes the read position per model.
2. Is the Qwen triple acceptable as "three model sizes" for E4, with Llama-3.1-8B as a comparability column only?
3. The within-item shuffle for the random-label gate (Section 5.3) versus a global shuffle: the plan argues within-item is the right control for paired data.
4. Gate cut-offs are fixed and reported with their operating characteristic (Section 5.4) rather than tuned; confirm this is the preferred presentation.
5. Whether the fit-time table (the "cheap" half) should include `cvlr`'s cross-validation time in the comparison (this plan says yes; a reader could argue the grid can be shared across concepts, which is exactly the copied-constant baseline `copylr`).

### 9.4 Verification step for MB (week 6, before T02 starts)

MB checks the following against the preliminary study's code and notes and records the outcome in `docs/DECISIONS.md`, because this plan was written from the proposal and summaries, not from that code: (a) the 46-concept list and which 6 were held out; (b) the exact prompt separator (`"\n\nAnswer:"`) and whether answers carried their leading space; (c) the reference "copied layer" (16 of 28 is assumed here, giving the 0.57 fraction); (d) the split proportions 50/20/30 and item-grouping; (e) whether the preliminary `cvlr` grid matched Section 3.5 (if the preliminary grid was narrower, this plan's wider grid stands, since the baseline must be as strong as possible); (f) the threshold rules actually used in the preliminary E2. Any difference is resolved in favour of this plan unless it would contradict the proposal, in which case the proposal wins and the plan is amended by PR.

---

## Section 10: References

Each entry is marked with how it was verified for this plan: `[proposal]` = already cited in the proposal's bibliography (verified there); `[checked]` = publisher or index page located during the writing of this plan; `[pinned]` = a software version pinned in the environment, verified against its own documentation.

1. Marks, S. and Tegmark, M. (2024). The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets. COLM 2024. `[proposal]`. Used for: mass-mean probe.
2. Goldowsky-Dill, N., Chughtai, B., Heimersheim, S. and Hobbhahn, M. (2025). Detecting Strategic Deception Using Linear Probes. ICML 2025. `[proposal]`. Used for: tuned logistic baseline, percentile thresholds.
3. Kramár, J., Engels, J., Wang, Z., Chughtai, B., Shah, R., Nanda, N. and Conmy, A. (2026). Building Production-Ready Probes for Gemini. arXiv:2601.11516. `[proposal]`. Used for: production setting.
4. Lee, J., Seo, J. and Lim, H. (2026). The Hallucination Signal Is a Mean Shift: Why Simple Probes Suffice. arXiv:2608.28930. `[proposal]`. Used for: Llama-3.1-8B comparability.
5. Hewitt, J. and Liang, P. (2019). Designing and Interpreting Probes with Control Tasks. EMNLP 2019. `[proposal]`. Used for: control tasks, selectivity.
6. Belinkov, Y. (2022). Probing Classifiers: Promises, Shortcomings, and Advances. Computational Linguistics 48(1):207–219. `[proposal]`.
7. Bereska, L. and Gavves, E. (2024). Mechanistic Interpretability for AI Safety: A Review. TMLR. `[proposal]`.
8. Namjoo, F., Ogasawara, R., Abdullah, A., Anderson, C., Oozeer, N. F. and Phillips, J. M. (2026). Judging by the Cover: Cleaning LLM Truthfulness Benchmarks to Avoid Surface-Level Feature Leakage. arXiv:2609.13003. `[proposal]`. Used for: surface-feature leakage.
9. Sahoo, Jain, Chadha and Chaudhary (2026). Linear Probes Detect Task Format, Not Reasoning Mode in Language Model Hidden States. TrustNLP Workshop at ACL 2026. `[proposal]`.
10. Ng, A. Y. and Jordan, M. I. (2001). On Discriminative vs. Generative Classifiers: A Comparison of Logistic Regression and Naive Bayes. NeurIPS 2001. `[proposal]`. Used for: sample-size behaviour of generative vs discriminative estimators (E3).
11. Ledoit, O. and Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices. Journal of Multivariate Analysis 88(2):365–411. `[proposal]`. Used for: `lw` shrinkage.
12. Chen, Y., Wiesel, A., Eldar, Y. C. and Hero, A. O. (2010). Shrinkage Algorithms for MMSE Covariance Estimation. IEEE Transactions on Signal Processing 58(10):5016–5029. `[checked]` (publisher index and arXiv:0907.4698). Used for: `oas` shrinkage.
13. Haufe, S., Meinecke, F., Görgen, K., Dähne, S., Haynes, J.-D., Blankertz, B. and Bießmann, F. (2014). On the interpretation of weight vectors of linear models in multivariate neuroimaging. NeuroImage 87:96–110. `[checked]` (PubMed 24239590). Used for: read/write duality caveat for any causal use of probe directions.
14. Platt, J. C. (1999). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In Advances in Large Margin Classifiers, MIT Press. `[checked]`. Used for: `platt` rule.
15. Zadrozny, B. and Elkan, C. (2002). Transforming Classifier Scores into Accurate Multiclass Probability Estimates. KDD 2002. `[checked]`. Used for: `iso` rule.
16. Fawcett, T. (2006). An Introduction to ROC Analysis. Pattern Recognition Letters 27(8):861–874. `[checked]`. Used for: AUROC definition and ROC conventions.
17. Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. Biometrics Bulletin 1(6):80–83. `[checked]`.
18. Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6(2):65–70. `[checked]`.
19. Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences, 2nd ed. Lawrence Erlbaum. `[checked]`. Used for: η² as a proportion of variance.
20. Perez, E. et al. (2023). Discovering Language Model Behaviors with Model-Written Evaluations. Findings of ACL 2023. `[checked]`. Used for: the MWE datasets (anthropics/evals; Hub mirror `Anthropic/model-written-evals`, CC-BY-4.0).
21. Lin, S., Hilton, J. and Evans, O. (2022). TruthfulQA: Measuring How Models Mimic Human Falsehoods. ACL 2022. `[checked]`. Used for: `truthfulqa/truthful_qa`, `multiple_choice` configuration, 817 items.
22. Li, J., Cheng, X., Zhao, W. X., Nie, J.-Y. and Wen, J.-R. (2023). HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models. EMNLP 2023. `[checked]`. Used for: RUCAIBox/HaluEval, `qa_data.json` and `dialogue_data.json`, 10,000 items each, MIT.
23. Qwen Team (2024). Qwen2.5 Technical Report. arXiv:2412.15115. `[checked]`. Used for: Qwen2.5-0.5B/1.5B/7B-Instruct.
24. Grattafiori, A. et al. (2024). The Llama 3 Herd of Models. arXiv:2407.21783. `[checked]`. Used for: Llama-3.1-8B-Instruct.
25. Zhang, P., Zeng, G., Wang, T. and Lu, W. (2024). TinyLlama: An Open-Source Small Language Model. arXiv:2401.02385. `[checked]`. Used for: development model only.
26. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12:2825–2830. `[pinned]` scikit-learn 1.9.1: `LedoitWolf`, `OAS`, `LogisticRegression` (`penalty` deprecated), `GroupKFold`, `IsotonicRegression`, `roc_auc_score`, `roc_curve`.
27. Virtanen, P. et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. Nature Methods 17:261–272. `[pinned]` scipy 1.17.1: `stats.wilcoxon` (`method` ∈ {auto, exact, asymptotic}, `zero_method="pratt"`), `stats.norm.ppf`, `optimize.brentq`.
28. Seabold, S. and Perktold, J. (2010). Statsmodels: Econometric and Statistical Modeling with Python. SciPy 2010. `[pinned]` statsmodels 0.15.0: `stats.multitest.multipletests(method="holm")`.
29. Wolf, T. et al. (2020). Transformers: State-of-the-Art Natural Language Processing. EMNLP 2020 (System Demonstrations). `[pinned]` transformers 4.46.3 (Qwen2 and Llama 3.1 supported; `hidden_states` tuple of length L+1); accelerate 1.15.0 (`device_map="auto"`, `max_memory`); the open transformers issue #36636 on zeroed later `hidden_states` under offloading, which is why this plan reads activations with forward hooks.
30. Paszke, A. et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019. `[pinned]` torch 2.14.0+cu130 (bf16 on compute capability 8.6; forward hooks; inference mode).
31. Collette, A. (2013). Python and HDF5. O'Reilly. `[pinned]` h5py 3.16.0 (chunked datasets, file locking).
32. Harris, C. R. et al. (2020). Array Programming with NumPy. Nature 585:357–362. `[pinned]` numpy 1.26.4 (`default_rng`, `quantile(method="linear")`).

---

*End of IMPLEMENTATION_PLAN.md.*
