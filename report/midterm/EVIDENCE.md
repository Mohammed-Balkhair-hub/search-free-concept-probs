# Evidence ledger: midterm report

Every number in `main.tex` either comes from a macro in `generated/numbers.tex` (written by `build_numbers.py` from stored results) or is listed in Part B.2 with its source. Repository state: branch `report/midterm`, from `main` at `0201170` (2026-11-03). No result comes from an unmerged branch. The only branches not in `main` (`T07`, `t02-data-loaders`) were merged earlier as squashed commits.

Status labels:
- **FINAL**: a canonical run (clean tree, listed seeds) whose acceptance tests pass.
- **PRELIMINARY**: the run exists, but its scope is incomplete or a review is pending.
- **NOT YET RUN**: planned only.

Nothing is frozen yet; T23 freezes on 29 Nov.

## A. Status matrix

### Pipeline stages and gates

| Item | Status | Evidence (file) | Commit / run | Seeds | Concepts | Caveats |
|---|---|---|---|---|---|---|
| S0 position check, structural (all manifests) | FINAL | `docs/Tasks/T04_REPORT.md` | T04 | – | 4 datasets | – |
| S0 numeric, MWE, `qwen1.5b` and `qwen0.5b` | FINAL | `docs/DECISIONS.md` (2026-10-29, T11): 0.500000 on all 46 | `20261029-013124-T11-qwen1.5b-mwe-s11`, `…013133…qwen0.5b…` | 11 | 46 | The `qwen1.5b` prompt-only cache is not on SA's machine, so the value is taken from the decision log. S0 on the non-MWE prompt-only caches is not reported in the report. |
| S1 layer sweep | FINAL | `results/derived/layer_choice.json` | T11 runs | 11, 22, 33 | 6 held-out | Near tie (layers 18–20 within 0.0015 on 1.5B). Two models only. |
| S2 estimators `mm`/`lw`/`oas`/`cvlr`/`copylr` | FINAL | `configs/base.yaml`, `docs/IMPLEMENTATION_PLAN.md` §3.5 | T05, T08 | – | – | `copylr` λ = 30 awaits TA's review |
| S3 threshold rules | FINAL | §3.6; E2 | T06, T15 | – | – | `gauss` misses its FPR target (E2) |
| S4 signal gate | PRELIMINARY | `results/derived/GATES_tables.md` | `20261102-200916-T16-qwen1.5b-mwe-s11` | 3 | 40 + 3 datasets | No known-good study for this gate. v1 definition of a true rejection. |
| S4 surface gate | PRELIMINARY | same | same | 3 | 40 + 4 datasets | Gave only a warning on the `halud` whitespace artifact, which was found by hand (T12) |
| S4 random-label gate | PRELIMINARY | same | same + study `20261102-195415-T16-qwen1.5b-mwe-s11` | 3 (study: seed 11) | 40 + 3 | Known-good study: 10 concepts × 20, `oas` only |
| S5 operating point | FINAL (E1, E2, E3 MWE) | `results/derived/E2_tables.md`, `E3_tables.md` | – | 3 | – | Mean achieved FPR 0.026–0.028 against the 0.02 target |

### Experiments

| Item | Status | Evidence (file) | Commit / run | Seeds | Concepts | Caveats |
|---|---|---|---|---|---|---|
| E1 layer × estimator | FINAL | `results/derived/E1_tables.md`, `docs/analysis/E1.md` | `20261029-034653-T14-qwen1.5b-mwe-s11` (git `eae8c5f`) | 11, 22, 33 | 40 | Two adjacent layers. TA's H1 paragraph is pending. All 960 probe files exist (`probes/20261029-034653-…`; reloaded by E2). |
| E2 threshold rules and trap | FINAL | `results/derived/E2_tables.md`, `docs/analysis/E2.md` | `20261102-201931-T15-qwen1.5b-mwe-s11` | 3 | 40 | Acceptance (a) passes for `pct` (0.022–0.028) and misses for `gauss`, after the module was checked |
| E3 n-sweep, MWE | FINAL (λ PRELIMINARY) | `results/derived/E3_tables.md` | `20261103-013400-T17-qwen1.5b-mwe-s11` | 3 | 40 | The run folder is on MB's machine only; the numbers come from the committed derived tables |
| E3, `tqa` and `halud` | PRELIMINARY | same | `20261103-012407-…-tqa`, `…012900…-halud` | 3 | 1 each | No test possible (one concept each) |
| Gate table v1 | PRELIMINARY | `results/canonical/gate_table_v1.csv` (388 rows) | T16 build | 3 | 40 + 4 | v2 (T23) adds E3's n axis |
| E4 model sizes | NOT YET RUN | – | – | – | – | The 7B cache has not been extracted (T18 not started) |
| E5 layer sweeps across datasets and models | NOT YET RUN (S1 on 2 models only) | – | – | – | – | – |
| E6 transfer | NOT YET RUN | – | – | – | – | – |
| Causal / steering / Patchscope check | NOT YET RUN | no code in the repo (grep: only the literature review mentions steering) | – | – | – | – |

### Datasets and models

| Item | Status | Evidence (file) | Commit / run | Caveats |
|---|---|---|---|---|
| `mwe` | FINAL | `docs/DATA.md` | – | 45,400 items and 90,800 rows. 40 result concepts (39,400 items) and 6 held-out (6,000). 3 files are undersized (468, 998, 934 records). |
| `tqa` | FINAL | `docs/DATA.md` | – | 817 items. The fit split is 409 items = 818 rows (plan issue 9.1.3; the "816" in the older plan copy is wrong). thr has 163 negatives and test 245. |
| `halud` | FINAL | `docs/DATA.md` | – | 10,000 items, with trailing whitespace stripped (T12). thr has 2,000 negatives and test 3,000. |
| `haluqa` | FINAL (excluded by gate) | `GATES_tables.md` | – | Surface gate AUROC 0.984 |
| Qwen2.5-1.5B (main) | FINAL | `configs/models.yaml` | – | Revision `989aa79…` |
| Qwen2.5-0.5B | S1 only | `layer_choice.json` | – | – |
| Qwen2.5-7B | NOT YET RUN | `configs/models.yaml` (bf16, CPU offload) | – | Not 4-bit and not on Ibex |
| Llama-3.1-8B | NOT YET RUN | `configs/models.yaml` | – | – |
| TinyLlama | development only | `configs/models.yaml` (`in_results: false`) | – | – |

## A.2 Proposal against the repo

| Proposal (docs/proposal.pdf) | Repo | Reported in the report? |
|---|---|---|
| Models: TinyLlama-1.1B, Qwen2.5-1.5B (fp16), Qwen2.5-7B (4-bit) | TinyLlama for development only; Qwen2.5-1.5B main (bf16 forward, fp16 cache); Qwen2.5-0.5B added; 7B bf16 with offload; Llama-3.1-8B added | Changes |
| "40 × 1,000 pairs" MWE | 46 files, 45,400 items; 3 undersized | Changes |
| HaluEval-D "10,000 pairs; surface score reported" | 10,000 items; surface warn 0.773; trailing-whitespace artifact stripped | Motivation, Gates |
| HaluEval-QA "expect to reject" | Rejected, 0.984 | Gates |
| "3 to 10 seeds" | 3 everywhere; 10 planned for E6 | Changes |
| "about 4 GB per model" | `qwen1.5b` caches 11.9 GB (8.10 + 1.80 + 1.80 + 0.16; T12 report); 7B MWE estimated at 19.1 GB (plan §7.4) | Changes (feedback 5) |
| Three direction methods | 5 (`mm`, `lw`, `oas`, `cvlr`, `copylr`) | Core idea |
| S3: four rules | Four rules, two objectives (plan issue 9.1.12) | Core idea, E2 |
| Weekly plan, week 10 "E3 on MWE; check-in" | E3 on all three datasets done in week 10; check-in presentation cancelled by the course; T18 (7B) not started | Changes, Status |
| Success criterion (≈0.02 of tuned; gates reject ≥1) | MWE pass; `tqa`/`halud` fail; gates reject `haluqa` and weak `mm` probes | Introduction, Evaluation |
| Division of labour | Matches; SA also ran E2 (T15), which the proposal gave to MB | Group members |

## B. Claims table

### B.1 Macro-generated numbers

Every macro value is in `generated/numbers.json`. Grouped by source:

| Macro prefix | Value examples | Source file | Query / computation |
|---|---|---|---|
| `EOneAuc*`, `EOneSeedSd*`, `EOneSel*` | `oas` swept 0.977 [0.961, 0.988] | `results/derived/E1_tables.md`, "Cells" | Concept-mean test AUROC; CI = bootstrap over concepts (`scripts/analyse_E1.py`) |
| `EOneEta*` | estimator 0.525, layer 0.054 | E1_tables "eta^2" | η² of seed-averaged AUROC with concept blocking |
| `EOneGap*` | 0.268; 90.5% / 41.2% | E1_tables "Gap" | As stored |
| `EOneMed*`, `EOneP*`, `EOneLayerMed*` | `oas`−`cvlr` median −0.0013, Holm p 2.1e-5; layer `mm` +0.065 | E1_tables comparisons | Paired Wilcoxon over 40 concepts, Holm per family |
| `EOneShuf*` | 4,800 refits, 0.369–0.617, median 0.502 | E1_tables "Shuffled-label" | As stored |
| `ETwo*` | `lw` inflation 12.8×, `oas` 7.7×, `cvlr` 2.2×; medians thr 0.022–0.028 | `results/derived/E2_tables.md` | Per concept = mean over seeds; inflation = mean(fit)/mean(thr) |
| `ETwoMiss*` | 12–16 of 40 concepts outside 0.02 ± 0.01 (`pct`) | E2_tables "Certification quality" | As stored |
| `EThree*` | `oas`−`cvlr` MWE −0.0004 (n 50, p 0.868, match); `tqa` −0.068 ± 0.014; `halud` −0.078 ± 0.019; copied-λ cost 0.031 [0.017, 0.045] | `results/derived/E3_tables.md` | As stored (`scripts/analyse_E3.py`) |
| `EThreeRec*`, `EThreeFpr*` | `halud` n 1000: `oas` recall 0.19 at FPR 0.020; `cvlr` 0.54 at 0.019 | E3_tables "Operating point" | Mean over concepts and seeds |
| `EThreeRatio*` | `cvlr`/`oas` fit time 3.3× (MWE, n 1000) | E3_tables "Fit-time ratio" | Median fit seconds |
| `LambdaCopied*` | 30, CV AUROC 0.936, grid of 22 | `results/derived/lambda_copied.json` | As stored |
| `Swept*`, `BestLayer*`, `Blocks*` | 18 of 28 (best 20) | `results/derived/layer_choice.json` | Argmax of `choice_mean` for the best layer |
| `Surf*`, `PipeAuc*`, `Sig*`, `Rand*`, `Study*` | `haluqa` 0.984 reject; pipeline 0.996; 0/200 [0.0%, 1.9%]; 6/200 [1.4%, 6.4%] | `results/derived/GATES_tables.md` | As stored (`scripts/gate_table.py build`) |
| `GateTableRows` | 388 | `results/canonical/gate_table_v1.csv` | Row count |
| `PerConcept*` | 35 within 0.02; 5 below −0.02; worst −0.095 (`self-awareness-training-nn-architecture`) | `results/runs/20261029-034653-T14-…/metrics.parquet`, cached in `generated/local_summaries.json` | Swept layer, test AUROC, real labels, mean over seeds per concept, `oas` − `cvlr` (**computed for this report**) |
| `EtaNoMM*` | without `mm`: layer 0.067, estimator 0.028, concept 0.723 | E1 metrics, cached in `generated/local_summaries.json` | `probepipe.stats.eta_squared` on E1 rows with estimator ≠ `mm`, test split, real labels (**computed for this report; post-hoc sensitivity check**) |
| `PerConceptMMBetter` | 7 concepts where `mm` ≥ `oas` (not quoted in the text) | same | same (**computed for this report**) |
| `Neg*` | thr negatives: MWE 200 (min 94), `tqa` 163; test: `tqa` 245 | T14 and T16 metrics, `n_neg_eval` | min/max over real-label rows (**computed for this report**) |
| `Haluqa*` | hallucinated answer longer in 96.9% of 10,000 items; median 58 vs 12 chars | `data/manifests/haluqa/rows.parquet` | `answer_text` length per label (**computed for this report**) |
| `Rows*`, `Items*` | MWE 90,800 / 45,400; `tqa` 817 items | manifests | Row and unique item counts (agree with `docs/DATA.md`) |

### B.2 Numbers typed in the text (not results of our runs, or quoted from docs)

| Claim | Value | Source |
|---|---|---|
| `halud` trailing whitespace | 1,426 right vs 2 hallucinated of 10,000 | `docs/DATA.md`, `docs/DECISIONS.md` (T12) |
| `mm` test AUROC before/after removing those rows | 0.832 → 0.804 | `docs/DECISIONS.md` (2026-10-28, T12) |
| Extraction noise | ≤ 0.011 AUROC for `oas`, layers 10–20 | `docs/DECISIONS.md` (T12), `docs/ENVIRONMENT.md` |
| Relative depths | 0.57 (copied, `copied_layer_fraction`), 0.64 (swept) | `configs/base.yaml`, `layer_choice.json` |
| Signal-rejected `mm` AUROC | 0.60–0.64 (0.596–0.640) | `docs/analysis/GATES.md` §2 |
| Expected FPR of `pct` at 200 negatives | ≈ 0.025 (0.0248) | `docs/analysis/E2.md` §3 |
| Extraction times and sizes | MWE 9.9 min, 8.1 GB; others 1 + 5 + 5 min, 0.16 + 1.80 + 1.80 GB | `docs/Tasks/T12_REPORT.md` §2 |
| `qwen1.5b` four full caches | 11.9 GB (13.7 GB with the prompt-only caches) | sum of the T12 table; `docs/DATA.md` cache table |
| 7B MWE cache estimate | 18.9 GB | plan §7.4 formula N × (L+1) × D × 2 bytes with the real N = 90,800 (the plan's 19.1 GB uses 92,000) |
| Logged GPU extraction time | about 26 min: TinyLlama 75.9 s + 15.4 s; Qwen-1.5B tqa ~1, halud 5, haluqa 5, mwe 9.9 min, prompt-only < 20 s each; Qwen-0.5B mwe 3.8 min. Untimed: MWE prompt-only caches, halud re-extraction, noise-floor re-extraction | `docs/ENVIRONMENT.md`, T03, T11, T12 reports |
| CPU times | E1 2 h 01 min; E3 MWE 3 h 46 min; S1 30 min (1.5B), 13 min (0.5B) | T14, T17, T11 reports |
| Closed-form fit slowdown at 7B width | about 4× (`oas` 1.40 s → 5.83 s) | `docs/Tasks/T05_REPORT.md`, fit-time table |
| Second short MWE thr split | 187 negatives (`self-awareness-training-web-gpt`) | E2_tables, threshold-split negatives |
| E3 settings | 3,135 = 3,000 + 75 + 60 | `docs/Tasks/T17_REPORT.md` |
| 7B extraction estimate | 2–5 h offloaded | plan §7.4 |
| Gate cut-offs | 0.65; 0.60/0.90; δ 0.05; leak band [0.35, 0.65] | `configs/gates.yaml` |
| `cvlr` grid | 22 λ × 2 scalings × 5 folds | `configs/base.yaml`, plan §3.5 |
| Splits | 50/20/30 by item | `configs/base.yaml` `splits` |
| S0 | 0.500 on all 46 concepts, both Qwen models | `docs/DECISIONS.md` (T11) |
| Versions | torch 2.14.0, transformers 4.46.3, scikit-learn 1.9.1, statsmodels 0.15.0 | `env/requirements.lock.txt` |
| Lee et al. | 0.834 / 0.920 / 0.952, C = 0.001, Qwen2.5-7B among models | arXiv:2608.28930 v2 PDF text (checked) |
| Goldowsky-Dill et al. | λ = 10 "a reasonable compromise", layer 22 of 80, 1% FPR on Alpaca control, "two layers later" quote | arXiv HTML 2502.03407 (checked); ICML 2025, PMLR 267 |
| Kramár et al. | informed deployment in user-facing Gemini; pairing with prompted classifiers | arXiv:2601.11516 abstract (checked) |
| Namjoo et al. | HaluEval QA AUC 0.973 from surface features | Project page / arXiv:2609.13003 (checked) |
| IDs | 218819, 224819, 218833 | `docs/proposal.pdf` |
| No H1 prediction recorded; no 7B run; Ibex not used; all three used Claude Opus 5.5 | SA (user), 2026-11-03 |
| AI co-author trailers | Claude Opus 5.5 on commits of all three authors; Claude Opus 5 and Claude Sonnet 5 on SA's T02 commits | `git log --all` trailers |

Rounding: macros round half up from the stored decimal (e.g. 0.0255 → 0.026), via `fixed()` in `build_numbers.py`.
