# Final report draft: task report

Owner: MB (drafted with Claude Fable 5.2 in Claude Code). Branch: `final-report-draft`, from `main` at `7feeaa1`. Date: 2026-11-24. Not merged, not pushed.

**Deliverables:**
- `report/final/main.pdf`: 11 pages. The body ends on page 9; references are on pages 9 to 11.
- `report/final/main.tex`, `main.bib`, `usenix.sty` (same template as the midterm report).
- `report/final/build_numbers.py`, `e8_numbers.py`: every number in the text, as LaTeX macros in `report/final/generated/`.
- `docs/analysis/E8.md` and `results/shrinkage/`: the fixed-shrinkage experiment.
- `report/figures/fig_E8_shrinkage.pdf` (`scripts/plot_shrinkage.py`): the E8 figure.
- `docs/literature_notes/`: reading notes on the 15 papers checked for Related Work.
- This file.

## 1. What the report says

Title: "How Much Shrinkage? What Makes a Linear Concept Probe a Reliable Alarm".

One quantity, the regularisation strength, orders the results:

| Finding | Section | Figure / table |
|---|---|---|
| F1: probes that tie on AUROC do not tie as alarms | 6.1 | `fig_F1_alarms` |
| F2: the closed-form probe stops learning; formula λ falls as 1/n | 6.2 | `fig_F2_learning` |
| E8: a fixed λ = 0.1 for the closed-form probe | 6.3 | Table 3 (`generated/tab_E8.tex`), `fig_E8_shrinkage` |
| F3: with no covariance correction the probe follows a 2% token imbalance | 6.4 | `fig_F3_nuisance` |
| F4: whether the layer matters depends on the concept family | 6.5 | `fig_F4_layers` |
| Model size, H1–H3, transfer, gates | 6.6 | Table 4 |

## 2. E8 result

Run: `scripts/shrinkage_sweep.py` (1,230 fits, 16 values of λ per fit, about 85 minutes; the two 7B cells took 55 of them). Analysis: `scripts/analyse_shrinkage.py`.

| Group | Confirm rows | Better than `oas` (recall) | Within 0.02 AUROC of `cvlr` |
|---|---|---|---|
| AI-risk (MWE) | 5 | 5 | 5 |
| Persona (MWE) | 5 | 2 (both 7B); lower in 2 | 5 |
| TruthfulQA, HaluEval-Dialogue | 2 | 2 | 0 (0.035 and 0.027 behind) |
| All | 12 | 9 | 10 |

- λ = 0.1 was chosen on the pilot cell (1.5B, MWE, layer 18). The pilot is shown in Table 3 with an asterisk and is not counted.
- The best λ differs by family (0.01–0.1 persona, 0.1–0.7 AI-risk, 0.5 hallucination). These are read off test data.
- With its best λ the closed-form probe is within 0.002 AUROC of `cvlr` in all 14 rows. This is optimistic (the best of 14 values on test) and the report says so.
- At n = 50 the formula shrinks more than 0.1, and `oas` beats the fixed λ on both hallucination datasets.

## 3. Decisions made while writing

- The title changed after E8 (see `docs/DECISIONS.md`, 2026-11-24).
- The intro claim was narrowed: the falsifier is "a fixed shrinkage does no better than the formula", not "a fixed constant matches the tuned probe".
- H3 is reported as supported in part (the copied penalty costs AUROC and recall on persona concepts).
- The steering pilot is not mentioned. Limitation 7 says only that causality was not tested.
- Mass-mean per-seed numbers and the Yes-matching counts come from `configs/figures.yaml` (`nuisance`), as in the figures.

## 4. Open items before submission

Red `[confirm: …]` marks in the PDF:

| Where | What | Who |
|---|---|---|
| 6.6 Gates | Update the gate sentence from gate table v2 | SA |
| Group members | Contributions since the midterm | MB, TA, SA |
| AI-use disclosure | Wording; spot-check the claims about cited papers against `docs/literature_notes/` | all |

Numbers copied by hand into `main.tex` (not from `build_numbers.py`), each from a file in `docs/analysis/`:

| Macro | Value | Source |
|---|---|---|
| `\EtaEstMain`, `\EtaLayerMain` | 0.525, 0.054 | `E1.md` |
| `\EtaEstSmall`, `\EtaEstLarge` | 0.623, 0.411 | `E4.md` §2 |
| `\TransferLow/High`, `\InDistLow/High` | 0.51–0.68, 0.79–0.93 | `E6.md` §1 |
| `\SurfHaluqa`, `\PipeAucHaluqa` | 0.984, 0.996 | `GATES.md` §1, §3 |
| `\HalluGapLow/High` | 0.03–0.08 | `E3.md` |

Other open points:
- The report is 11 pages; check the page limit of the final report. Figures float away from their sections; tune the layout when the text is final.
- SA and TA have not yet run `python scripts/build_canonical.py verify` on their machines.
- Figure `fig_E4_scale` is not used in the report.

## 5. Figures and related work (2026-11-24, after E8)

**Figures.** F1 to F4 are drawn from the frozen file and did not change. One figure was added, `fig_E8_shrinkage`: recall at 2% FPR and the false-positive rate with θ on the fitting rows, along the whole λ grid, for the four 1.5B confirmation rows, with the OAS formula, the fixed λ and `cvlr` marked. It is made by `scripts/plot_shrinkage.py`, not by `make_figures.py`, because E8 is outside the frozen file.

**Papers.** Fifteen papers were read in full text by Claude agents (one agent per two to four papers; notes in `docs/literature_notes/`). All six arXiv numbers that were marked unread exist and are now cited. What changed in the report:

| Paper | What the text says | Effect on the report |
|---|---|---|
| Goldowsky-Dill et al. 2025 | Penalty 10, called a compromise because the best value depends on the dataset; LR, difference of means and LDA have similar AUROC but LR has the best recall at 1% FPR; two layers later recall is near 0 | Cited as precedent for parts of F1, F4 and the E8 caveat |
| Marks and Tegmark 2024 | Covariance-corrected mass-mean equals LDA, used in distribution only; accuracy only, balanced data; the claim that it matches logistic regression is theoretical | Related Work states this; no claim that they found it empirically |
| MacDiarmid et al. 2024 | Difference of means at a yes/no answer token, AUROC above 0.99, threshold calibration left to future work | Cited as the construction F3 shows to be fragile |
| Ledoit and Wolf 2004; Chen et al. 2010 | Minimise covariance estimation error; neither states a 1/n rate (it follows from the formulas for fixed dimension); neither studies classification | The Core idea paragraph was corrected |
| Wu and Wei 2026 (2610.30678) | Tuned logistic probes keep improving from 32 to 10^6 labels on Qwen2.5 0.5B to 72B | Supports F2: the plateau belongs to the formula |
| Gao 2026 (2610.04575); Tehabsim et al. 2026 (2611.11067) | Alarm budgets and realised FPR; failures located in the calibration data | Closest to F1; we add the estimator as a cause |
| Stacey et al. 2026 (2604.11662) | Probes for answer correctness largely fail on other datasets | Supports the transfer result |
| Tyagi and Heimersheim 2026 (2610.39766); Nordby et al. 2026 (2604.13386) | Fixed penalties; recall at 1% FPR with few positives; best layer varies by task | Cited for common practice and for F4 |
| Zou et al. 2023; Hewitt and Liang 2019; Belinkov 2022; Sharkey et al. 2025 | No overlapping result; Sharkey et al. list probe regularisation as an open problem | Cited for context |

No paper pre-empts F2, F3 or E8. F1 and F4 have partial precedents (above). Things not verified: venue pages for the 2026 papers (taken from arXiv comments), and numbers that exist only inside figures of the cited papers.

## 6. Rebuild

```
python scripts/shrinkage_sweep.py        # only if results/shrinkage is missing; skips cells already written
python scripts/analyse_shrinkage.py      # docs/analysis/E8.md and the CSV files
python scripts/plot_shrinkage.py         # report/figures/fig_E8_shrinkage.pdf and its caption
sh report/final/build.sh                 # numbers, then pdflatex and bibtex
```

`build.sh` stops if the frozen results file does not match its SHA-256.
