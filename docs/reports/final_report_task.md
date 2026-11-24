# Final report draft: task report

Owner: MB (drafted with Claude Fable 5.2 in Claude Code). Branch: `final-report-draft`, from `main` at `7feeaa1`. Date: 2026-11-24. Not merged, not pushed.

**Deliverables:**
- `report/final/main.pdf`: 9 pages. The body ends on page 8; references are on page 9.
- `report/final/main.tex`, `main.bib`, `usenix.sty` (same template as the midterm report).
- `report/final/build_numbers.py`, `e8_numbers.py`: every number in the text, as LaTeX macros in `report/final/generated/`.
- `docs/analysis/E8.md` and `results/shrinkage/`: the fixed-shrinkage experiment.
- This file.

## 1. What the report says

Title: "How Much Shrinkage? What Makes a Linear Concept Probe a Reliable Alarm".

One quantity, the regularisation strength, orders the results:

| Finding | Section | Figure / table |
|---|---|---|
| F1: probes that tie on AUROC do not tie as alarms | 6.1 | `fig_F1_alarms` |
| F2: the closed-form probe stops learning; formula λ falls as 1/n | 6.2 | `fig_F2_learning` |
| E8: a fixed λ = 0.1 for the closed-form probe | 6.3 | Table 3 (`generated/tab_E8.tex`) |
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
| 7 Related Work | Six papers listed by arXiv number are not cited yet; read and check each before citing (2610.04575, 2611.11067, 2604.11662, 2610.30678, 2610.39766, 2604.13386) | all |
| Group members | Contributions since the midterm | MB, TA, SA |
| AI-use disclosure | Wording | all |

Numbers copied by hand into `main.tex` (not from `build_numbers.py`), each from a file in `docs/analysis/`:

| Macro | Value | Source |
|---|---|---|
| `\EtaEstMain`, `\EtaLayerMain` | 0.525, 0.054 | `E1.md` |
| `\EtaEstSmall`, `\EtaEstLarge` | 0.623, 0.411 | `E4.md` §2 |
| `\TransferLow/High`, `\InDistLow/High` | 0.51–0.68, 0.79–0.93 | `E6.md` §1 |
| `\SurfHaluqa`, `\PipeAucHaluqa` | 0.984, 0.996 | `GATES.md` §1, §3 |
| `\HalluGapLow/High` | 0.03–0.08 | `E3.md` |

Other open points:
- The layout has loose vertical spacing on pages 7 and 8 (floats); tune it when the text is final.
- SA and TA have not yet run `python scripts/build_canonical.py verify` on their machines.
- Figure `fig_E4_scale` is not used in the report.

## 5. Rebuild

```
python scripts/shrinkage_sweep.py        # only if results/shrinkage is missing; skips cells already written
python scripts/analyse_shrinkage.py      # docs/analysis/E8.md and the CSV files
sh report/final/build.sh                 # numbers, then pdflatex and bibtex
```

`build.sh` stops if the frozen results file does not match its SHA-256.
