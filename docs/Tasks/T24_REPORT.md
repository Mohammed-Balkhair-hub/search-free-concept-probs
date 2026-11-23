# Task T24 report: figures and tables from the frozen file

**Card owner:** TA; done by MB. **Reviewer:** MB / SA. **Branch:** `T24-figures-tables`, merged to `main`.

**Status:** all 8 figures, 8 tables and the captions are committed. Every acceptance test passes. MB's three-number spot-check is done (§4).

## 1. What was produced

```
python scripts/make_figures.py          # about 45 s; --only E1 E3 ... for a subset
```

| Output | Content |
|---|---|
| `report/figures/fig_S1_sweep.pdf` | AUROC on thr vs layer, 4 models; swept and copied layers marked |
| `fig_E1_factorial.pdf` | (a) test AUROC and (b) selectivity per estimator × layer rule, 95% CI |
| `fig_E2_trap.pdf` | achieved FPR per concept, θ on thr vs on fit, rules `gauss` and `pct`, log scale |
| `fig_E3_nsweep.pdf` | test AUROC vs n on MWE, TruthfulQA, HaluEval-D, five estimators |
| `fig_E4_scale.pdf` | (a) η² per model; (b) AUROC per estimator per model |
| `fig_E5_layers.pdf` | score vs relative depth per dataset and per model, best layers marked |
| `fig_E6_transfer.pdf` | in-distribution vs transferred AUROC and achieved FPR per estimator |
| `fig_GATE_sweep.pdf` | true / false / mixed rejections per cut-off, per gate (stacked) |
| `report/tables/tab_E1.tex` … `tab_E6.tex`, `tab_gates.tex`, `tab_cost.tex` | booktabs tabulars; every p-value sits beside its effect size and CI |
| `report/figures/captions.tex` | `\captionSOne` … `\captionGate`; each states the concepts, seeds and split |
| `report/figures/preview/*.png` | PNG copies for review (the report uses the PDFs) |
| `configs/figures.yaml` | palette, sizes, and the hashed gate inputs |

## 2. Visual check

Every figure was rendered and inspected, and the tables and captions were compiled with pdflatex at the 6.75 in text width. What the first renders showed, and the fix:

| Problem | Fix |
|---|---|
| Panel letters collided with long titles (E3 "(c)HaluEval…", E6) | Letters moved left, clear of the titles; E6 titles shortened to "TruthfulQA → HaluEval-Dialogue" |
| E2: values clipped at 0.001 sat on the axis without a label | Log axis with a labelled floor "≤0.001"; the caption says why (no false positive) |
| E4: η² "estimator" in orange read like the orange `lw`/`oas` markers; the panel (b) legend touched the `mm` error bar | η² uses purples; the legend moved above the panel |
| E5: reference lines ran through the legend; the two bottom legends overlapped | Legends below each panel with short labels; one key for the dots and lines; y from 0.7 |
| Gate figure: crossing lines and colliding axis labels | Stacked bars (true / false / mixed) with totals; canonical cut-off shaded and bold |
| `tab_E3`, `tab_E4`, `tab_E5` were 72–131 pt too wide; `tab_E1`, `tab_gates` 5–12 pt | E3 and E4 split into panels (A) and (B); E5 grouped by model; long notes split over two lines. No overfull box remains. |
| "$-$0.000" and "$+$0.000" for rounded zeros; `mm` fit times as "0.000144" | A rounded zero has no sign; fit times below 0.01 s print as "<0.01" |

## 3. Acceptance tests

| Test | Result |
|---|---|
| (a) the script asserts the `FROZEN.json` SHA-256 before reading | pass: `read_frozen` raises `FreezeError` on a mismatch; the gate table and the hashed gate inputs are checked the same way |
| (b) two runs give byte-identical PDFs | pass: all 17 outputs (8 PDFs, 8 tables, captions) have the same SHA-256 on a second run |
| (c) every number is re-derived by the table scripts | pass: the same functions on the frozen CSV and on the original run files agree to within 2.8e-6 over 873 numbers (E1 cells, E2 FPR table, E3 curves, E4 η², E5 per dataset, E6 per seed). The difference is the CSV's 6 significant digits. |

Tests: `tests/test_make_figures.py` checks the number formatting and that a test row without its effect size is refused. Full suite: 369 passed.

## 4. Spot-check against the CSV (done when)

Computed by hand, with plain pandas filters on `results_v1.csv` and no analysis code:

| Number | Table | CSV by hand |
|---|---|---|
| E1 `oas`, swept layer, test AUROC | `tab_E1` 0.977 | 0.97656 (120 rows) |
| E2 `lw`, `pct`, θ on fit, achieved FPR | `tab_E2` 0.353 | 0.35275 (120 rows) |
| E6 `cvlr`, HaluEval-D → TruthfulQA, achieved FPR | `tab_E6` 0.301 | 0.30122 (10 rows) |

## 5. Notes for the report (T25)

- **Quote the tables, not `docs/analysis/*.md`.** They agree to the third decimal except where a value sits exactly on a rounding edge: E6 `oas` transferred AUROC is 0.512 in `tab_E6` and 0.513 in `E6.md`.
- **Use the tables with `\input`** inside a `table` environment with `\small`, and the captions with `\caption{\captionEOne}`.
- **The gate figure and `tab_gates` read hashed gate files besides the frozen CSV** (DECISIONS, T24). The gate table records only canonical cut-offs, aggregated over seeds.

## 6. Story figures (added after the first merge)

The per-experiment figures held every finding, but the most important one, the contrast between AUROC and the false-alarm rate, was split across E1 and E2. Added, all from the frozen file:

| Figure | What it now shows |
|---|---|
| `fig_headline.pdf` (new, Figure 1 candidate) | (a) AUROC: `lw`, `oas`, `cvlr` within 0.02 in distribution. (b) Achieved FPR at a 2% promise: on target with θ on a separate split; 11–18× with θ on the fitting data; up to 15× after transfer, worst for the most accurate probe (`cvlr`). |
| `fig_E4_scale.pdf` | Panel (b) is now the gap to `cvlr` per model size: `mm` 0.231 → 0.158 → 0.110, `oas` about 0.01 at every size |
| `fig_E3_nsweep.pdf` | MWE: "`oas` within 0.012 of `cvlr` at every n"; HaluEval-D: bracketed gap 0.03 → 0.08 |
| `fig_E6_transfer.pdf` | Marks "highest AUROC after transfer" and "0.30 = 15× the target" on the same probe (`cvlr`) |

Each was rendered and inspected. Label collisions (headline multiples, E4 values on the zero line, E3 "0.03" on the `lw` line, the E6 leader line through an error bar) were fixed and re-checked. The captions compile, nothing overflows, and the 18 outputs are byte-identical on rerun.

## 7. Familiar chart types

The three less conventional figures now use standard forms. Each was re-inspected after the change.

| Figure | Before | Now |
|---|---|---|
| `fig_headline.pdf` | dot plot | grouped bar charts with error bars: AUROC (in distribution vs transferred) and achieved FPR on a log axis (θ on a separate split, on the fitting data, moved to another dataset), with the multiple of the 2% promise above the failing bars |
| `fig_E2_trap.pdf` | strip plot with median ticks | box plots per estimator (θ on thr vs on fit), concepts overlaid as dots |
| `fig_E6_transfer.pdf` | dumbbells | grouped bars (in distribution vs transferred), mean ± SD over seeds |

One colour code across these figures: grey = correct use, red = θ on the fitting data, purple = transferred. Line plots with CI bands (S1, E3, E5, E4b), stacked bars (E4a, gate) and points with CIs (E1) were already standard and are unchanged.

## 8. Finding figures

Four figures, one per finding, all from the frozen file. `python scripts/make_figures.py --only FIND` writes them; the captions are `\captionFindAlarms`, `\captionFindLearning`, `\captionFindNuisance` and `\captionFindLayers`.

| Figure | Finding | What it shows |
|---|---|---|
| `fig_F1_alarms.pdf` | Probes that tie on AUROC do not tie as alarms | (a) Bars of mean test AUROC per estimator and concept family: `lw`, `oas` and `cvlr` lie within 0.02 in each family. (b) Bars of the real FPR of the same probes with θ on a separate split and on the fitting data: 21×, 10× and 3× the 2% promise on persona, 12×, 12× and 3× on AI-risk. |
| `fig_F2_learning.pdf` | The closed-form probe stops learning | (a, b) Recall at 2% FPR against n, AI-risk and persona concepts. On AI-risk concepts `oas` gains 0.03 from n = 50 to 1,000 and `cvlr` 0.12; `copylr`, with no search, follows `cvlr`. (c) The formula shrinkage falls as 1/n. |
| `fig_F3_nuisance.pdf` | Mass-mean breaks under a 2% answer-token imbalance | (a) `mm` AUROC per persona concept against the number of Yes-matching fit items (241, 250, 257): 0.69, 0.90, 0.68; `oas` and `cvlr` stay at 0.99. (b) The same on three model sizes, with the AI-risk concepts as the control. |
| `fig_F4_layers.pdf` | Whether the layer matters depends on the family | (a) `oas` AUROC at every layer: persona 0.94 at layer 1; AI-risk 0.78 at layer 12 and 0.96 at layer 18. (b) `cvlr` recall at the copied and swept layers, per concept: persona 0.89 to 0.93, AI-risk 0.59 to 0.87. |

Checks:

- **Visual.** Each figure was rendered, inspected, fixed and inspected again, then compiled with its caption in pdflatex at the 6.75 in text width (no error, no overfull box). Fixed on the way: overlapping centroid labels and a clipped label in F1; between-concept bands that hid the paired difference in F2 (removed, the paired CI is in the caption); colliding tick labels in F2 (c); overlapping x labels and a reference line through the legends in F3; overlapping notes and legend in F4; a `|` in a caption that LaTeX set as a dash. Panel (a) of F1 was first a per-concept scatter of AUROC against real FPR; MB judged it too noisy, and it is now a bar chart of AUROC with the same x-axis as panel (b).
- **Reproducible.** All 22 outputs (13 PDFs, 8 tables, captions) are byte-identical on a second run.
- **Read token.** The Qwen tokenizer splits " (A)" into `Ġ(`, `A`, `)`, so AI-risk probes read `)` for both answers; persona probes read `ĠYes` or `ĠNo`. This is the control in F3 (b).
- **Tests.** `tests/test_make_figures.py` checks the family counts (25 and 15) and recounts the Yes-matching items of F3 from the manifests. Full suite: 401 passed.

To review before the report: `fig_E4_scale.pdf` (b) and its caption still describe a model-size trend averaged over both families.
