# Midterm report: task report

Owner: SA (drafted with Claude Opus 5.5 in Claude Code). Branch: `report/midterm`, from `main` at `0201170`. Date: 2026-11-03. Due: Thu 2026-11-05, 23:59 AST (HotCRP).

**Deliverables:**
- `report/midterm/main.pdf`: 8 pages. The body ends on page 6, references start on page 7, and the appendix is on page 8.
- `report/midterm/overleaf_source.zip`
- `report/midterm/hotcrp.txt`
- `report/midterm/EVIDENCE.md`
- This file.

## 1. Status matrix summary

The full matrix is in `report/midterm/EVIDENCE.md` §A.

| Item | Status |
|---|---|
| S0 (MWE, both Qwen models, 0.500), S1 layer sweeps (0.5B, 1.5B), estimators, threshold rules | FINAL |
| E1 layer × estimator (960 probes) | FINAL |
| E2 threshold rules and trap | FINAL (`pct` passes; `gauss` misses, module checked) |
| E3 on MWE | FINAL (λ = 30 awaits TA's review) |
| E3 on `tqa` and `halud` | PRELIMINARY (one concept each, no test) |
| Gate table v1, false-rejection study | PRELIMINARY (v2 adds E3's n axis) |
| E4, E5 (beyond S1), E6, causal / Patchscope check | NOT YET RUN |
| Qwen2.5-7B, Llama-3.1-8B extraction (T18) | not started |

No result comes from an unmerged branch.

## 2. Decisions made while writing

1. **Numbers come from committed derived tables, not from run folders.** The E3 run folders are only on MB's machine. `build_numbers.py` parses `results/derived/*.md`, the JSON files and `gate_table_v1.csv`. A few summaries need git-ignored files; they are recomputed when those files are present and cached in `generated/local_summaries.json`:
   - the per-concept `oas` − `cvlr` spread;
   - η² without `mm`;
   - negatives per split;
   - HaluEval-QA answer lengths.
2. **The report figures are redrawn from the derived tables** (`make_figures.py`). They use the same numbers as `analyse_E2.py` and `analyse_E3.py`, but are one-column and grayscale-safe. The draft figures in `report/figures/draft/` are unchanged.
3. **The success criterion is reported exactly as the proposal states it.** It passes on MWE and fails on `tqa` and `halud`, so it **fails overall**. The persona-only pass is labelled a post-hoc narrowing.
4. **A post-hoc check was added and labelled as such:** η² without `mm`. It shows that H1's estimator effect comes from the weak `mm` baseline. Without `mm`, the layer explains 0.067 and the estimator 0.028. This is the most informative H1 result, and the report says so.
5. **Status labels.**
   - FINAL means a canonical run whose acceptance tests pass. Nothing is frozen yet; the freeze is 29 Nov.
   - Gate table v1 is labelled PRELIMINARY, following T16's own note that v2 (T23) adds the n axis.
   - E3 has split labels: MWE FINAL, the single-concept datasets PRELIMINARY.
6. **Rounding:** half up from the stored decimal (0.0255 → 0.026), matching how a reader rounds.
7. **The new template files are in `report/midterm/`** (`main.tex`, `main.bib`, `usenix.sty`). MB's untouched template remains in `report/midterm/midterm-report-template/`.
8. **No proposal LaTeX source or `.bib` is in the repo.** The bibliography was rebuilt from the proposal's reference list and `docs/literature_review.md`. Every entry was checked against the paper (arXiv, PMLR or ACL Anthology). The pipeline figure was redrawn in TikZ.

## 3. Discrepancies between the proposal, the plan and the repo

| Proposal | Repo / plan | Where reported |
|---|---|---|
| TinyLlama, Qwen2.5-1.5B (fp16), Qwen2.5-7B (4-bit) | TinyLlama for development only; Qwen2.5-0.5B added; 7B bf16 with CPU offload (not started); Llama-3.1-8B added for E5 | Changes |
| MWE "40 × 1,000 pairs" | 46 files: 40 result concepts + 6 held-out. 45,400 items. 3 files are undersized (468, 998, 934). | Changes |
| TruthfulQA fit split | 818 rows (409 items). The "816" in the older plan copy in Downloads is wrong. | Changes, E3 |
| "about 4 GB per model" | `qwen1.5b`: 11.9 GB for the four full caches (13.7 GB with prompt-only). 7B MWE estimated at 18.9 GB. | Changes (feedback 5) |
| "3 to 10 seeds" | 3 everywhere; 10 planned for E6 | Changes |
| Week 9: MB runs E2 | SA ran E2 (T15) | Group members |
| Week 10: "E3 on MWE" | E3 on all three datasets in week 10; the T18 start slipped | Status |
| 2 Nov check-in presentation | cancelled by the course | Changes |
| Ibex fp16 for 7B (feedback) | no Ibex use recorded in the repo | Changes, `\confirm` |
| Causal / Patchscope check (feedback) | no code in the repo | Changes, Evaluation §6.5 |
| HaluEval-D surface artifact | trailing-whitespace artifact found by inspection (T12); the gate only warned | Motivation, Gates, Discussion |

## 4. `\confirm` items (3 left), by teammate

Resolved by SA on 2026-11-03:
- **No H1 prediction was recorded.** The report says so.
- **GPU time is taken from the task reports:** about 26 min of logged extraction, with a few small runs untimed.
- **No 7B run, and Ibex not used.**
- **All three members used Claude Opus 5.5.**

Still open:
- **All three members:** agreement with the contributions list.
- **All three members:** each member's review of the final text.
- **The team:** the owner of the causal pilot (steering with `oas` directions), and whether the team commits to it.

The `\confirm` macro prints in red. Remove each one once it is answered.

## 5. Review findings and how each was resolved

### Subagent A, auditor

- No macro value was wrong.
- 15 of 15 independently recomputed numbers matched: E1 cells, η², seed SDs, layer medians, the shuffled range, the per-concept spread, the E2 FPRs and recall, misses per concept, the minimum negatives, the known-good study, surface medians and signal rejections.

| Finding | Resolution |
|---|---|
| "Over the full sweep … all false" is true only at the canonical cut-offs | fixed |
| Lee et al.: C = 0.001 was the best of their sweep, not fixed in advance; the models are 7–8B | fixed |
| Ng & Jordan "consistent with E3": `oas` never wins at small n on hallucination | fixed: only the second half is consistent |
| `cvlr` "no slower at n ≤ 100" holds only on MWE | fixed |
| Mean FPR lower bound 0.025 should round to 0.026 | fixed by half-up rounding |
| A second short MWE thr split (187) was missing | fixed |
| 11.9 GB excludes the prompt-only caches; the 7B estimate should use 90,800 rows (18.9 GB); S1 time per model | fixed |
| E3 status labels were inconsistent | fixed (split label) |
| Bib oddities (LatentQA year 2026, Qwen 2024, Namjoo initials) | kept: LatentQA appeared at ICLR 2026, the Qwen2.5 report is arXiv Dec 2024, and the Namjoo authors are as in the proposal |

### Subagent B, skeptical reviewer

Accepted:
- **1.** The criterion was split post hoc. It is now reported as failing overall, and the persona pass is labelled a post-hoc narrowing.
- **2.** "200 valid probes" is relabelled "200 gate evaluations on 10 probes". The report states that the Wilson interval overstates precision, that the study covers only `oas` at n = 1,000 with seed 11, and that the known-good concepts were selected on test AUROC under the plan's pre-set rule.
- **3.** Feedback 3 is now marked "partly done". The signal and surface gates have no known-good study.
- **4.** The abstract is qualified ("two nearby layers … only because the cheapest formula is weak"). η² without `mm` was added, the copied layer is attributed to the preliminary study, and the 10 comparisons are named.
- **6.** "Honest operating points" is softened to "near, but slightly above, its target".
- **7.** The whitespace fix's look at test AUROC is disclosed as Limitation (9).
- **11.** Time estimates were added for E4 7B (using the T05 fit-time ratio), the E5 model axis, E6 and gate v2, plus slides and dry run, final edits, and the E6 drop rule.
- **12.** The Namjoo-versus-us sentence was added, and the contamination text was reworded as untested.

Rejected or deferred, with reasons:
- **2 and 3 (rerun the study across n and estimators; synthetic planted artifacts):** these are new experiments. Rule 2 forbids new runs for this report. Both are scheduled in gate table v2 (week of 16 Nov) and disclosed.
- **5 (TOST / DeLong):**
  - The match rule is the pre-stated Section 3.8 rule (Rule 3: do not move targets). Its weakness is disclosed as Limitation (8).
  - The bf16-noise point is not added. Both estimators are fitted on the same cache, so extraction noise is shared between the members of each paired difference.
- **8 (per-layer recall curve now):** this is a new analysis over all layers of the result concepts. It is not run for this report and is folded into E5.
- **9 (make Ibex primary):** this is a team decision, kept as `\confirm`.
- **10 (remove the `[confirm]` items):** these are required by the report instructions, so they stay until teammates answer.
- **12 (put 12.8× in the abstract):** the abstract is at its 180-word limit.

### Subagent C, outside reader

- **First test:** the verdict was "yes". The reader explained what a probe is, who uses it and what goes wrong. They flagged "settings", "direction estimator", the unexplained gates and the "help guard" wording.
- **Fixes:** the abstract now names the settings (layer, computation, alarm threshold), says "formula" instead of "direction estimator", describes what each check rejects, and matches the Gemini claim to the source.
- **Retest:** a fresh subagent, below.

**Retest (fresh subagent), verdict "yes".** The reader correctly restated what a probe is, who uses it (a first filter before an expensive judge, Gemini) and what goes wrong (copied or trial-and-error settings, no rejection rule, shortcuts, missed false-alarm rate).

- **"Layer" was the one blocking term.** The abstract now says "processing stage", and the Introduction says "stage by stage (its layers)".
- **Left as detail:** AUROC scale, "persona traits", "tuned classifier". There is no room within 180 words, and the Introduction defines them later.

## 6. Weaknesses a grader could still attack

1. **One model (1.5B).** H1 rests on two nearby layers, and its estimator effect comes from `mm`.
2. **The hallucination conclusions rest on one concept per dataset**, with no test.
3. **Gate sensitivity is shown on one planted dataset (HaluEval-QA).** The surface gate missed the whitespace artifact. The false-rejection study covers one gate, one estimator and one n, and its known-good set was chosen on test AUROC.
4. **The "match" rule is not an equivalence test.**
5. **The achieved FPR is systematically above target** (mean 0.026–0.028 for 0.02), and 12–16 of 40 concepts fall outside ±0.01.
6. **No causal or semantic check.** Feedback 4 is not done.
7. **7B extraction has not started**, Ibex is unconfirmed, and E4–E6 are not run.
8. **Three `\confirm` items remain** in red.
9. **The whitespace fix used a test-split AUROC in its diagnosis.**

## 7. Rebuild commands

```bash
cd report/midterm
./build.sh            # build_numbers.py, make_figures.py, then pdflatex, bibtex, pdflatex, pdflatex from a clean state
pdffonts main.pdf     # every font embedded
```

LaTeX on this Mac is BasicTeX 2026, with these packages added in user mode (`tlmgr --usermode install`): `breakurl`, `multirow`, `siunitx`, `enumitem`, `courier`, `helvetic`, `times`, `zapfchan`, `symbol`.

For Overleaf, upload `overleaf_source.zip`. It contains `main.tex`, `main.bib`, `usenix.sty`, `generated/numbers.tex` and `figures/*.pdf`. Compile with pdfLaTeX.
