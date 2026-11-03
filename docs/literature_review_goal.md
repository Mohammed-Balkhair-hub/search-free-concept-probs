# Literature review against the project goal

**Goal (IMPLEMENTATION_PLAN §1).** Build a probe (a direction β and a threshold θ) that is **as cheap to build as a copied one** and **more trustworthy than a tuned one**. That means:
- every constant is measured from the data or fixed once and stated;
- there is no per-concept search;
- validity gates can reject a probe or a dataset.

**Hypotheses.**
- H1: the estimator, not the layer, explains most of the weak-to-strong gap.
- H2: closed-form regularisation matches CV logistic regression without search.
- H3: thresholds set on the fitting data, and copied constants, cause damage that standard reporting hides.

Sources and verification flags are in `docs/literature_review.md`; reference numbers below point to its list.

## 1. Where we are (results so far, `qwen1.5b`)

| | Result | Verdict |
|---|---|---|
| H1 | η²: estimator 0.525, layer 0.054. The estimator alone closes 91% of the gap (E1). | **Supported.** Only layers 16 and 18 were compared. |
| H2, persona (40 MWE concepts) | `oas` within 0.012 of `cvlr` at every n; a statistical match at n = 50 (E3) | **Supported** |
| H2, hallucination (`tqa`, `halud`) | `oas` 0.03–0.08 behind; on `halud` the gap grows with n. At FPR 0.02, `halud` recall is 0.19 for `oas` and 0.54 for `cvlr`. | **Not supported.** One concept each, not tested. |
| H3, threshold on the fitting data | Achieved-FPR inflation ×8–13 for `lw`/`oas`, ×2 for `cvlr` (E2) | **Supported** |
| H3, copied constants | Copied layer: −0.025 (`cvlr`) to −0.11 (`mm`) AUROC (E1). Copied λ: −0.031 at n = 50, −0.007 at n = 1,000 (`mwe`), 0 on `tqa` (E3). | **Supported for the layer.** The copied λ is a cheap shortcut. |
| Trust machinery | θ set on a separate split; achieved FPR 0.024–0.028 for a 0.02 target, at every n. Gates reject mostly `mm`. | Works, with a small overshoot |

**Bottom line:** the method meets the goal for concepts expressed in the input (persona). It does not meet it for hallucination, where tuned LR is clearly better.

## 2. Did other work do better?

**Accuracy: no one beats us under the same no-search constraint.** Where tuned LR wins, it wins in our own baseline too.

| Work | Setting | Their numbers | Compared with us |
|---|---|---|---|
| Lee, Seo & Lim 2026, arXiv 2608.28930 [1] (closest) | 3 hallucination datasets, 7B models, fixed C = 0.001 | LW-LDA 0.920, L2-LR 0.952, 1-D mean shift 0.834 | Same pattern as our hallucination side (closed form trails by ~0.03). Their absolute AUROC is higher because the models are 7B, not 1.5B, and the HaluEval subset differs, so the levels are not comparable. They have no persona concepts, no n sweep, no FPR, no calibration and no cost of fixing C. |
| Apollo deception probes [4] | LR with λ = 10 copied as "a compromise"; θ at 1% FPR on control data | AUROC 0.96–0.999; LR > DiM and LDA | Same threshold design as ours. They do not report achieved FPR or the cost of copying λ. |
| AxBench [6], RepBench [2] | Concept detection, many concepts | DiffMean ≈ probe (0.942 vs 0.940); diff-mean 0.778 ≥ LR 0.769 | Easier or averaged concepts. Our `mm` is far worse than `oas` and `cvlr`, but our whitened closed form (`oas`) is the fair comparison. |
| Kantamneni et al. [5] | 113 datasets, n = 2–1,024, LR tuned on a grid | Tuned LR as the strong baseline | No closed form and no cost of search. Tuning is the thing we remove. |
| RAPTOR [3] | Ridge LR tuned on validation data | — | Uses search; no closed-form baseline. |
| Marks & Tegmark [8]; Ng & Jordan [21] | Theory: LDA = LR under Gaussian data; generative probes converge fast but plateau lower | — | Explains our result: parity at small n on persona, and LR pulling ahead as n grows on hallucination. |

**Trustworthiness: we report more than anyone else.**
- No prior probe paper reports achieved FPR against its target, calibration compared across estimators, or a gate that can reject a probe.
- Others either sweep the constants (RAPTOR, Kantamneni) or copy them without measuring the cost (Lee: C = 0.001; Apollo: λ = 10; RepBench: C = 0.1).
- Our measured copied-λ cost (≤ 0.031) is the same order as the AutoML benchmark for not tuning glmnet λ, 0.021 AUC (Probst et al. [14]).

## 3. What is new against the goal

1. **H2 depends on concept type.** Closed form is enough for persona concepts but not for hallucination, and on `halud` the gap grows with n. This contradicts Lee et al.'s explanation (covariance estimation), which predicts the gap should shrink with more data.
2. **H3 measured.** Thresholds set on the fitting data inflate FPR in an estimator-dependent way. The copied layer costs AUROC, while the copied λ costs little. No paper quantifies these.
3. **H1 quantified.** Estimator vs layer as a variance decomposition (new, but the layer contrast is narrow).

**Not new:** shrinkage LDA as a probe [1, 8], θ on a held-out split [4], selectivity ≈ AUROC − 0.5 [25].

## 4. Gaps that limit the claim about the goal

- **Hallucination is two single-concept datasets,** so the "fails on hallucination" half has no statistical test.
- **The persona AUROC is ~0.98:** a ceiling that hides gaps between estimators.
- **Our achieved FPR overshoots the 0.02 target by 20–40%.** A Neyman-Pearson order-statistic threshold [49] would make it a guarantee.
- **The calibration trap (E2) needs a Platt or temperature check [56]** to show whether one recalibration parameter removes it.
- **One model.** E4 (T19, model size) and E6 (T21, transfer) in the plan cover this.
