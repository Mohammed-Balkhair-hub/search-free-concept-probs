# Literature review against the project goal

**Goal (IMPLEMENTATION_PLAN §1).** Build a probe (a direction β and a threshold θ) that is **as cheap to build as a copied one** and **more trustworthy than a tuned one**. That means:
- every constant is measured from the data or fixed once and stated;
- there is no per-concept search;
- validity gates can reject a probe or a dataset.

**Hypotheses.**
- H1: the estimator, not the layer, explains most of the weak-to-strong gap.
- H2: closed-form regularisation matches CV logistic regression without search.
- H3: thresholds set on the fitting data, and copied constants, cause damage that standard reporting hides.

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
| Lee, Seo & Lim 2026 [1] (closest) | 3 hallucination datasets, 7B models, fixed C = 0.001 | LW-LDA 0.920, L2-LR 0.952, 1-D mean shift 0.834 | Same pattern as our hallucination side (closed form trails by ~0.03). Their absolute AUROC is higher because the models are 7B, not 1.5B, and the HaluEval subset differs, so the levels are not comparable. They have no persona concepts, no n sweep, no FPR, no calibration and no cost of fixing C. |
| Apollo deception probes [4] | LR with λ = 10 copied as "a compromise"; θ at 1% FPR on control data | AUROC 0.96–0.999; LR > DiM and LDA | Same threshold design as ours. They do not report achieved FPR or the cost of copying λ. |
| AxBench [6], RepBench [2] | Concept detection, many concepts | DiffMean ≈ probe (0.942 vs 0.940); diff-mean 0.778 ≥ LR 0.769 | Easier or averaged concepts. Our `mm` is far worse than `oas` and `cvlr` (as in [1, 10]), but our whitened closed form (`oas`) is the fair comparison. |
| Kantamneni et al. [5] | 113 datasets, n = 2–1,024, LR tuned on a grid | Tuned LR as the strong baseline | No closed form and no cost of search. Tuning is the thing we remove. |
| RAPTOR [3] | Ridge LR tuned on validation data | — | Uses search; no closed-form baseline. |
| Marks & Tegmark [8]; Ng & Jordan [15]; Bickel & Levina [16] | Theory: LDA = LR under Gaussian data; generative classifiers converge fast but plateau lower; plain Fisher LDA fails when p ≫ n | — | Explains our result: parity at small n on persona, and LR pulling ahead as n grows on hallucination. |

**Trustworthiness: we report more than anyone else.**
- No prior probe paper reports achieved FPR against its target, how much a threshold set on the fitting data inflates FPR for each estimator (our E2), or a gate that can reject a probe. The monitoring papers [4, 21, 22, 25–27] report AUROC or recall at a threshold and stop there.
- Others either sweep the constants [3, 5] or copy them without measuring the cost (Lee: C = 0.001 [1]; Apollo: λ = 10 [4]; RepBench: C = 0.1 [2]).
- Our measured copied-λ cost (≤ 0.031) is the same order as the AutoML benchmark for not tuning glmnet λ, 0.021 AUC [12].

## 3. What is new against the goal

1. **H2 depends on concept type.** Closed form is enough for persona concepts but not for hallucination, and on `halud` the gap grows with n. This contradicts Lee et al.'s explanation (covariance estimation) [1], which predicts the gap should shrink with more data.
2. **H3 measured.** Thresholds set on the fitting data inflate FPR in an estimator-dependent way. The copied layer costs AUROC, while the copied λ costs little. No paper quantifies these.
3. **H1 quantified.** Estimator vs layer as a variance decomposition. This is new, but the layer contrast is narrow; mid-depth layers are known to be similar [18], and Gemini/OpenAI give only informal comparisons [21, 22].

**Not new:** shrinkage LDA as a probe [1, 8], θ on a held-out split [4], selectivity ≈ AUROC − 0.5 [17].

## 4. Gaps that limit the claim about the goal

- **Hallucination is two single-concept datasets,** so the "fails on hallucination" half has no statistical test. HaluEval and TruthfulQA also have length shortcuts [19], and hallucination probes transfer poorly [20, 30].
- **The persona AUROC is ~0.98:** a ceiling that hides gaps between estimators.
- **Our achieved FPR overshoots the 0.02 target by 20–40%.** A Neyman-Pearson order-statistic threshold [23] would make it a guarantee.
- **E2 is about thresholds, not probability calibration:** the ×8–13 is achieved-FPR inflation when θ is set on the fitting data. The plan's fix (θ on the separate `thr` split, plus the `platt` rule [24]) is already in place; no extra recalibration study is needed.
- **One model.** E4 (T19, model size) and E6 (T21, transfer) in the plan cover this.

## References (30 most related)

**Closest work: closed form vs tuned probes**
1. Lee, Seo & Lim, "The Hallucination Signal Is a Mean Shift: Why Simple Probes Suffice", EMNLP 2026. https://arxiv.org/abs/2608.28930
2. Li, Bai, Liu & Zhang, "RepBench", 2026. https://arxiv.org/html/2607.28008v1
3. Gao et al., "RAPTOR: Ridge-Adaptive Logistic Probes", 2026. https://arxiv.org/abs/2602.00158
4. Goldowsky-Dill et al. (Apollo), "Detecting Strategic Deception Using Linear Probes", ICML 2025. https://arxiv.org/abs/2502.03407
5. Kantamneni, Engels, Rajamanoharan, Tegmark & Nanda, "Are Sparse Autoencoders Useful? A Case Study in Sparse Probing", 2025. https://arxiv.org/abs/2502.16681
6. Wu et al., "AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders", ICML 2025. https://arxiv.org/abs/2501.17148
7. Im & Li, "A Unified Understanding and Evaluation of Steering Methods", 2025. https://arxiv.org/abs/2502.02716
8. Marks & Tegmark, "The Geometry of Truth", COLM 2024. https://arxiv.org/abs/2310.06824
9. Li et al., "Inference-Time Intervention: Eliciting Truthful Answers from a Language Model", NeurIPS 2023. https://arxiv.org/abs/2306.03341
10. Tigges et al., "Linear Representations of Sentiment in Large Language Models", 2023. https://arxiv.org/abs/2310.15154
11. Park, Choe & Veitch, "The Linear Representation Hypothesis and the Geometry of Large Language Models", ICML 2024. https://arxiv.org/abs/2311.03658

**Cost of not tuning; shrinkage and theory**
12. Probst, Boulesteix & Bischl, "Tunability: Importance of Hyperparameters of Machine Learning Algorithms", JMLR 2019. https://jmlr.org/papers/v20/18-444.html
13. Ledoit & Wolf, "A well-conditioned estimator for large-dimensional covariance matrices", JMVA 2004. https://doi.org/10.1016/S0047-259X(03)00096-4
14. Chen, Wiesel, Eldar & Hero, "Shrinkage Algorithms for MMSE Covariance Estimation" (OAS), IEEE TSP 2010. https://arxiv.org/abs/0907.4698
15. Ng & Jordan, "On Discriminative vs. Generative Classifiers", NeurIPS 2001. https://papers.nips.cc/paper/2020-on-discriminative-vs-generative-classifiers-a-comparison-of-logistic-regression-and-naive-bayes
16. Bickel & Levina, "Some theory for Fisher's linear discriminant function, 'naive Bayes', and some alternatives when there are many more variables than observations", Bernoulli 2004. https://doi.org/10.3150/bj/1106314847

**Probing method, layers and dataset confounds**
17. Hewitt & Liang, "Designing and Interpreting Probes with Control Tasks", EMNLP 2019. https://aclanthology.org/D19-1275/
18. Skean et al., "Layer by Layer: Uncovering Hidden Representations in Language Models", ICML 2025. https://arxiv.org/abs/2502.02013
19. Turner & Kurzeja, "Gaming TruthfulQA" (length shortcuts in TruthfulQA and HaluEval), 2025. https://turntrout.pages.dev/original-truthfulqa-weaknesses
20. Dubanowska et al., "Representation-based Broad Hallucination Detectors Fail to Generalize Out of Distribution", Findings of EMNLP 2025. https://arxiv.org/abs/2509.19372

**Probes as monitors: thresholds, FPR, calibration, cost**
21. Kramár et al., "Building Production-Ready Probes for Gemini", 2026. https://arxiv.org/abs/2601.11516
22. Makelov et al., "Training activation classifiers for safety and alignment", OpenAI Alignment blog, 2026. https://alignment.openai.com/training-activation-classifiers
23. Tong, Feng & Li, "Neyman-Pearson classification algorithms and NP receiver operating characteristics", Science Advances 2018. https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623
24. Platt, "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods", Advances in Large Margin Classifiers, 1999. https://www.researchgate.net/publication/2594015
25. McKenzie et al., "Detecting High-Stakes Interactions with Activation Probes", 2025. https://arxiv.org/abs/2506.10805
26. Anthropic, "Simple probes can catch sleeper agents", 2024. https://www.anthropic.com/research/probes-catch-sleeper-agents
27. Anthropic, "Cost-effective constitutional classifiers via representation re-use", 2025. https://alignment.anthropic.com/2025/cheap-monitors/

**Our datasets and concept types**
28. Perez et al., "Discovering Language Model Behaviors with Model-Written Evaluations" (MWE), 2022. https://arxiv.org/abs/2212.09251
29. Rimsky et al., "Steering Llama 2 via Contrastive Activation Addition" (uses MWE), ACL 2024. https://arxiv.org/abs/2312.06681
30. Orgad et al., "LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations", ICLR 2025. https://arxiv.org/abs/2410.02707

*Check before quoting in the paper:* Lee et al.'s C = 0.001, and whether their 25-model sweep includes Qwen2.5-1.5B [1]; Apollo's per-method numbers in Appendix D.1 [4].
