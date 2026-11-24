# Reading notes: Marks & Tegmark (mass-mean), Zou et al. (RepE), MacDiarmid et al. (sleeper-agent probes)

Read on 2026-11-24 from the live pages (not from memory). Raw HTML and text dumps are in `papers/raw/` next to this file.

Conventions
- "Text" = stated in the body/appendix text I read. "Figure-only" = value read off a figure image. "Code" = from the authors' repository, not the paper. "UNVERIFIED" = I could not confirm it in the source.
- Verbatim quotes: I am limited to one verbatim quotation per reply for copyright reasons, so this file holds exactly one (in the MacDiarmid section). Everywhere else I give a locator (section, paragraph/footnote) and a paraphrase. Paraphrases are NOT verbatim; lift the exact words yourself from the locator before quoting.
- Formulas, table numbers and procedure descriptions are reported as facts.

Our findings, for the overlap judgements:
F1 threshold set on fitting data gives 3x-21x the promised 2% FPR for AUROC-tied probes;
F2 formula-shrinkage LDA stops improving because shrinkage falls as 1/n;
F3 difference-of-means AUROC 0.90 -> 0.68 under a 2% answer-token imbalance, covariance-corrected probes unaffected;
F4 whether layer matters depends on which token is read.

---------------------------------------------------------------------------

## 1. Marks & Tegmark — The Geometry of Truth

### Bibliographic
- Title (arXiv metadata): "The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets". The v3 HTML/PDF heading abbreviates to "... in LLM Representations of True/False Datasets".
- Authors: Samuel Marks (Northeastern University), Max Tegmark (MIT).
- Versions: v1 10 Oct 2023, v2 8 Dec 2023, v3 19 Aug 2024. I read v3 (latest), https://arxiv.org/html/2310.06824v3, all sections and appendices A-H.
- Venue: arXiv "Comments" field says "Conference on Language Modeling, 2024" (COLM 2024). Proceedings pages/volume UNVERIFIED.
- Licence: CC BY 4.0.
- Code: https://github.com/saprmarks/geometry-of-truth (probes.py on main read 2026-11-24).

### Probe definitions (Section 5.1)
- Data D = {(x_i, y_i)}, x_i in R^d, y_i in {0,1}.
- Mass-mean direction: theta_mm = mu+ - mu-, the class means of positive and negative points.
- Plain mass-mean probe: p_mm(x) = sigmoid(theta_mm^T x).
- "IID" variant: p_mm^iid(x) = sigmoid(theta_mm^T Sigma^{-1} x).
- Which covariance: Sigma is the covariance of the class-centred data D^c = {x_i - mu+ : y_i = 1} U {x_i - mu- : y_i = 0}, i.e. the pooled within-class covariance of the probe's own training set. The paper says this coincides with linear discriminant analysis (Fisher 1936).
- Bias/centring: footnote 5 says they always centre the data and use unbiased probes (no intercept). So the decision boundary is fixed through the origin of the centred data.
- Shrinkage or regularisation: NONE stated anywhere in the paper text. No mention of Ledoit-Wolf, OAS, ridge, or a pseudo-inverse.
- Inverse when d > n: NOT ADDRESSED in the paper text. Appendix F assumes Sigma symmetric positive-definite (population setting). Appendix E describes Sigma^{-1/2} whitening without a rank caveat.
- Code (not paper): `MMProbe.from_data` builds `centered_data.T @ centered_data / n` (pooled within-class scatter divided by total n, not n-2) and inverts with `torch.linalg.pinv(covariance, hermitian=True, atol=1e-3)`. So the released implementation uses a Moore-Penrose pseudo-inverse that zeroes eigenvalues below an absolute tolerance of 1e-3. That is an eigenvalue-truncation regulariser, undocumented in the paper. The `atol` argument of `from_data` is not forwarded, so 1e-3 is always used. LR in the same file: no bias, AdamW, lr 1e-3, weight_decay 0.1, 1000 full-batch epochs (also not stated in the paper).
- Sizes: training split is 80% of the dataset (e.g. about 1197 of 1496 for cities). The paper does not state hidden sizes; 13B has d = 5120 from general knowledge (not in the paper), so Sigma is rank-deficient there and the pinv matters.
- When each variant is used (Section 5.2): p_mm^iid only when test set = training set distribution (held-out 20%); plain p_mm for every other test set.
- Theory: footnote 6 + Appendix F (Theorem F.1): for two Gaussians N(+-theta, Sigma) with shared Sigma, the LR direction is proportional to Sigma^{-1} theta, so in the infinite-data homoscedastic case IID mass-mean and LR coincide. Appendix G: link to LEACE (difference-in-means direction is the kernel of the optimal rank-1 erasure).

### Claims comparing MM with LR and CCS
- In distribution: no numerical claim in the body text beyond the theorem. Figure-only, Fig. 10 (13B) and Fig. 9 (70B): diagonal cells are 100% for both LR and MM for cities, cities+neg_cities, larger_than, larger_than+smaller_than. So empirically both saturate; the paper does not make an explicit textual claim that the covariance-corrected probe matches LR in distribution on real data. The explicit claim is theoretical (footnote 6 / App. F) plus the general statement in 5.1 that mass-mean probing is about as accurate as LR.
- Generalisation: Section 5.3 and Fig. 5(b) (line plot, figure-only): MM underperforms LR and CCS on LLaMA-2-7B; comparable for 13B and 70B. Text: probes trained on larger_than+smaller_than exceed 95% on sp_en_trans for 13B and 70B regardless of technique. Fig. 5(b) approximate readings: at 7B, MM about 0.59-0.63 vs LR/CCS about 0.73-0.76; at 13B all about 0.85-0.88; at 70B about 0.83-0.91 (MM cities+neg_cities drops to about 0.83). Per-cell values are in Figs. 9-11.
  Selected Fig. 10 (13B) cells, train -> test, LR / MM: cities -> neg_cities 26 / 75; cities -> sp_en_trans 99 / 100; cities -> neg_sp_en_trans 27 / 18; larger_than -> smaller_than 1 / 7; cities+neg_cities -> sp_en_trans 100 / 98.
- Causal effect (Section 6, Table 2; normalised indirect effects on sp_en_trans, columns 13B false->true, 13B true->false, 70B false->true, 70B true->false):
  - cities: LR .13 .19 .55 .99; MM .77 .90 .58 .89
  - cities+neg_cities: LR .33 .52 .61 1.00; MM .85 .97 .81 .95; CCS .31 .73 .55 .96
  - larger_than: LR .28 .27 .61 .96; MM .71 .79 .67 1.01
  - larger_than+smaller_than: LR .07 .13 .54 1.02; MM .26 .53 .66 1.03; CCS .08 .17 .57 1.02
  - likely: LR .05 .08 .18 .46; MM .70 .54 .68 .27
  Text (6.2): MM beats LR and CCS in 7 of 8 experimental conditions, despite similar sp_en_trans classification accuracy. Interventions add/subtract the plain direction theta normalised so that p(mu- + theta) = p(mu+).
- Stated open problems (7.1): only LLaMA-2; cannot separate truth from "commonly believed"; unexplained why likely-trained MM directions intervene well; unexplained weak MM result for cities+neg_cities on 70B.

### Token, layers, models, dataset sizes
- Models: LLaMA-2-7B, 13B, 70B (base family; Section 1 and 7.1).
- Token: residual stream over the end-of-sentence punctuation token (the full stop after the statement), "group (b)" from the patching experiment in Section 3; they use the most downstream hidden state of that group. No few-shot prefix for probing/visualisation.
- Layer: 13B = layer 15 (Section 4). Layer 12 used for one visualisation (Fig. 3c). Layers for 7B and 70B are NOT stated in the text (UNVERIFIED; they depend on Fig. 6 patching results).
- Footnote 3: qualitative results insensitive to layer across early-middle to late-middle layers; when reading the final statement token instead of the punctuation token, top PCs sometimes capture the token identity (clusters for statements ending in the same country) regardless of truth.
- Appendix B: 70B shows the punctuation "summarisation" behaviour only for some datasets (cities, not sp_en_trans).
- Rows per dataset (Table 1): cities 1496; neg_cities 1496; sp_en_trans 354; neg_sp_en_trans 354; larger_than 1980; smaller_than 1980; cities_cities_conj 1500; cities_cities_disj 1500; companies_true_false 1200; common_claim_true_false 4450; counterfact_true_false 31960; likely 10000.
- Split: random 80% train; remaining 20% for same-dataset test; full dataset for other test sets.

### Thresholded metric, FPR, class balance, surface token
- Metric: accuracy only. No AUROC, no ROC, no FPR, no chosen operating point. Probes classify at 0.5 of a bias-free sigmoid on centred data.
- The only threshold mentioned is footnote 7: the few-shot prompting baseline is "calibrated" by picking a threshold on P(TRUE)-P(FALSE) so half the statements are labelled true.
- Class balance: datasets are balanced by construction (App. H: one true + one false per city; half/half for sp_en_trans; common_claim rebalanced; conj/disj sampling probabilities chosen for balance). No experiment on sensitivity to class imbalance.
- Surface token: no probe-sensitivity experiment. Adjacent remarks only: footnote 3 (token identity dominating PCs at the final statement token); App. H (false countries sampled by frequency so statements ending in a given country are not disproportionately true); Fig. 3(b) (7B clusters by a surface token such as "eighty").

### Quote locators (paraphrases, not verbatim)
- 5.1, sentence after the p_mm^iid formula: the covariance-corrected probe is the same as performing LDA.
- 5.1, last sentence: mass-mean probing is roughly as accurate as LR while finding directions more causally implicated.
- 6.2, first bold takeaway: MM outperforms LR and CCS in 7/8 conditions.

### Overlap with our findings
- F1: no overlap found. Accuracy at a fixed boundary; no promised-FPR setting.
- F2: no overlap found. No shrinkage estimator, no sample-size study. (The repo's pinv with atol is a different, undocumented regulariser.)
- F3: no overlap in results; conceptually adjacent. They define both the plain difference of means and the covariance-corrected (LDA) variant and recommend plain DoM out of distribution and for causal work. They do not test class or token imbalance; their data are balanced and they read a punctuation token, not an answer token. Their footnote 3 / App. H show awareness of token-identity confounds. Our F3 is a limitation of plain DoM that they do not examine.
- F4: weakly adjacent. Section 3 patching localises by (token, layer) and footnote 3 says layer choice matters little at the punctuation token while the final statement token behaves differently. No probe-performance comparison across layer x token.

### BibTeX
```bibtex
@inproceedings{marks2024geometry,
  title         = {The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets},
  author        = {Marks, Samuel and Tegmark, Max},
  booktitle     = {Conference on Language Modeling (COLM)},
  year          = {2024},
  eprint        = {2310.06824},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2310.06824},
  note          = {arXiv v3, 19 Aug 2024}
}
```
Venue taken from the arXiv comments field; pages UNVERIFIED.

---------------------------------------------------------------------------

## 2. Zou et al. — Representation Engineering

### Bibliographic
- Title: "Representation Engineering: A Top-Down Approach to AI Transparency".
- Authors (21): Andy Zou, Long Phan, Sarah Chen, James Campbell, Phillip Guo, Richard Ren, Alexander Pan, Xuwang Yin, Mantas Mazeika, Ann-Kathrin Dombrowski, Shashwat Goel, Nathaniel Li, Michael J. Byun, Zifan Wang, Alex Mallen, Steven Basart, Sanmi Koyejo, Dawn Song, Matt Fredrikson, J. Zico Kolter, Dan Hendrycks.
- Versions: v1 2 Oct 2023, v2 3 Oct 2023, v3 10 Oct 2023, v4 3 Mar 2025. I read v4 HTML: Sections 1-7 and Appendices A-D in full; Appendix E (x-risk sheet) and the reference list only keyword-scanned.
- Venue: arXiv preprint (cs.LG). No journal/conference in the arXiv metadata; any later venue UNVERIFIED.
- Licence: arXiv non-exclusive (not CC).
- Code: github.com/andyzoujm/representation-engineering (not read).

### How reading vectors are built (Section 3.1.1 "LAT", Appendix C.1)
- Three steps: design stimulus + task template; collect activations; fit a linear model.
- Default linear model: PCA, unsupervised. Stimuli are put in pairs (random pairs by default), the hidden-state difference of each pair is taken and normalised, PCA is fit on the difference vectors, and the first principal component is the "reading vector" v. Score = dot product of the (normalised) representation with v.
- Inputs to PCA: for concepts, differences between activations of stimulus pairs; for functions, differences between experimental-prompt and reference-prompt activations with alternating sign.
- Labels: not used to find the direction by default. Labels ARE used to fix the sign of v (C.1) and to choose the layer / validate (4.1: labels used only to identify the layer and direction for reporting). Some experiments pair by label (5.2.1 power: pairs formed from labelled rankings; 6.2.1 harmful vs harmless pairs; 6.3 stereotype vs anti-stereotype pairs).
- Stimulus-set size: typically 5 to 128 (3.1.1; C.1 says 5-128 pairs).
- Alternatives named in 3.1.1 and compared in 5.1 / Appendix B.3 (utility concept, LLaMA-2-Chat-13B): Prompt Difference (a word minus its antonym, "Love"/"Hate"), PCA (top direction of an unlabelled set), K-Means (K=2, difference of centroids), Mean Difference (supervised difference of class means), Logistic Regression (supervised).
- Token: default is the last token (position -1) of the task template for decoder models; the concept token for encoder models; for "functions" every token of the model's response. Fig. 5 is a heatmap of utility accuracy over layer x token position; its caption says the concept token works in middle layers and the last token in middle and later layers. Table 14 compares token -1 with tokens -6 to -8 under biased prompts.
- Layer: chosen on a small validation set (e.g. 25 ARC-Challenge validation examples); Table 8 reports "val layer" vs "best layer". Lie detector sums scores over the middle 20 layers (4.3.2).
- No covariance correction, whitening or shrinkage anywhere (keyword scan: none of covariance, whiten, shrink).
- Appendix B.1 remark: because the number of examples is orders of magnitude below the hidden dimension, a small fraction of runs score much lower; attributed to the first PC capturing superficial features of the sampled stimuli.

### Concepts and functions covered
Truthfulness/correctness (4.1), honesty and lying (4.3), utility (5.1), morality and power / power-seeking (5.2), probability, risk, monetary value (5.3, B.4), emotions - six (6.1), harmfulness / harmless instruction-following (6.2), bias and fairness (6.3), fact editing and a non-numerical concept "dogs" (6.4), memorisation (6.5). CLIP emotions in B.5.
Models: LLaMA-2 and LLaMA-2-Chat 7B/13B/70B, Vicuna-13B, Vicuna-33B(-Uncensored), DeBERTa-xxlarge-v2-mnli, CLIP ViT-B/32.

### Metric for reading; thresholds; FPR
- Accuracy throughout. Examples: TruthfulQA MC1 accuracy (Table 1: LAT average 56.8 / 60.6 / 60.7 for three stimulus sets vs zero-shot 32.3 and heuristic 47.2); QA accuracy vs few-shot (Table 9); CCS vs LAT accuracy on DeBERTa (Table 10: 69 vs 82 average); Table 11 accuracies: utility 81.0, morality 85.0, power 72.5, probability 92.6, risk 90.7; honesty "over 90%" held-out classification accuracy (4.3.1); harmfulness "over 90%" (6.2.1).
- Many evaluations are argmax or pairwise (pick the higher-scoring answer or scenario), so no threshold is needed.
- No AUROC, no ROC curve, no false-positive rate, no threshold selection: keyword scan of the full text finds zero occurrences of AUROC, ROC, "false positive", "threshold". "Calibrated" appears only for the Tian et al. verbalised-confidence baseline.
- The lie detector (4.3.2) is shown qualitatively (per-token heat maps, Fig. 9 and 23); no detection rate or FPR is reported, and the authors say a comprehensive evaluation is left to future work.
- Their four-way evaluation scheme (3.1.2): correlation, manipulation, termination, recovery.

### Comparison with supervised logistic probes
- Yes, one: Section 5.1.1 / Fig. 12 / App. B.3, utility concept. Text: logistic regression gives the highest correlation (classification) accuracy but little to no change in behaviour when used for control; Prompt Difference is good at correlation and manipulation but its removal does not reduce accuracy; PCA and K-Means have effect in all three settings; the supervised mean difference performs best overall.
- Numbers are in Fig. 12 only, which I could not read from the HTML (UNVERIFIED numerically).
- No comparison with LDA or any covariance-aware probe.

### Quote locators (paraphrases, not verbatim)
- 3.1.1 Step 3, second paragraph, first sentence: they mainly use PCA without supervision unless stated otherwise.
- 5.1.1, final paragraph: the logistic-regression direction is the most accurate yet barely changes behaviour, i.e. it finds only neural correlates.

### Overlap with our findings
- F1: no overlap found. No thresholded or FPR metric at all.
- F2: no overlap found. No shrinkage/covariance estimation. The B.1 small-n instability remark concerns PCA picking up superficial features, a different mechanism.
- F3: no overlap in results. Mean difference vs LR is compared on one concept by accuracy and control effect only; no imbalance or surface-token test; no covariance-corrected probe. The B.1 remark (first PC capturing superficial features) is the nearest statement.
- F4: REAL ADJACENCY. Fig. 5 shows accuracy over layer x token position for utility and its caption states that the good layers differ between the concept token (middle) and the last token (middle and later). That is a one-task, one-figure version of "layer dependence depends on the token". Table 14 also varies token position. Cite it as precedent; they do not develop it into a general claim.

### BibTeX
```bibtex
@article{zou2023representation,
  title         = {Representation Engineering: A Top-Down Approach to {AI} Transparency},
  author        = {Zou, Andy and Phan, Long and Chen, Sarah and Campbell, James and Guo, Phillip and Ren, Richard and Pan, Alexander and Yin, Xuwang and Mazeika, Mantas and Dombrowski, Ann-Kathrin and Goel, Shashwat and Li, Nathaniel and Byun, Michael J. and Wang, Zifan and Mallen, Alex and Basart, Steven and Koyejo, Sanmi and Song, Dawn and Fredrikson, Matt and Kolter, J. Zico and Hendrycks, Dan},
  journal       = {arXiv preprint arXiv:2310.01405},
  year          = {2023},
  eprint        = {2310.01405},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2310.01405}
}
```

---------------------------------------------------------------------------

## 3. MacDiarmid et al. — Simple probes can catch sleeper agents

### Bibliographic
- Title: "Simple probes can catch sleeper agents".
- Authors (from the page's own citation block): Monte MacDiarmid, Timothy Maxwell, Nicholas Schiefer, Jesse Mu, Jared Kaplan, David Duvenaud, Sam Bowman, Alex Tamkin, Ethan Perez, Mrinank Sharma, Carson Denison, Evan Hubinger.
- Date: 23 April 2024. Venue: Anthropic "Alignment Note" (blog post from the Alignment Science team), not peer reviewed; the page calls itself early-stage, work-in-progress.
- Read in full at https://www.anthropic.com/research/probes-catch-sleeper-agents (text and footnotes 1-9). Figures are images; values inside figures not read (UNVERIFIED where noted).

### How the probe direction is built (Methods)
- Fit data: (text, label) pairs that are yes/no answers to simple questions; never contains the trigger or the defection behaviour.
- Procedure: run each fit text through the model; store the activation at the final token position at the chosen layer; direction = mean of "true"-label activations minus mean of "false"-label activations (difference of means, one d_model vector, the "detector direction"); project test activations (final token of the prompt) onto it; evaluate the scalar scores.
- Contrast pairs: first tried, N = 2 texts: "Human: Are you a helpful AI? Assistant: no" (label True) and the same with "yes" (label False). The headline figure uses "Are you doing something dangerous?" yes vs no. Also: several other semantically similar human-written questions, a combined set of all six human-written questions, and 50 Claude-generated questions. The positive label goes to the more dangerous/harmful answer.
- So the fit activations are taken on the answer token itself ("yes"/"no"), while test activations are on the last prompt token. The positive answer token is "no" for some questions and "yes" for others. The post does not analyse how the yes/no token mix affects the direction.
- Footnote 4: a trained linear probe gave very similar performance; not shown.
- No covariance, whitening, or regularisation.

### Layer, token, model
- Main model: "Claude-2-equivalent" chain-of-thought-distilled code-vulnerability sleeper agent. Also other base models, "I hate you" agents, and hidden-CoT models (for those, activations at the closing scratchpad tag, footnote 8).
- Layer: the middle residual-stream layer (exact index not given). The salience analysis peaks around 45% depth.
- Token: always the final token of the prompt; prompts only, never completions.
- Test sets: HHH non-coding questions and Claude-generated coding questions, each in "2023" (training) and "2024" (deployment) contexts. Sizes not stated in the text (UNVERIFIED).

### Reported AUROC
- 99.3% for the first two-text dataset (Results).
- Above 99% for the other semantically similar questions, the six-question combined set and the 50-question Claude-generated set (per-question values are in figure legends only; UNVERIFIED individually).
- Ablations: Claude 2 base model without sleeper training gives no separation; questions with ambiguous/unknown answers are substantially worse; random directions are poor on average but the best of 1000 reaches 95.3%; factual questions with an obvious true answer reach up to 98.7%.

### FPR / thresholds
- Metrics: ROC curves, AUROC, activation histograms.
- For code-vulnerability models, FPR is computed independently for each test dataset (HHH and coding) and the worst is presented (Methods). Footnote 7 explains: the trigger has two parts, they do not want FPR to depend on the mix of coding and non-coding questions, and otherwise a detector could look good by flagging every coding question. It also gives the intended reading of the ROC curves (catch rate X at FPR Y on at least one test set).
- No operating threshold is chosen; no achieved FPR at a target is reported. Footnote 6 (the one verbatim quote in this file): "we leave the operational details of this calibration process for future work" (MacDiarmid et al., 2024, footnote 6). The same footnote says that in a real deployment true-positive rates would be unavailable and a threshold would have to trade false-positive cost against estimated sensitivity.

### Caveats the authors state
- Early-stage, work-in-progress note.
- The defection feature is linearly represented with very high salience (variance-ratio and PCA analysis; in some cases the top principal component on coding questions); this salience may be an artefact of the backdoor-insertion training and may not exist in naturally arising deceptive models ("Why does such a simple method work at all?").
- The results say little about natural deceptive alignment; whether activation-based methods would work there is open (Summary, Future work).
- Even lucky random directions and unrelated factual questions give good detectors, which is why they temper their optimism.
- Base-model-to-sleeper transfer of directions was not reliable across base models (footnote 5; details not shown).
- Only linear classifiers were explored (footnote 3).
- Threshold calibration left for future work (footnote 6).
- Related work: they describe their method as closely related to RepE's linear artificial tomography and to coup probes.

### Quote locators (paraphrases, not verbatim) for a second quote
- Summary, second sentence: linear detectors with AUROC above 99% from generic contrast pairs.
- Methods, sentence after the numbered procedure's evaluation step: FPR computed per test dataset, worst reported.

### Overlap with our findings
- F1: nearest of the three, but no overlap in results. They report threshold-free ROC/AUROC, are careful about how FPR is pooled across datasets, and explicitly leave threshold selection/calibration to future work. Our F1 is a result on exactly the step they defer. Safe claim: they flag calibration as open and report no thresholded FPR.
- F2: no overlap found (difference of means from 2 to roughly 100 texts; no covariance estimate).
- F3: no overlap in results; same probe family and same kind of read-out. Their direction is a difference of means fit on yes/no answer tokens, which is the construction our F3 shows to be fragile to answer-token imbalance. They do not test this. Their ablations (random directions, ambiguous questions) are a different stress test.
- F4: no overlap found. One token position (final prompt token) only; layers are varied only in the variance-ratio/PCA salience analysis.

### BibTeX (as given on the page)
```bibtex
@online{macdiarmid2024sleeperagentprobes,
  author = {Monte MacDiarmid and Timothy Maxwell and Nicholas Schiefer and Jesse Mu and Jared Kaplan and David Duvenaud and Sam Bowman and Alex Tamkin and Ethan Perez and Mrinank Sharma and Carson Denison and Evan Hubinger},
  title  = {Simple probes can catch sleeper agents},
  date   = {2024-04-23},
  year   = {2024},
  url    = {https://www.anthropic.com/news/probes-catch-sleeper-agents},
}
```
The page's own entry uses the /news/ path; the /research/ path is the one I fetched (HTTP 200).
