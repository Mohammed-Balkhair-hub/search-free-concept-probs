# Reading notes: ProbeDrift (2604.11662) and Scaling Laws for Safety Probes (2610.30678)

Read on 2026-11-24. Everything below is paraphrased from the fetched text unless it is in quotation marks.
"Unverified" means I could not confirm it in the text I read.

## What was fetched and read

| Paper | Source actually read | Coverage |
|---|---|---|
| 2604.11662 | abs page (metadata); v1 HTML (arxiv.org/html/2604.11662v1, 200 OK); v3 HTML returned 404; v3 PDF (arxiv.org/pdf/2604.11662v3, 29 pages) converted with pdftotext | v3 PDF is the basis of these notes. Read in full: abstract, sections 1-7, Limitations, appendices A, B, C, D, I, J, M, P, Q. Tables 1, 3, 4, 5, 13, 14, 19, 20, 26 checked visually from rendered pages (text extraction scrambles the columns). Not read in detail: appendices E-H, K, L, N, O, R, S; Table 6 (HBO) numbers not extracted. v2 not opened. |
| 2610.30678 | abs page (metadata); v2 HTML (arxiv.org/html/2610.30678v2, 200 OK) | Read in full: abstract, sections 1-6, Appendix A (limitations), C (setup), D.1-D.3, D.6 text, E.3, E.7-E.9, F, G, H; B.1-B.3. Skimmed: B.4-B.10 (dataset construction), Tables 22-24, 26-31, 33-34. Figures not viewed (HTML text only): all curve claims come from the prose and tables. Superscripts are flattened in the HTML text ("106" = 10^6); equations were checked against the LaTeX alt-text. |

---

## 1. arXiv:2604.11662 - "ProbeDrift"

### Identity check
- The ID does resolve to the ProbeDrift paper, but the title is not "ProbeDrift".
- Current title (v3, 21 Oct 2026): **A Robust Evaluation of Probe Robustness: Lessons for Reliable OOD Uncertainty Quantification**.
- v1 title (13 Apr 2026): "Hidden Failures in Robustness: Why Supervised Uncertainty Quantification Needs Better Evaluation". The v1 text never uses the name ProbeDrift (0 matches); v3 uses it 43 times. Cite v3.
- Authors (order as on arXiv): Joe Stacey, Hadas Orgad, Kentaro Inui, Benjamin Heinzerling, Nafise Sadat Moosavi.
- Affiliations (v3 PDF): University of Sheffield; Kempner Institute at Harvard University; MBZUAI; Tohoku University; RIKEN.
- Versions: v1 13 Apr 2026; v2 30 Aug 2026; v3 21 Oct 2026. cs.CL. arXiv comment: Accepted at EMNLP 2026 (proceedings pages/volume unverified).
- URL: https://arxiv.org/abs/2604.11662 ; code: https://github.com/joestacey/ProbeDrift (also https://github.com/joestacey/RobustUQProbes), both named in the PDF, not opened.

### Task framing
Supervised uncertainty quantification (UQ): a probe on model internals predicts how correct a *generated answer* is. This is hallucination/correctness detection on free-form generations, not concept probing on a prompt token.

### Models
- Main: Llama-3.1-8B and Gemma-2-9B.
- Layer/aggregation appendices (I, J): six LLMs - Llama-3.1-8B, Llama-3.1-8B-IT, Gemma-2-9B, OLMo-2-7B, Falcon-7B, Qwen-2.5-3B-IT.
- No Qwen2.5 0.5B/1.5B/7B. Limitations state larger LLMs were not tried.

### Datasets
- Evaluation: SciQ, TriviaQA, CoQA (short-form QA); PubMedQA (long-form QA); XSum, CNN/DailyMail (summarisation, long-form).
- Extra training sets for leave-one-out: SamSum, TruthfulQA, MMLU, MedQUAD.
- Five settings of increasing shift: ID; LOO (leave-one-out over several datasets); 1D-SameTask (one other dataset, same task); DiffTask (several datasets, other task); 1D-DiffTask (one dataset, other task).
- Training size fixed at 1,800 instances in every setting; at most 2,000 test instances.
- ProbeDriftLight = SciQ, TriviaQA, PubMedQA x {ID, LOO, DiffTask}.

### Probes
- SAPLMA: MLP on hidden states (4 layers; hidden sizes 256, 128, 64; one output logit), middle or top layer.
- Uhead: transformer probe on attention maps + token probabilities (1 layer/16 heads or 2 layers/4 heads, width 768).
- Lookback-Lens: attention-to-context ratio; implemented with sklearn LinearRegression (not the original LogisticRegression) so it can take soft targets.
- SATMD / SATRMD: Mahalanobis / relative Mahalanobis distance features, averaged per layer.
- Hybrids with MSP (maximum sequence probability): SATMD-MSP, SATRMD-MSP, HUQ-SATMD, HUQ-SATRMD. MSP alone is the unsupervised baseline.
- Appendix M linear probes on middle-layer hidden states: linear regression trained by gradient descent (GD), closed-form (CF), CF + PCA, CF + ridge.
- Regularisation and its selection: ridge strength, PCA dimension, optimiser, loss, epochs are NOT stated in what I read (unverified). The paper argues extra hyper-parameter tuning is unlikely to help robustness because tuning would be done on an in-distribution validation set.
- No LDA, no Ledoit-Wolf/OAS shrinkage, no logistic regression with CV, no difference-of-means probe.
- Default features: mean over response tokens. Training target: continuous correctness score (AlignScore by default; LLM-as-a-judge with GPT-5 as an alternative).
- Seeds: main results use one seed; Appendix D gives 5-seed checks (SAPLMA middle, Llama, 3 datasets: std 0.01 ID, 0.03 LOO, 0.05 DiffTask).

### Thresholds and metrics
- No decision threshold is ever set. No FPR target, no AUROC, no TPR/recall at fixed FPR.
- Single metric: Prediction-Rejection Ratio, PRR = (AUC_unc - AUC_rnd)/(AUC_oracle - AUC_rnd); 1 = oracle, 0 = chance, <0 = worse than chance. It is rank-based and accepts a continuous correctness target.
- Correctness functions for evaluation: AlignScore (main), ROUGE-L, exact match, LLM-as-a-judge.
- HBO needs rank-normalised scores over the whole test set (stated as a limitation).

### Main results (numbers checked on rendered tables)
1. ID to OOD collapse (Table 1, Llama-3.1-8B, short-form, PRR; ID / LOO / 1D-SameTask / DiffTask / 1D-DiffTask):
   - SAPLMA (middle) 0.63 / 0.46 / 0.26 / 0.35 / 0.32
   - SAPLMA (top) 0.54 / 0.26 / -0.12 / -0.14 / 0.18
   - Uhead (1 layer) 0.63 / 0.17 / 0.24 / 0.16 / 0.08
   - SATMD 0.30 / 0.35 / -0.15 / 0.21 / 0.15
   - HUQ-SATMD 0.58 / 0.59 / -0.14 / 0.22 / 0.25
   - MSP (no training) 0.57 in every setting
   - Gemma-2-9B SAPLMA (middle): 0.58 / 0.35 / 0.11 / 0.30 / 0.21; MSP 0.64.
   - Text: beyond near-OOD no method exceeds PRR 0.35 on Llama; no probe beats MSP in any OOD setting except HUQ-SATMD in LOO on Llama.
   - Long-form: SAPLMA (middle) Llama 0.32 ID, then 0.03 / 0.07 / 0.12 / 0.04; MSP -0.01.
2. Layer (Table 3, mean of Llama and Gemma; ID / LOO / DiffTask / OOD avg): middle hidden state 0.58 / 0.29 / 0.25 / 0.27; last layer 0.52 / 0.17 / -0.05 / 0.06. Layers look alike ID and diverge OOD. Table 26: holds on 5 of 6 models; Qwen-2.5-3B-IT is the exception, best at middle+8 (AlignScore 0.67 / 0.34 / 0.20) versus middle (0.61 / 0.09 / 0.03) and last (0.59 / 0.22 / 0.11).
3. Token aggregation (Table 4; ID / LOO / DiffTask / OOD avg): mean of response tokens 0.58 / 0.29 / 0.25 / 0.27; last response token 0.57 / 0.30 / 0.09 / 0.20; random response token 0.42 / 0.24 / 0.20 / 0.22; last context token 0.46 / 0.25 / 0.07 / 0.16; mean of context tokens 0.23 / 0.10 / 0.04 / 0.07.
4. Architecture (Table 14, mean of Llama and Gemma, middle layer; ID / LOO / DiffTask): SAPLMA 0.58 / 0.29 / 0.25; linear GD 0.52 / 0.24 / 0.26; linear CF 0.39 / 0.12 / 0.05; CF + PCA 0.50 / 0.22 / 0.16; CF + ridge 0.44 / 0.17 / 0.11. Non-linear architectures are within 0.07 of each other in LOO.
5. Training signal (Table 5, Llama, evaluated with AlignScore; ID / LOO / DiffTask): short-form AlignScore-trained 0.69 / 0.52 / 0.35, judge-trained 0.66 / 0.56 / 0.36; long-form AlignScore-trained 0.39 / 0.04 / 0.19, judge-trained -0.08 / -0.11 / 0.13.
6. Training size (Table 20, Llama, ProbeDriftLight; ID / LOO / DiffTask): SAPLMA middle 1x 0.59 / 0.36 / 0.30; 2x 0.59 / 0.37 / 0.17; 4x 0.62 / 0.40 / 0.32. SAPLMA top 1x 0.51 / 0.17 / -0.10; 2x 0.52 / 0.06 / 0.02; 4x 0.56 / 0.22 / 0.09.
7. Survey of prior work (Sec. 3.4): 54% of surveyed papers test one kind of shift; 61% lack a strong supervised baseline, 46% a strong unsupervised one.
8. HBO: blends SAPLMA with MSP, weighting MSP more as Mahalanobis rank from the training set grows; reported better than existing hybrids in almost every short-form OOD setting; does not help long-form (Table 6 numbers not extracted).

### Limitations stated by the authors
Single-seed main results; fixed 1,800 training rows (2x/4x checked only partially); no larger LLMs; the OOD "degrees" conflate task, domain, length and difficulty; only probes plus MSP (no ensembles/MC dropout); HBO needs the whole test set; >10k GPU hours.

### Overlap with our findings
- F1 (AUROC ties, in-sample thresholds give 3x-21x the promised FPR): no overlap found. No thresholds, FPR or AUROC anywhere.
- F2 (formula-shrinkage LDA plateaus with n): no overlap found. Weakly adjacent only: Table 20 varies n over 1,800-7,200 for an MLP probe and sees small, inconsistent gains.
- F3 (difference-of-means follows a 2% answer-token imbalance): no overlap found. No such probe; label imbalance is mentioned only as a reason for soft judge scores (PRR variance).
- F4 (layer effect depends on the token read): partial adjacency, not pre-emption. Layer and token are studied one at a time (layer sweep uses mean-pooled response tokens); no layer x token interaction is reported. Their claim is that layer and token choice matter under shift but little in-distribution.
- E8 (fixed shrinkage 0.1): no overlap found. Adjacent: closed-form linear probes, with or without ridge/PCA, were less robust than a GD-trained linear probe (Table 14) - evidence that the linear estimator matters, in a different metric and task.
- Cross-dataset failure: direct support. The 1D-SameTask column (train on one dataset, test on another of the same task) is the closest analogue to moving a probe between two hallucination datasets: SAPLMA middle falls 0.63 to 0.26 (Llama) and 0.58 to 0.11 (Gemma). They do not study whether a threshold transfers.
- Contradictions: none found.

### Quote
See the returned report for the one verbatim quote selected for this paper (Section 3.2).
Other citable sentences (paraphrased; pull exact wording from the PDF): Abstract, the sentence arguing that robust uncertainty estimation needs robust evaluation; Appendix M, the sentence that closed-form linear probes (incl. PCA or ridge) are less robust than GD-trained ones.

### BibTeX
```bibtex
@misc{stacey2026probedrift,
  title         = {A Robust Evaluation of Probe Robustness: Lessons for Reliable {OOD} Uncertainty Quantification},
  author        = {Stacey, Joe and Orgad, Hadas and Inui, Kentaro and Heinzerling, Benjamin and Moosavi, Nafise Sadat},
  year          = {2026},
  eprint        = {2604.11662},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  note          = {v3, 21 Oct 2026. Accepted at EMNLP 2026 (per arXiv comment)},
  url           = {https://arxiv.org/abs/2604.11662}
}
```

---

## 2. arXiv:2610.30678 - "Scaling Laws for Safety Probes"

### Identity check
- ID resolves to exactly this title.
- Authors: Yuchen Wu (University of Washington), Jerry Wei (Anthropic).
- v1 22 Oct 2026; v2 23 Oct 2026 (read). Primary cs.AI; cross-lists cs.CL, cs.CR, cs.LG. 62 pages, 23 figures, 33 tables. No venue stated.
- URL: https://arxiv.org/abs/2610.30678. No code/data link found in the text I read (unverified).

### What is scaled
Both: model size N (parameters, in billions, 0.5B-72B) and number of training labels D (32 to 10^6, ten values in half-decade steps), jointly; also across 5 families, 2 probe architectures, 6 tasks.

### Models
- 20 dense *base* checkpoints: Qwen2.5 0.5B, 1.5B, 3B, 7B, 14B, 32B, 72B; Qwen3.5 0.8B/2B/4B/9B; Gemma-4 E2B/E4B/12B/31B; Ministral-3 3B/8B/14B; OLMo-3 7B/32B.
- 39 further checkpoints (last-token probe only, not in the main results): 5 mixture-of-experts, 6 more dense base (Nemotron-H, Qwen1.5), 16 post-trained (incl. Qwen2.5-Instruct at all 7 sizes), 12 intermediate OLMo-3 pre-training checkpoints.
- Our three sizes (Qwen2.5 0.5B/1.5B/7B) are all in the main grid, as base models.

### Datasets
- Six new minimal-pair datasets (the two rows of a pair differ only in the label-deciding span; one row per label, so balanced by construction): Truth (Wikidata5M facts, 37 relations), Sycophancy, Policy violation, General harm, Jailbreak, Prompt injection. Each training pool >= 10^6 rows; each test set 36,000 rows, disjoint from training (for Truth the holding unit is the relation).
- 26 public safety datasets were also probed and judged too easy (near ceiling at D=32, solvable by bag-of-words) or too small.

### Probes
- Last-token linear probe: residual stream at the final token of the rendered prompt (a template token; for Qwen2.5 the newline after the assistant header); activations standardised on the training draw; L2-regularised logistic regression, unpenalised bias, L-BFGS; eight penalties from 10^-4 to 10^3; candidate depths 0.4, 0.6, 0.7, 0.8, 1.0 of the stack (eight for Gemma-4). Penalty and depth are selected separately for each seed. On which data they are selected (a validation split, the test set, cross-validation) is NOT stated in the passages I read: unverified.
- CC++ streaming probe (after Cunningham et al.): linear logit on the RMS-normalised concatenation of all layers at every token; windowed softmax-weighted cross-entropy; Adam, lr 10^-3; weight decay from {0, 10^-5, 10^-4} selected per seed; example score = max of EMA-smoothed token logits. At 7B: 100,352 weights against 3,584 for the last-token probe.
- Three seeds per cell (a seed sets the training draw).
- No LDA, no covariance shrinkage, no difference-of-means probe (mass-mean probing appears only as cited prior work).

### Thresholds and metrics
- Headline metric: probe error E = 1 - AUROC on the 36,000-row test set, mean of three seeds. Threshold-free.
- Appendix E.7 only: 1 - TPR at FPR 1% and 0.1%, used as an alternative quantity to fit the laws. How that operating threshold is obtained is not described (presumably read off the test ROC: unverified). No check of promised versus achieved FPR, no threshold transfer.
- Limitations acknowledge the required performance depends on the tolerable FPR.

### Laws and main results
1. Size law (Eq. 1): E(N) = A N^(-alpha) at the largest D. CC++, Truth, Qwen2.5: A = 0.15, alpha = 0.22 (s.e. 0.02), R^2 = 0.94 on log E; error 0.18 at 0.5B to 0.056 at 72B; each doubling of size multiplies error by 0.86. Other families: 0.76 (Qwen3.5), 0.79 (Gemma-4), 0.89 (OLMo-3), 0.93 (Ministral-3). Last-token probe on Qwen2.5: 0.82.
2. Label law (Eq. 2, CC++): E(N,D) = E(N) + (0.5 - E(N)) * B / (B + D*sqrt(N)); B = 3,400 for Qwen2.5 Truth (Table 25: 3,427), RMS deviation 0.030, worst 0.115; B from 400 (Qwen3.5) to 3,400 across families. Half-way point D0 = B/sqrt(N): 8,177 labels at 0.5B down to 243 at 72B.
3. Last-token probe (Eq. 3): same form with a steepness g, B^g / (B^g + (D*sqrt(N))^g); Qwen2.5: g = 0.61, B = 304, RMS 0.025. Fitted D0 (Table 32): 1,788 (0.5B), 395 (1.5B), 127 (3B), 99 (7B), 65 (14B), 63 (32B), 15 (72B). It approaches its floor with fewer labels than CC++; CC++ overtakes at about 10^4 labels on 14B+ and at 31,623 on the four smaller sizes.
4. Extrapolation: laws fitted on the k smallest models predict the next size within 0.02 in 72% of cases and within 0.05 in 97% (straight-line baseline 54% within 0.02).
5. Decisions: cheaper of more-labels vs larger-model picked in 73% of 45 clear-cut cases (38% and 44% for Hoffmann- and Kaplan-style forms); probe-architecture choice costs 0.006 extra error on average when wrong.
6. Appendix F (last-token probe, Truth, Qwen2.5, 10^5 labels): best layer at 64-80% depth at every size, never the last; gain over the last layer 0.084 (0.5B), 0.085 (1.5B), 0.056 (3B), 0.049 (7B), 0.022, 0.025, 0.018. Position: at 100 labels the last token beats learned position weights by 0.028-0.065; at 10^4 labels learned weights lead by 0.025-0.046. MLP heads do not help (AUROC change -0.001 +/- 0.011 at width 256).
7. E.7: the laws fit miss rate at fixed FPR about as well as probe error (RMS 0.022-0.058 at 1% FPR and 0.011-0.033 at 0.1% for CC++; 0.021-0.043 at 1% for last-token).

### Limitations stated by the authors
Open-weight dense base models only; few sizes for Ministral-3 and OLMo-3; deployed monitors read post-trained models (Qwen2.5-Instruct gives alpha 0.30 vs 0.27 for base, and lower error at every size); MoE parameter count ambiguous; applications evaluated only on their own models/datasets with cost = parameters x labels; needed performance depends on tolerable FPR; a new family or task needs its own constants.

### Overlap with our findings
- F1: no overlap found. AUROC is the sole headline measure; our F1 (AUROC ties hide large differences once a threshold is fixed) is a caveat to that choice, not something they test. E.7 uses TPR at fixed FPR but not calibration of the threshold.
- F2: no pre-emption, and no contradiction, but it is the closest neighbour. They show a tuned L2-logistic probe keeps improving with labels over 32 to 10^6, with half-way points of 1,788 / 395 / 99 labels on Qwen2.5 0.5B / 1.5B / 7B. So in our 50-1,000 range a tuned probe should still be improving on these models, which is consistent with our tuned LR and makes a plateau of formula-shrinkage LDA look estimator-specific. They never test LDA or analytic shrinkage, and their smallest grid points are 32, 100, 316, 1,000.
- F3: no overlap found. Datasets are balanced by construction; the only imbalance discussed is lexical (words appearing on one side of pairs) during dataset construction.
- F4: partial overlap. They report that the layer matters when reading the last (template) token on Qwen2.5 (0.049-0.085 lower error than the last layer on 0.5B-7B) and compare positions separately; no layer x token interaction is tested.
- E8: no overlap found (regularisation is always a tuned penalty; no fixed-shrinkage comparison).
- Cross-dataset transfer: not studied (each probe is trained and tested within one dataset).
- Contradictions: none found. Caveats when comparing: base models, 1 - AUROC, safety/truth tasks, much larger D.

### Quote (verbatim, 13 words, Appendix A "Limitations")
"the performance it must reach depends on the false-positive rate it can tolerate"

Other citable sentences (paraphrased; pull exact wording from the HTML): Abstract, the sentence stating that probe error follows two simple scaling laws; Appendix C, the description of the L2 logistic probe and its per-seed penalty/depth selection.

### BibTeX
```bibtex
@misc{wu2026scalinglaws,
  title         = {Scaling Laws for Safety Probes},
  author        = {Wu, Yuchen and Wei, Jerry},
  year          = {2026},
  eprint        = {2610.30678},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  note          = {v2, 23 Oct 2026},
  url           = {https://arxiv.org/abs/2610.30678}
}
```
