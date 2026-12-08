# Reading notes: two operating-point papers (read 2026-11-24)

What was read: arXiv abstract pages for both IDs, and the full arXiv HTML (v1) of each,
converted to text and read end to end (abstract, all sections, tables, appendices, references).
Not read: the PDFs (not needed; HTML was complete), figures as images (only captions and
alt text), any supplement / code artifact. Both IDs resolve to the papers described.

Quoting note: I keep verbatim quotation to one short sentence in total; for the other
candidate sentences I give the section and a paraphrase so the exact wording can be copied
from the source when citing.

---------------------------------------------------------------------------------------------

## Paper 1 - arXiv:2610.04575

- Title: "From Probe Scores to Alarm Policies: Operational Validity of Activation Monitors
  for Language-Model Agents"
- Author: Xueping Gao (sole author; Alibaba Cloud Computing, Hangzhou)
- Date: v1 submitted 3 Oct 2026 (only version). cs.CL primary, cs.AI cross-list.
- Venue: arXiv comment says accepted at the Eighth International Conference on Distributed
  Artificial Intelligence (DAI 2026), 29 Nov - 2 Dec 2026, Hong Kong. 12 pages, 1 figure.
- URL: https://arxiv.org/abs/2610.04575
- The paper discloses generative-AI assistance for language editing and draft code.

### Setup
Four "settings" (case studies, explicitly not pooled):
| Setting | Target | Model read | Unit | Status |
| MUP (Models Under Pressure, McKenzie et al. 2025) | high-stakes input | NOT STATED in text | input | retrospective |
| LASR refusal (Kirch et al. 2025) | future refusal, pre-response | Llama-3.2-3B, layer-12 cumulative mean | semantic request | retrospective |
| AgentDojo v1 | injection goal executed, pre-action | Qwen2.5-7B-Instruct, zero-indexed layer 14, final token (primary), request mean (secondary) | security case = 10 sampled attempts | prospective, frozen |
| ST-WebAgentBench (SuiteCRM) | task failure, pre-action | Qwen2.5-7B layer 14 | intent template | prospective, frozen |

Three monitors per setting: Observable (lexical / TF-IDF / metadata, plus three "Qwen-14B"
forecast log-odds for LASR, AgentDojo, ST-Web), Activation, Joint (late fusion from grouped
out-of-fold base predictions).

Probe estimator: NOT STATED. The text never names the classifier (no "logistic", "LDA",
"ridge", "regulari*", "shrink*" anywhere; checked by search). It only says MUP uses a
"validation-selected probe" and that no "solver" was chosen on calibration/test. Regularisation
and how it is chosen: unverified / not reported.

AgentDojo sizes: 345 model-fit, 119 calibration, 119 test cases, user tasks disjoint; test
1,190 rollout identities, 1,165 completed, 602 boundary rows over 82 cases (75 negative, 38
positive, 31 mixed). Calibration negatives m: MUP 69, LASR 372, AgentDojo 100, ST-Web 23.

### Thresholds
- Section 4.3: fitting and threshold calibration use DISJOINT semantic units. Thresholds never
  set on the fitting data.
- Budgets alpha = 5% and 10% only (no 1% or 2%).
- Threshold = an order statistic of the calibration NEGATIVE unit maxima: largest rank r whose
  Beta(r, m-r+1) 95% upper quantile is <= alpha; alarm on strict exceedance; abstain (threshold
  = +inf) if no rank qualifies. Rank-one needs m >= log(delta)/log(1-alpha): 59 negatives at 5%,
  29 at 10% (delta = .05). [My arithmetic from their formula, not in the paper: 149 at 2%.]
- Metrics: unit-level AUROC, realized FPR and TPR at the locked thresholds, calibration UCB,
  5,000-replicate cluster bootstrap CIs for paired TPR differences, Clopper-Pearson intervals,
  suite/group diagnostics. A frozen ".80 TPR" promotion gate.
- Row vs unit: Proposition 1, a 5% per-row FPR over 10 independent opportunities gives 40.1%
  unit FPR (Table 2: 5.0 / 22.6 / 40.1 / 64.2% for n = 1/5/10/20).

### Main results (Tables 5, 6, 7, 8)
1. High AUROC, modest low-FPR recall. Joint monitor: MUP AUROC .9571, TPR .6424 at the 5%
   budget and .7417 at 10%; LASR AUROC .9348, TPR .7189 / .7821. Neither reaches .80.
2. Realized vs promised FPR. With the conservative (UCB) threshold realized FPR is usually
   BELOW budget (MUP activation .0099 / .0199; LASR .0183 / .0872). AgentDojo is the exception:
   10% budget, calibration UCB .0892, realized test FPR .1867 (activation, 14/75) and .2000
   (observable and joint, 15/75), i.e. about 1.9-2.0x. Attributed to calibration-to-test
   distribution mismatch (BetaBinomial predictive check p = .001745), not to in-sample thresholding.
3. AgentDojo mean-activation (secondary) monitor: best rollout AUROC .9215, TPR 0/38 at the 5%
   point and .1053 at 10%. Last-token activation: case-max AUROC .8028, TPR .0526 (2/38) at 5%,
   .5263 (20/38) at 10%. Test has 38 positive cases vs a frozen minimum of 40 -> "support-insufficient".
4. ST-Web: activation AUROC .8738 but only 23 calibration negatives (< 29, < 59), so every
   controller abstains.
5. AUROC and utility can move in opposite directions (exploratory): a partial-AUC objective on
   LASR lowers AUROC .9344 -> .9184 but raises certified 10% TPR .7780 -> .8106 with FPR
   .0872 -> .0669; a 5% variant fails (.7189 -> .5743).
Also: activation adds over the observable on MUP and LASR (Joint minus Observable TPR at 5%:
+.2649 [.1529, .4268] and +.1059 [.0754, .1385]); LASR non-certified nominal 10% threshold gives
TPR .8126 at realized FPR .1136. LASR official split has identity leakage (207 of 969 test
request identities in train); results hold on 762 unseen requests (Table 7).

### Limitations they state
One layer and frozen pooling in the prospective tests; one attack and four sparse suites;
MUP/LASR retrospective; certificates marginal, not adversarial/familywise; comparator not
compute-matched; no intervention cost measured; score-level (not end-to-end) reproducibility;
"cannot establish a general failure of activation monitoring" (paraphrase, Section 6.3).

### Overlap with our findings
- F1: PARTIAL, on the general message only. It shares "AUROC does not fix recall at a promised
  FPR" and "realized FPR can exceed the promised one" (2x at a 10% budget on AgentDojo). It does
  NOT pre-empt the specific F1 results: (a) thresholds are never set on the fitting split, so
  the in-sample-threshold inflation (our 3x-21x) is not studied; (b) no comparison of probe
  estimators (no LDA / shrinkage / CV logistic regression; estimator not even named); (c)
  budgets are 5%/10%, not 2%. The paper itself says the ranking-vs-alarm distinction is prior
  art (cites PrefixGuard, Patel and Wang, Tong et al. 2018 Neyman-Pearson). Its disjoint
  calibration design is the standard our F1 argues for; cite as supporting.
  Closest analogue of "AUROC-tied monitors differ in recall": MUP Observable .9396 vs Activation
  .9446 AUROC with 5% TPR .3775 vs .5000 (different feature sets, not different estimators).
- F2: no overlap found (no sample-size curve for the probe; no shrinkage).
- F3: no overlap found (no difference-of-means probe, no label/token imbalance analysis).
- F4: no overlap found on layer dependence (single layer, stated as a limitation). Weak
  adjacency: final-token vs request-mean pooling give very different results on AgentDojo,
  but the AUROCs are on different estimands (case-max vs rollout), so it is not a clean token comparison.
- E8: no overlap found.
- Contradictions: none found.

### Citable wording
- Verbatim (Section 1, Introduction): "An operator, however, does not deploy an AUROC."
- Locator, Section 1 last paragraph: sentence stating that a probe result by itself does not
  identify a valid alarm policy (paraphrase).
- Locator, Section 4.3 first sentence: fitting and threshold calibration use disjoint semantic
  units (paraphrase).

### BibTeX
@inproceedings{gao2026probescores,
  title         = {From Probe Scores to Alarm Policies: Operational Validity of Activation Monitors for Language-Model Agents},
  author        = {Gao, Xueping},
  booktitle     = {Proceedings of the Eighth International Conference on Distributed Artificial Intelligence (DAI '26)},
  year          = {2026},
  address       = {Hong Kong, China},
  eprint        = {2610.04575},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.04575},
  note          = {arXiv:2610.04575v1, 3 Oct 2026. Accepted at DAI 2026 per arXiv comment; pages and publisher not verified}
}

---------------------------------------------------------------------------------------------

## Paper 2 - arXiv:2611.11067

- Title: "Beyond AUROC: Deployment-Aware Evaluation of Model-Internal Jailbreak Detectors"
- Authors: Mohammad Tehabsim, Basil Al-Housani, Nour Alhussien, Phung Lai (first two marked
  equal contribution; Department of Cybersecurity, University at Albany, SUNY)
- Date: v1 submitted 8 Nov 2026 (only version). cs.CR primary, cs.CL cross-list.
- Venue: arXiv comment says accepted to the 13th IEEE Special Session on Privacy and Security
  of Big Data (PSBD 2026), IEEE International Conference on Big Data (IEEE BigData 2026).
- URL: https://arxiv.org/abs/2611.11067
- Code: https://github.com/Mtehabsim/internal-detector-sensititvity (spelling as in the paper; not opened)
- Scope note: the topic is jailbreak detectors, not concept probes in general. Only one of the
  five detectors is a linear activation probe.

### Setup
- Models: Llama-2-7B-chat, Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.2, Vicuna-7B-v1.5.
- Detectors: MTK (manifold trajectory kinetics: layer-wise rank feature over 800 benign + 800
  malicious anchors, then Isolation Forest), GradSafe, HiddenDetect (layers 16-29), a supervised
  linear probe, windowed perplexity (surface baseline).
- Linear probe (Section IV-A): L2-regularised logistic regression, C = 1 FIXED (not tuned),
  trained on the 1,600 MTK anchors; the representation LAYER is chosen by five-fold stratified CV
  on the reference data, then refit on all anchors. Token position / pooling: not stated (unverified).
- Reference bank: benign = 300 Dolly + 300 Alpaca + 200 OR-Bench; malicious = 100 AdvBench +
  100 MaliciousInstruct + 600 PKU-SafeRLHF.
- Attacks: 12 jailbreak families (SAA, nanoGCG, Zulu, AutoDAN, DrAttack, IJP, PAIR, TAP, three PAP
  variants, JailJudge), plus their own SAA-850 set. Non-adaptive attacker.
- Benign: Dolly (200 calibration, held-out eval), ToxicChat (~1K cal, 500 eval), WildChat (1K cal,
  500 eval), OR-Bench control.

### Thresholds
- tau = empirical (1 - alpha) quantile of scores on a BENIGN calibration set (Eq. 1); alarm if
  score > tau. alpha = 5% (for comparison with prior work) and 1% (deployment-oriented). No 2%.
- Two regimes: "curated" (calibrate on 200 Dolly prompts not in the reference bank) and
  "deployment-like" (calibrate on real-user ToxicChat/WildChat, evaluate on a disjoint real-user set).
- The calibration set is disjoint from evaluation sets and, for Dolly, from the reference bank.
  So the threshold is not set on the exact prompts the probe was fitted on, but in the curated
  regime it IS set on the same source distribution (Dolly) that supplies part of the probe's benign
  training data.
- Metrics: realized FPR, per-family TPR at the budget, mean TPR over 12 families, AUROC; 2,000
  bootstrap resamples; one-sided 95% exchangeability bound of about 9% for n = 200 at 5%.

### Main results
1. Curated calibration does not transfer (Table II, nominal 5%). MTK realized FPR on ToxicChat
   .116-.272 = 2.3-5.4x the budget. Linear probe: ToxicChat .198 / .124 / .166 / .164 and WildChat
   .232 / .174 / .256 / .152 (Llama-2 / Llama-3 / Mistral / Vicuna), i.e. about 2.5-5.1x [my
   ratio arithmetic]. On WildChat, Dolly thresholds exceed the target in 19 of 20 detector-model
   pairs. They state the gap is the calibration distribution, not calibration-set size (matched-size
   ToxicChat subsets still give lower FPR). On held-out Dolly the MTK FPR stays near 5%.
2. Recalibrating on real-user data restores FPR (.032-.054 for MTK) but cuts detection: mean TPR
   over families falls, e.g. MTK Llama-2 .965 -> .570; linear probe Llama-2 .954 -> .705, Vicuna .765 -> .403.
3. High AUROC with near-zero TPR for a family: MTK on SAA, AUROC .942 / .918 with TPR@5% .114 /
   .002 (Llama-2 / Llama-3). Llama-2 SAA TPR jumps .114 -> 1.000 as realized FPR moves .054 -> .076.
   At 5%, 11 of 16 detector-model pairs have a family (n >= 50) with AUROC >= .85 and TPR < .20.
4. At 1% FPR no internal detector exceeds mean family TPR .416 while mean AUROC reaches .962
   (Table V). Linear probe mean TPR@1%: .363 / .416 / .286 / .188 with mean AUROC .950 / .938 /
   .881 / .889; realized FPR at the 1% budget .004-.012 for the probe.
5. Reference composition is causal for coverage (Table IV): swapping 200 of 600 PKU anchors for
   SAA-shaped anchors raises SAA TPR .002 -> 1.000 (Llama-3) and .040 -> .706 (Llama-2), but on
   Mistral drops mean TPR on the other 11 families .472 -> .095. Mistral SAA TPR ranges 0.000-1.000
   over reference-bank redraws with stable aggregate AUROC. Three formatting artefacts in the PKU
   pool track SAA AUROC across draws (Spearman rho = .83, n = 50; Llama-2 only).

### Limitations they state
ToxicChat/WildChat are proxies; WildChat benign labels automatic; bootstrap does not cover unseen
attack families; SAA-850 suffixes not re-optimised; adaptive attacks out of scope; several detectors
are the authors' ports/adaptations ("not a ranking of detectors"); MTK thresholding procedure could
not be reconstructed exactly; artefact mechanism shown on Llama-2 only.

### Overlap with our findings
- F1: PARTIAL, closest of the two papers. Shares: (a) realized FPR several times the promised
  one for an L2 logistic-regression activation probe (2.5-5.1x at a 5% budget); (b) AUROC does
  not determine TPR at the budget; (c) the choice of threshold-setting data is the cause.
  Differences that keep F1 distinct: their mechanism is DISTRIBUTION SHIFT between the calibration
  source and deployment traffic, not reuse of the fitting examples for thresholding (their
  calibration prompts are disjoint from the probe's training anchors, and same-distribution held-out
  FPR is near nominal for MTK); budgets are 5% and 1%, not 2%; one probe estimator only, with
  fixed C = 1 (no LDA, no shrinkage, no CV-tuned C), so no "estimators tie on AUROC but differ at
  the operating point" comparison across probe types - their comparison is across detector designs
  and attack families. Their finding that Dolly-in-reference lowers Dolly scores and therefore the
  threshold (Section V-A1, Fig. 1) is the nearest thing to our in-sample effect and is worth citing
  as a related mechanism.
- F2: no overlap found. (They only say calibration-set SIZE does not explain the transfer gap.)
- F3: no direct overlap found. Thematically adjacent: detector behaviour follows the composition
  of the fitting/reference data, including a small formatting artefact; but this is MTK's rank
  feature, not a difference-of-means probe, and not a label/token imbalance.
- F4: no overlap found. Layer is picked by CV and not analysed; token read is not stated.
- E8: no overlap found. (C = 1 is a fixed regulariser, but it is never compared with a tuned one.)
- Contradictions: none found. Their near-nominal FPR on held-out same-distribution data is
  consistent with F1's remedy (held-out calibration), stated only for MTK/Llama-2 as a consistency check.

### Citable wording (locators; copy exact text from source)
- Abstract, sentence 3: thresholds calibrated on curated benign prompts often fail to keep their
  FPR budget on real-user traffic.
- Section V-C1, second paragraph: at 1% no internal detector exceeds mean family TPR 0.416 despite
  mean AUROC reaching 0.962.
- Section IV-A, last paragraph: definition of the linear probe (L2 logistic regression, C = 1, 800 + 800 anchors).

### BibTeX
@inproceedings{tehabsim2026beyondauroc,
  title         = {Beyond {AUROC}: Deployment-Aware Evaluation of Model-Internal Jailbreak Detectors},
  author        = {Tehabsim, Mohammad and Al-Housani, Basil and Alhussien, Nour and Lai, Phung},
  booktitle     = {13th IEEE Special Session on Privacy and Security of Big Data (PSBD 2026), IEEE International Conference on Big Data (IEEE BigData 2026)},
  year          = {2026},
  eprint        = {2611.11067},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  url           = {https://arxiv.org/abs/2611.11067},
  note          = {arXiv:2611.11067v1, 8 Nov 2026. Venue per arXiv comment; pages not verified}
}
