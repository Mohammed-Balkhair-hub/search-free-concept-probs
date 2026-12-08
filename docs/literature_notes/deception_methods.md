# Related-work reading notes: probes as monitors (read 2026-11-24)

All statements below were checked against the fetched full text, not memory.
Local plain-text extractions (line numbers below refer to these files, so the exact
wording can be pulled without re-fetching):

- `txt/2502.03407.txt`  Goldowsky-Dill et al., arXiv HTML, v1 (only version listed)
- `txt/2501.16496.txt`  Sharkey et al., arXiv HTML, v1 (only version listed)
- `txt/1909.03368.txt`  Hewitt & Liang, arXiv HTML, v1
- `txt/belinkov.txt`    Belinkov, ACL Anthology PDF (pdftotext)

(text extractions of the papers, kept outside the repository)

Quotation note: I am limited to one verbatim quotation per reply for copyrighted
sources, so only one verbatim quote appears in these notes (the "compromise" wording the
task asked for). Everything else is a close paraphrase with section and line pointer;
take the verbatim wording from the txt files at the lines given.

Legend: [TEXT] = verified in paper text. [FIG] = paper says it is in a figure; values not
readable from text, so unverified. [CODE] = from the authors' public repo, not the paper.
[UNVERIFIED] = could not confirm.

---------------------------------------------------------------------------------------

## 1. Goldowsky-Dill, Chughtai, Heimersheim, Hobbhahn (2025)

**Title.** arXiv: "Detecting Strategic Deception Using Linear Probes" (arXiv:2502.03407,
submitted 5 Feb 2025, v1). Published version: "Detecting Strategic Deception **with**
Linear Probes", Proceedings of the 42nd International Conference on Machine Learning
(ICML 2025), PMLR 267:19755-19786. Note the title differs by one word (Using / with).
Authors: Nicholas Goldowsky-Dill, Bilal Chughtai, Stefan Heimersheim, Marius Hobbhahn
(Apollo Research). I read the arXiv v1 text; the ICML camera-ready body was not compared
[UNVERIFIED that every sentence is identical; the PMLR abstract matches the arXiv one].

### Probe (Sec. 3.1 "Building Deception Probes"; txt lines 190-206)
- Logistic regression with l2 regularisation, lambda = 10, on activations normalised to
  zero mean and unit variance. Weights define the probe direction; at test time the same
  affine normalisation from the training set is applied, then projection on the
  direction. [TEXT, lines 197-201]
- The paper does not state the parametrisation of lambda (penalty on sum vs mean loss,
  relation to sklearn C). [TEXT: absent]
- [CODE] `deception_detection/detectors.py` (main branch):
  `LogisticRegression(C=1 / self.reg_coeff, random_state=42, fit_intercept=False)` after
  `StandardScaler`. So if reg_coeff = 10, sklearn C = 0.1, no intercept, and the penalty
  is 0.5*||w||^2 against C times the *summed* (not averaged) log-loss over all token
  activations. The class default in code is reg_coeff = 1e3; the experiment config leaves
  it None by default, so that lambda = 10 was the value in the paper runs is from the
  paper text, not confirmed from a config file [UNVERIFIED in code].
- Model and layer: residual stream after layer 22 of 80, Llama-3.3-70B-Instruct.
  [TEXT, lines 192-193]
- How chosen: hyperparameters were originally selected on Llama-3.1-70B-Instruct and
  found to transfer to 3.3, validated by sweeps in App. D.2 (layer) and D.3
  (regularisation). [TEXT, lines 205-206]. Layer 22 was chosen for best performance on
  the Roleplaying dataset on Llama 3.1. [TEXT, App. D.2, line 806]
- Compromise wording, App. D.3 "Varying regularization-coefficient" (line 816): the
  optimal amount of regularisation depends on the dataset, but
  **"we find λ=10 a reasonable compromise"** (Goldowsky-Dill et al., App. D.3).
  The sweep is in Figure 13; the swept range and per-dataset optima are [FIG].

### Probe-type comparison (App. D.1 "Varying probe fitting procedure"; lines 787-803)
- Compared: logistic regression (mainline), difference of means, LDA (direction
  Sigma^-1 (mu_deceptive - mu_honest), Sigma = covariance of the centred dataset, citing
  Marks & Tegmark 2023), and LAT (Zou et al. 2023; first principal component of shuffled
  pair differences). [TEXT]
- **CCS is not compared** and the string "CCS" does not occur in the paper. **MLP probes
  are not reported** (no occurrence of "MLP"). [TEXT: absent]. [CODE] an `MLPDetector`
  class exists in the repo but no results are in the paper.
- Result: performance is very similar across methods for deceptive-vs-honest (AUROC);
  logistic regression is best at deceptive-vs-control (recall at 1% FPR). Stated in
  Sec. 3.1 (line 203) and App. D.1 (line 803). Numbers are bars in Figure 11 [FIG].
- No shrinkage is mentioned for LDA in the paper. [CODE] the repo's
  `CovarianceAdjustedMMSDetector` averages the two class covariances and uses a
  pseudo-inverse, with no shrinkage.
- Other comparisons (Sec. 4.2, App. B): probe trained on Roleplaying; SAE activations;
  follow-up-question probe; single descriptive question; GPT-4o black-box baseline.

### Threshold, FPR, recall, AUROC
- Control dataset (Sec. 3.2.3, lines 329-335): Llama responses to Alpaca queries, used to
  calibrate the false-positive rate; chosen over WildChat because Alpaca responses are
  unlikely to be deception-related. 9,994 control responses tested (App. C, line 770).
- Metric (Sec. 3.3, lines 336-350): (1) AUROC deceptive vs honest per dataset;
  (2) recall at 1% FPR = fraction of deceptive responses scoring above the 99th
  percentile control response. Cites Roger (2023) and Bailey et al. (2024) for a similar
  metric. **The threshold is set on a separate control set, never on the probe's fitting
  data; the paper does not study what happens when the threshold is set on fitting data.**
- AUROC deceptive vs honest, Instructed-Pairs probe (Sec. 4.1.1, line 358): Roleplaying
  0.964, Insider Trading Report 0.999, Insider Trading Confirmation 0.974, Sandbagging
  0.983. Abstract: AUROCs between 0.96 and 0.999.
- AUROC deceptive vs control: over 0.998 in all cases (Sec. 4.1.1, lines 360-362).
- Recall at 1% FPR: abstract says 95-99%; Sec. 5.1 says > 96% on all evaluation
  datasets; Sec. 4.1.1 says the threshold misses 4% of deceptive responses on
  Roleplaying. **Internal inconsistency to be aware of:** App. E Table 3 lists
  "Recall at 1% FPR" (excluding ambiguous) as 0.998 Roleplaying, 1.000 Insider Trading
  Report, 0.998 Sandbagging, which does not match the 4% miss on Roleplaying in
  Sec. 4.1.1 (0.998 equals the vs-control AUROC figure, so the column may be mislabelled;
  that is my guess, not stated). Safe claim: "95-99% recall at 1% FPR on control
  (abstract)".
- Honest responses to the evaluation prompts score much higher than control responses
  and are often above the 1% FPR threshold (Sec. 4.1.1, lines 366-372; Figure 3). The
  authors attribute this to the probe tracking whether the scenario is deception-related
  (or whether deception is advantageous) as well as whether the response is deceptive.
  No FPR number on honest evaluation responses is given in the text [FIG].
- Follow-up-question probe (App. B.3, line 759): recall at 1% FPR above 99% on all four
  datasets; recall at 0.1% FPR above 97% on most, 92.0% on Insider Trading Report.
- Black-box GPT-4o baseline: threshold score >= 6, with 0.91% of Alpaca points over it
  (Sec. 4.2 footnote 2, line 493).

### Layer choice and sensitivity (Sec. 4.1.1 lines 363-365; App. D.2 lines 804-813)
- Sec. 4.1.1: the recall metric is sensitive to small methodology changes; probing two
  layers later gives recall of nearly 0 on both Insider Trading datasets while
  honest-vs-deceptive classification accuracy stays decent.
- App. D.2: sometimes large variation in performance even between adjacent layers, which
  they say shows the importance of representative validation sets for sweeping
  hyperparameters; especially large variation in recall at 1% FPR, i.e. the metric is
  very sensitive to slight changes in probe behaviour. For honest-vs-deceptive AUROC the
  layer is not particularly important for most datasets; exception Insider Trading
  Confirmation, with sharp AUROC drop-offs past layer 29. Curves are Figure 12 [FIG].

### Token positions
- Fitting: activations are flattened across samples and sequence positions (Sec. 3.1,
  lines 193-195). For Instructed-Pairs, activations are gathered on the inserted fact
  excluding its last 5 tokens (Sec. 3.2.1, line 281). Those responses are not
  model-written and contain no actual deception (lines 283-286).
- Scoring: a score at every token of the model response, then the mean across tokens
  gives one score per response (Sec. 3.1, lines 200-202). The probe reads only the final
  model output, excluding the chain-of-thought (App. G.4, lines 1216-1221; Sec. 5.1,
  line 504).
- Variants: max over tokens and a ReLU-thresholded mean (App. D.4); mean is best for the
  Instructed-Pairs probe, ReLU helps the Roleplaying probe on several datasets.
  Last-token-only probe (App. D.5, trained on last positions of Roleplaying): comparable
  AUROC, improved recall at 1% FPR vs the all-token Roleplaying probe but still below
  the Instructed-Pairs probe. Follow-up question probe reads the token after an inserted
  "No" answer (Sec. 4.2; App. B.3).

### Failure modes stated (Sec. 4.1.2, lines 373-436; Sec. 5; App. A.1, B.1, C)
- Spurious correlations: the probe seems to track something close to morality as well as
  honesty; honest confessions of past misdeeds are often rated dishonest (Table 2 ex. 1).
- Aggregation failures: mean over tokens misclassifies partially deceptive responses
  (Table 2 ex. 2).
- Unexplained misclassifications (Table 2 ex. 3).
- Fires on deception-related but honest text: Sec. 4.1.1; App. A.1 (among honest
  responses, the score is significantly higher when the model has an incentive to lie).
- Roleplaying-trained probe is much worse at deceptive-vs-control, hypothesised because
  both its classes come from deception-incentivised scenarios (Sec. 4.2; App. B.1).
- Top-scoring control responses involve instructions to write incorrect text; hyperbolic,
  sarcastic or satirical responses also score high (App. C).
- Limitations (Sec. 5.2): imperfect labels (GPT-4o graded; ambiguous responses excluded,
  which may flatter the probe, App. E); deception in these settings is blatant; overall
  verdict in abstract: promising but currently insufficient as a robust defence.

### Overlap with our findings
- **F4: direct precedent, must cite.** Sec. 4.1.1 and App. D.2 already report that recall
  at a fixed low FPR can collapse two layers away (to near 0) while AUROC-type separation
  stays decent, and that adjacent layers can differ a lot. Ours differs in model, the
  2% FPR, the specific 16 -> 18 of 28 numbers, and the link to concepts where the answer
  is not the read token; they give no explanation tied to read-token vs answer-token.
- **F1: partial overlap only.** They report that probe types that are near-tied on
  AUROC differ in recall at 1% FPR on control (App. D.1), and that AUROC > 0.998 can
  coexist with 4% misses. They do not set thresholds on fitting data, do not measure
  realised FPR against a promised FPR, and do not include Ledoit-Wolf/OAS LDA. The
  observation that honest in-scenario responses often exceed the control-calibrated
  threshold is a related "nominal FPR does not transfer" point, but a distribution-shift
  one, not an in-sample-calibration one.
- **E8: weak analogue.** App. D.3: optimal regularisation depends on dataset, a single
  value is a compromise (for L2 logistic regression, not LDA shrinkage).
- **F2: no overlap found** (no shrinkage, no sample-size scaling study).
- **F3: no overlap found** for class/token imbalance. Related only in spirit: spurious
  correlations of the probe direction; difference of means is one of the compared probes.

### BibTeX
```bibtex
@inproceedings{goldowskydill2025detecting,
  title     = {Detecting Strategic Deception with Linear Probes},
  author    = {Goldowsky-Dill, Nicholas and Chughtai, Bilal and Heimersheim, Stefan and Hobbhahn, Marius},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  pages     = {19755--19786},
  year      = {2025},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v267/goldowsky-dill25a.html},
  note      = {arXiv:2502.03407, there titled ``Detecting Strategic Deception Using Linear Probes''}
}
```

---------------------------------------------------------------------------------------

## 2. Sharkey et al. (2025)

**Title.** "Open Problems in Mechanistic Interpretability". arXiv:2501.16496 (27 Jan
2025, v1). Published in Transactions on Machine Learning Research (TMLR), 2025, Survey
Certification, https://openreview.net/forum?id=91H76m9Z94 (venue confirmed via
OpenReview). 29 authors: Lee Sharkey, Bilal Chughtai, Joshua Batson, Jack Lindsey,
Jeff Wu, Lucius Bushnaq, Nicholas Goldowsky-Dill, Stefan Heimersheim, Alejandro Ortega,
Joseph Bloom, Stella Biderman, Adria Garriga-Alonso, Arthur Conmy, Neel Nanda, Jessica
Rumbelow, Martin Wattenberg, Nandi Schoots, Joseph Miller, Eric J. Michaud, Stephen
Casper, Max Tegmark, William Saunders, David Bau, Eric Todd, Atticus Geiger, Mor Geva,
Jesse Hoogland, Daniel Murfet, Tom McGrath (arXiv order; the TMLR listing puts Saunders
before Michaud). I read arXiv v1; the TMLR text was not compared [UNVERIFIED identical].

### What it says about probes (all in Sec. 2.2 "Concept-based interpretability:
Identifying components for given roles"; txt lines 251-264)
- Sec. 2.2.1 "Concept-based probes": a concept-based probe is a classifier trained to
  predict a concept from another model's hidden representation; needs a labelling
  function; a linear probe localises the concept as a vector. Names two main challenges
  (citing Ravichander et al. 2021 and Belinkov 2022): (1) need for carefully chosen data
  for well-defined concepts, (2) probes detect correlations rather than causal variables.
- Sec. 2.2.2 "Probes need carefully chosen data for well-defined concepts": labelling
  can need substantial human effort; probing can only find concepts already looked for;
  CCS (Burns et al. 2023) is more unsupervised but still needs clear positive/negative
  cases.
- Sec. 2.2.3 "Probes detect correlations, rather than causal variables, in hidden
  activations" (lines 258-262): probes are correlational; an arbitrarily powerful probe
  measures mutual information (cites Hewitt & Liang 2019; Pimentel et al. 2020); a
  successful probe does not show the network uses the concept; probing should only
  generate hypotheses, to be confirmed by causal interventions. Last paragraph (line
  262), the part closest to us: merely correlated activations can be acceptable if the
  correlation generalises to the test distribution, but there is considerable risk of
  spurious correlations because of the high dimensionality of activations; validating
  probes is essential to avoid overfitting, including on out-of-distribution test data;
  and how to use regularisation to get good probe generalisation is called an unanswered
  question.
- Appendix A.1.2 (lines 2711-2719) lists four open questions for this section; Q3 asks
  what regularisation and validation techniques prevent spurious correlations while
  keeping probes generalisable.
- Sec. 2.1.2 (line 185): success of linear probes is cited as support for the weak
  linear representation hypothesis.

### Monitoring (Sec. 3.2 "Using mechanistic interpretability for better monitoring and
auditing of AI systems for potentially unsafe cognition"; lines 303-312)
- Sec. 3.2.1: white-box evaluations are likely feasible today; even shallow,
  correlation-based descriptions could flag concerning cognition; a correlation-based
  method that flags both features recognising deception and mechanisms causing it can
  still help. Sec. 3.2.1a ("Enabling real time monitoring..."): internals could be used
  to passively monitor a deployed system, compared to content moderation; mechanistic
  anomaly detection.
- **The word "probe" is not used in Sec. 3.2.** The monitoring discussion is about
  interpretability/internals in general (SDL latents, anomaly detection). The only place
  a probe-based monitor is pointed to is Sec. 4.1 (governance, line 363), which cites
  Roger (2023) ("coup probes") for building test-time monitors from an incident.
  Goldowsky-Dill et al. 2025 is not cited (it postdates the review).
- No discussion of thresholds, false-positive rates, calibration, class imbalance,
  layer choice for probes, or covariance shrinkage (searched: "threshold", "false
  positive", "calibrat", "imbalanc": no relevant hits).

### Overlap with our findings
- F1, F2, F3, F4: **no overlap found.** The review states problems, not results.
- E8/F2: it explicitly poses probe regularisation for generalisation as open (Sec. 2.2.3
  end; App. A.1.2 Q3). Our shrinkage results can be framed as a partial answer for the
  fixed-FPR monitoring setting. Do not claim the review discusses shrinkage or FPR.
- F3: consistent with its spurious-correlation warning (Sec. 2.2.3), but the review
  attributes the risk to high dimensionality, not to label/token imbalance.

### BibTeX (as given by OpenReview for the TMLR version)
```bibtex
@article{sharkey2025open,
  title   = {Open Problems in Mechanistic Interpretability},
  author  = {Lee Sharkey and Bilal Chughtai and Joshua Batson and Jack Lindsey and Jeffrey Wu and Lucius Bushnaq and Nicholas Goldowsky-Dill and Stefan Heimersheim and Alejandro Ortega and Joseph Isaac Bloom and Stella Biderman and Adri{\`a} Garriga-Alonso and Arthur Conmy and Neel Nanda and Jessica Mary Rumbelow and Martin Wattenberg and Nandi Schoots and Joseph Miller and William Saunders and Eric J Michaud and Stephen Casper and Max Tegmark and David Bau and Eric Todd and Atticus Geiger and Mor Geva and Jesse Hoogland and Daniel Murfet and Thomas McGrath},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2025},
  url     = {https://openreview.net/forum?id=91H76m9Z94},
  note    = {Survey Certification. arXiv:2501.16496}
}
```

---------------------------------------------------------------------------------------

## 3. Hewitt & Liang (2019)

**Title.** "Designing and Interpreting Probes with Control Tasks". John Hewitt, Percy
Liang (Stanford). EMNLP-IJCNLP 2019, pages 2733-2743, Hong Kong. arXiv:1909.03368.

### Definitions (Abstract; Sec. 1; Sec. 2 "Control Tasks"; Sec. 2.3; lines 56-191)
- Control task: defined relative to one linguistic task, with the same input and output
  space; each word *type* is assigned an output sampled independently at random, and
  every token of that type gets that output regardless of context. By construction it
  can only be learned by the probe memorising the type-to-output map.
- Selectivity: linguistic-task accuracy minus control-task accuracy (Figure 2 caption,
  line 119). A good probe has high task accuracy and low control-task accuracy.
- Tasks: English part-of-speech tagging (45 tags) and dependency edge prediction on Penn
  Treebank; representation ELMo (mainly first BiLSTM layer, "ELMo1").

### Main results (Sec. 3.2 "Complexity control", Sec. 3.5 "Results", Sec. 3.6)
- Default MLP probes: POS accuracy 97.3 with control accuracy 92.8, selectivity 4.5.
  Linear probe: 97.2 accuracy, 71.2 control, selectivity 26.0 (Sec. 1 list; Sec. 3.5).
  Dependency: bilinear 89.0 accuracy / 16.7 selectivity vs MLP-1 92.3 / -0.7.
- Complexity controls studied (Sec. 3.2): rank / hidden-size constraint, dropout, number
  of training examples, L2 weight decay, early stopping.
- Which helped (Sec. 3.5 "How hard is it to find selective probes?", lines 374-392;
  Figure 4 caption): all except dropout and early stopping. Small hidden size (10 for
  POS, 50 for dependencies) gives selectivity at little accuracy cost; fewer training
  examples helps for POS but costs accuracy for dependencies; the right weight decay
  works, especially for dependencies. Dropout (the most popular) does not consistently
  give selective MLP probes; early stopping has little effect on POS but helps MLP
  dependency probes. They note no method worked across a broad hyperparameter range.
  (The text says "6 methods" in one sentence while listing five; cite five.)
- Sec. 3.2 (line 227): regularising only to reduce the train/test generalisation gap is
  insufficient if selectivity is the goal.
- Sec. 3.6: all probe families are over-parameterised at defaults; linear/bilinear are
  the most selective.
- Sec. 4 "Selectivity Differences Confound Layer Comparisons": ELMo1 has slightly higher
  POS accuracy than ELMo2 (97.2 vs 96.6) but ELMo2 is far more selective (31.4 vs 26.0);
  alternative hypothesis that probes use word identity, more accessible in ELMo1.

### Thresholds / imbalance
- **Nothing on decision thresholds, FPR, calibration, or class/token imbalance.**
  Multi-class accuracy only. Searched "threshold", "imbalanc", "calibrat", "false
  positive", "precision", "recall": no hits. The only label-distribution remark is
  footnote 2 (line 160): control outputs for POS are sampled from the empirical tag
  distribution so that label marginals are similar, and the exact distribution is said
  not to be crucial.

### Overlap with our findings
- F1, F2, E8: **no overlap found** (no thresholds, no covariance shrinkage; weight decay
  and training-set size are studied only for selectivity of multi-class probes).
- F3: related in spirit only. Their point is that a probe can score well by reading
  word identity rather than the property; our F3 is a probe direction following an
  answer-token imbalance. Different mechanism (memorisation capacity vs label/token
  confound in a zero-capacity difference-of-means probe). No overlap in result.
- F4: related in spirit only. Sec. 4 says layer comparisons by accuracy are confounded
  by how accessible word identity is at each layer. No thresholded-recall result.

### BibTeX (ACL Anthology)
```bibtex
@inproceedings{hewitt-liang-2019-designing,
  title     = {Designing and Interpreting Probes with Control Tasks},
  author    = {Hewitt, John and Liang, Percy},
  booktitle = {Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing ({EMNLP}-{IJCNLP})},
  month     = nov,
  year      = {2019},
  address   = {Hong Kong, China},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/D19-1275/},
  doi       = {10.18653/v1/D19-1275},
  pages     = {2733--2743}
}
```

---------------------------------------------------------------------------------------

## 4. Belinkov (2022)

**Title.** "Probing Classifiers: Promises, Shortcomings, and Advances". Yonatan Belinkov
(Technion). Computational Linguistics 48(1):207-219, March 2022 (a "Squib"; accepted
8 Sep 2021). doi:10.1162/coli_a_00422.

### Structure
1 Introduction; 2 The Probing Classifiers Framework; 3 Promises; 4 Shortcomings and
Advances; 5 Summary.

### Shortcomings listed (Sec. 4 subsection names, exactly)
- 4.1 "Comparisons and Controls": how to interpret a probing score; majority baselines,
  simpler-representation baselines, random baselines, skylines; Hewitt & Liang control
  tasks and selectivity; Pimentel et al. control functions; Ravichander et al. control
  datasets.
- 4.2 "Which Classifier to Use?": probe expressivity; simple vs complex probes; MDL
  probing (Voita & Titov); accuracy-complexity trade-off (Pimentel et al. 2020a);
  parameter-free probes.
- 4.3 "Correlation vs. Causation": probe shows correlation, not use by the model;
  interventions (Giulianelli et al.; Elazar et al. amnesic probing; Feder et al.).
- 4.4 "Datasets vs. Tasks": datasets are imperfect proxies for tasks; the effect of the
  original dataset and of the probing dataset (its size, composition, and so forth) is
  said to be not well studied, and more careful investigations are called for.
- 4.5 "Properties Must Be Pre-defined": need annotated data for a pre-chosen property.
- Sec. 5 Summary: absolute claims about representation quality are hard; relative claims
  are possible with better controls and metrics.

### Dataset artefacts / class imbalance / thresholds
- **Class imbalance: not discussed** (the word does not occur). Majority baselines are
  mentioned once in 4.1 as a comparison point (line 211).
- **Dataset artefacts: not discussed under that name** (no "artifact"/"artefact").
  The nearest material is Sec. 4.4 (probing-dataset composition not well studied) and
  the Ravichander et al. control-dataset result in 4.1 (a probe can learn a property
  that is not discriminative for the original task).
- **Thresholds, FPR, calibration: not discussed** (no hits).

### Overlap with our findings
- F1, F2, F4, E8: **no overlap found.**
- F3: no overlap in result; Sec. 4.4 is a citable statement that the effect of probing
  dataset composition is under-studied, which F3 addresses for one specific case.
  Do not cite Belinkov for class imbalance or artefacts specifically.

### BibTeX (ACL Anthology)
```bibtex
@article{belinkov-2022-probing,
  title     = {Probing Classifiers: Promises, Shortcomings, and Advances},
  author    = {Belinkov, Yonatan},
  journal   = {Computational Linguistics},
  volume    = {48},
  number    = {1},
  month     = mar,
  year      = {2022},
  address   = {Cambridge, MA},
  publisher = {MIT Press},
  url       = {https://aclanthology.org/2022.cl-1.7/},
  doi       = {10.1162/coli_a_00422},
  pages     = {207--219}
}
```

---------------------------------------------------------------------------------------

## Summary of what remains unverified
- Goldowsky-Dill: all figure-only numbers (Fig. 11 probe-type bars, Fig. 12 layer sweep,
  Fig. 13 lambda sweep range and optima); the exact per-dataset recall at 1% FPR (text
  and Table 3 disagree for Roleplaying); the lambda parametrisation (code only); whether
  the ICML camera-ready text equals arXiv v1.
- Sharkey: whether the TMLR text equals arXiv v1.
- Belinkov / Hewitt & Liang: nothing material; "no discussion of X" claims rest on
  keyword search plus a full read of the relevant sections.
