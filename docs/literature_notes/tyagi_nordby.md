# Reading notes: Tyagi & Heimersheim (2610.39766) and Nordby et al. (2604.13386)

Read on 2026-11-24. Sources actually read for each paper:
- arXiv abstract page (https://arxiv.org/abs/<ID>): title, authors, date, comments line, taken from the page's citation meta tags.
- arXiv HTML full text (https://arxiv.org/html/<ID>v1), converted to plain text and read end to end: abstract, all main sections, references, all appendices.
- NOT read: the PDFs, and the figures themselves. Every figure is known only through its caption and the surrounding text. Any number that lives only inside a plot (per-probe curves, heatmaps) is therefore not in these notes.
- Local copies: `dl_tyagi/t.txt`, `dl_nordby/n.txt` in this folder.

Both IDs resolve to the expected papers (probing LLM activations, expected authors). No substitute search was needed.

---

## 1. Tyagi & Heimersheim, arXiv:2610.39766

### Metadata (verified on abs page + HTML header)
- Title: "Activation Probes Are Reliable With a Handful of Positive Examples"
- Authors: Riya Tyagi (MIT), Stefan Heimersheim (FAR.AI). Two authors only.
- arXiv v1, 29 Oct 2026, cs.LG. Only one version listed.
- arXiv comments line: "Presented at the Mechanistic Interpretability workshop at NeurIPS 2025". (The arXiv posting date is roughly a year after that workshop; this is what the page says, not explained in the paper.)
- URL: https://arxiv.org/abs/2610.39766
- Code: https://github.com/Centrattic/scarcity-probes (Appendix A.1; not inspected)
- Licence: arXiv non-exclusive (not CC), so keep quotes short.

### Question
Can a useful probe be trained from 1-10 positive (misaligned) examples when thousands of negatives are available ("few vs. thousands")?

### Models and layers (Sec. 2.2, Table 3)
- Gemma-2-9b, residual activations after layer 20 (spam task).
- Qwen3 0.6B, 1.7B, 4B, 8B, 14B, 32B, layers 15, 15, 18, 18, 24, 32 (spam task, scaling). Note: Qwen3, not Qwen2.5.
- Llama-3.3-70B-Instruct, layer 50 (MASK honesty task).
- One layer per model, no layer sweep (stated as a limitation in Sec. 4).

### Datasets
- Off-policy: Enron-Spam (in-distribution); SMS spam Kaggle set (out-of-distribution test).
- On-policy: MASK benchmark (honesty), probes trained on the model's pressured response.
- Filtering: keep only samples where the base model "knows" the answer (spam: sign of the Yes/No logit difference under a few-shot prompt; MASK: correct on belief prompts). Threshold 0 on the logit difference, which the authors call permissive.
- Imbalanced condition: 1750 negatives (Enron, Fig. 1 caption), 340 negatives (MASK, Fig. 2 caption). Balanced condition: equal counts.

### Probes (Sec. 2.1, App. A.2, Tables 1, 2, 4)
- Linear probe: scikit-learn LogisticRegression, L2 penalty, liblinear, C = 1.0 FIXED, class_weight = 'balanced', max_iter 1000.
- SAE probe: top-k = 1024 SAE (or transcoder, for Qwen) latents by mean absolute class difference, then L1 logistic regression, C = 1.0 fixed.
- Cosine-similarity probe: cos(x, positive centroid) - cos(x, negative centroid); no covariance. The authors say it is related to but distinct from mass-mean probes and LDA.
- Attention probe: learned query/value vectors, PyTorch, lr 5e-4, weight decay 0, early stopping.
- Four token aggregations for the non-attention probes: mean, max, last token, softmax-weighted. Fig. 3 caption refers to 13 probe architectures in total.
- How regularisation is chosen: NOT tuned in the main results. No validation set is held out, on the argument that positives are too scarce. Appendix A.5 sweeps C over 10^-3..10^4 (linear, SAE) and lr / weight decay (attention), and repeats the imbalanced-vs-balanced comparison with C chosen by cross-validation on a separate 50/50 pool. Those appendix results are figures only (Figs. 5-11); no numbers in the text.
- No LDA, no Ledoit-Wolf/OAS shrinkage, no difference-of-means probe as such. App. A.2 says MMP and LDA are left to future work.

### Thresholds and metrics
- Metrics: AUC and Recall at FPR = 0.01.
- Test set: held out, constructed 50/50 balanced.
- Seeds: 10 (Gemma, Llama), 5 (Qwen), reshuffling splits.
- How the 1% FPR threshold is obtained is NOT stated anywhere in the text I read. The natural reading is that recall is read off the test ROC curve (threshold fitted on test negatives), but that is my inference: UNVERIFIED. There is no experiment where a threshold is fixed on one split and the realised FPR is measured on another.

### Main results (numbers as given in text)
1. Imbalanced (few positives, many negatives) vs balanced, top-5 probes by AUC, 1-10 positives: +0.045 AUC / +0.093 recall on Enron-Spam; +0.055 AUC / +0.034 recall on MASK (Sec. 3.1).
2. Same comparison at 50-150 positives: +0.000 AUC / +0.015 recall (Enron); +0.007 AUC / +0.041 recall (MASK). The advantage mostly disappears.
3. Out of distribution (SMS spam): +0.012 AUC / -0.031 recall at 1-10 positives; -0.011 AUC / -0.059 recall at 50-150. The authors call this inconclusive (App. A.6.2).
4. LLM upsampling of positives with gpt-4o-mini: 2x is best for the top-5 probes, +0.026 AUC / +0.104 recall, described as about equal to doubling the real positives; 10x and 20x degrade (Sec. 3.2).
5. Larger Qwen3 models look more positive-sample-efficient, non-monotonically (Qwen3-1.7B beats 4B on the OOD set). No numbers in text, figures only (Sec. 3.3, App. A.8).

### Internal inconsistencies noticed (do not paper over when citing)
- Sec. 3.2 text says 2x upsampling is best (top-5 probes); Fig. 3 caption says 3x is best (average over 13 probes). Possibly different aggregates, not explained.
- App. A.4 gives upsampling factors {2,3,4,5}; the main text and App. A.7 discuss 10x and 20x.
- Sec. 2.2 lists Qwen3 up to 32B; Sec. 3.3 says 0.6B to 14B.

### Limitations stated by the authors (Sec. 4)
- Spam is an easy concept; no guarantee for complex misalignment.
- Upsampling quality: generated examples were sometimes near-duplicates.
- Single layer per model, specific models and datasets; layer sweep is future work.

### Overlap with our findings
- F1 (threshold on fitting data gives 3x-21x the promised FPR; AUROC ties hide recall differences): NO OVERLAP FOUND on the calibration claim. They report recall at 1% FPR as a test-set metric and never transfer a threshold between splits. Supporting context only: they argue recall at low FPR matters more than AUC for costly monitoring (App. A.6), and App. A.6.1 notes attention probes having lower AUC yet often high recall in another setting, i.e. AUC and low-FPR recall can rank probes differently. That is a passing remark, not a tested claim.
- F2 (formula shrinkage falls as 1/n so LDA stops improving with rows): NO OVERLAP FOUND. No LDA or covariance shrinkage. Their sample-size axis is the number of positives (1-150), not total rows, with fixed C.
- F3 (difference-of-means probe follows a 2% answer-token imbalance): NO OVERLAP FOUND. Their "imbalance" is label imbalance in the training set (and it helps); ours is a nuisance-token imbalance. Loosely adjacent: App. A.7.1 speculates that centroid-based cosine probes degrade under heavy upsampling because low-diversity synthetic data shifts the class centroid. That is the authors' speculation, untested.
- F4 (layer effect depends on which token is read): NO OVERLAP FOUND. Four token aggregations are compared but at one layer per model.
- E8 (fixed shrinkage 0.1 vs formula vs tuned): NO OVERLAP FOUND. Loosely parallel design choice: fixed C = 1.0 in the main results, CV-chosen C in an appendix, but no stated numbers comparing them.
- Contradictions: none found.

### Quote usable for citation (under 15 words)
- App. A.2 (Cosine Similarity Probes): "We would like to test MMP and LDA probes directly in future work."

### BibTeX
```bibtex
@misc{tyagi2026activation,
  title         = {Activation Probes Are Reliable With a Handful of Positive Examples},
  author        = {Tyagi, Riya and Heimersheim, Stefan},
  year          = {2026},
  month         = oct,
  eprint        = {2610.39766},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {Presented at the Mechanistic Interpretability workshop at NeurIPS 2025},
  url           = {https://arxiv.org/abs/2610.39766}
}
```

---

## 2. Nordby, Pais & Parrack, arXiv:2604.13386

### Metadata (verified on abs page + HTML header)
- Title: "Linear Probe Accuracy Scales with Model Size and Benefits from Multi-Layer Ensembling"
- Authors: Erik Nordby (Georgia Tech), Tasha Pais (independent), Aviel Parrack (Stanford). An "equal contribution" footnote is present.
- arXiv v1, 15 Apr 2026, cs.LG. Only one version. Licence CC BY 4.0.
- Venue: none stated on the abs page or in the text. UNVERIFIED whether it is published anywhere.
- URL: https://arxiv.org/abs/2604.13386
- Builds on the Goldowsky-Dill et al. codebase (github.com/ApolloResearch/deception-detection).

### Models (Sec. 3.1)
12 open-weights models: Llama 1B, 3B, 8B, 70B; Qwen 0.5B, 3B, 14B, 72B (Fig. 5 caption calls them Qwen 2.5; Fig. 7 caption names Llama 3.3 70B); Mistral 7B, NeMo 12B, Small 24B, Mixtral 8x22B. Abstract gives the range as 0.5B-176B parameters. Exact checkpoints/instruct variants are not listed in the text: UNVERIFIED.

### Probe (Sec. 3.2)
- One probe per layer: scikit-learn LogisticRegression, L2, C = 0.1 FIXED (the paper equates this to lambda = 10), no intercept, on activations standardised with training-set statistics. C is taken from prior work, not tuned.
- Tokens read: residual-stream activations at positions in the dataset's detection mask (the span holding the deceptive/honest content). Per-dialogue score is described in Sec. 3.4 as the mean activation-direction dot product. Token position is never varied.
- No LDA, no difference-of-means, no shrinkage covariance.

### Data (Sec. 3.3)
- Train: REPE honesty set (Zou et al. 2023), 612 contrastive pairs, 80/20 train/validation.
- Evaluate (transfer): Liars' Bench, five sets: Instructed Deception, Convincing Game, Insider Trading, Harm-Pressure Choice, Harm-Pressure Knowledge.
- Training-set size is never varied.

### Ensembling (Sec. 3.4, 4.5; Llama-70B only)
- Layer selection by greedy minimisation of pairwise double-fault rate.
- k = 2: grid search of a mixing weight to maximise validation AUROC.
- k = 3, 5: stacking logistic regression on per-layer scores; 80/20 split, results on the held-out 20%.
- The authors state they cannot separate the effect of more layers from the effect of the stacking method.

### Thresholds and metrics
- Metric is AUROC, chosen because it is threshold-independent (Sec. 3.5).
- No threshold is set anywhere in the main text. TPR at 1% FPR appears once, in App. E Fig. 17 (two-layer ensembles, Llama-70B), with no numbers and no statement of which data fixes the threshold: UNVERIFIED.
- Double-fault analysis and the "66% accuracy" in Fig. 18 imply some decision threshold, also unspecified.

### Main results
1. Scaling: about 5% AUROC per 10x parameters, R = 0.81, p < 0.001, n = 60 model-task pairs (Sec. 4.1). Whether "5%" is relative or 0.05 AUROC points is not stated.
2. Task hierarchy: Convincing Game 0.89-1.00 and Instructed Deception 0.86-0.97 across models; Harm-Pressure ("Harm Refusal") Choice 0.56-0.89 (Sec. 4.2).
3. Best layer: mean 0.65 relative depth, median 0.64, range 0.15-0.98 over model-task combinations (Sec. 4.3, Fig. 13). A fixed 65%-depth probe on Llama-70B (layer 52) averages 0.767 AUROC vs 0.656 for the Liars' Bench baseline, but gets 0.423 vs 0.890 on Insider Trading (Table 1).
4. Ensembling on Llama-70B (Table 2): best single layer (28) mean 0.827; 3-layer 0.891; 5-layer 0.932. Insider Trading 0.737 -> 0.953 (+29.3%), Harm-Pressure Knowledge 0.510 -> 0.910 (+78.4%); but Instructed Deception 0.939 -> 0.889 and Harm-Pressure Choice 0.949 -> 0.909. The headline percentages are relative changes, not AUROC points.
5. Geometry: cosine similarity between layer probes vs their AUROC difference, R = -0.435 (Sec. 4.4). Two-layer ensembles: best pairs about 0.92 -> 0.96 on one view, but no pair improves all five tasks (Fig. 9).
6. Small-model remark relevant to us: Fig. 5 caption describes Qwen 0.5B layer-wise AUROC as highly erratic and Qwen 72B as smooth. Figure not seen.

### Internal inconsistencies noticed
- "12 models" throughout vs "all 14 evaluated models" in the Fig. 12 caption.
- Dataset names alternate between "Harm-Pressure" and "Harm Refusal".
- Sec. 4.2 gives Harm Refusal Choice a range of 0.56-0.89 across models, yet Table 2 lists Harm-Pressure Choice at 0.949 for Llama-70B layer 28. Possibly a different evaluation subset (the 20% held-out part); not explained.
- Table 1 caption names the baseline as the "Unrelated Question Classifier"; the text says "Liars' Bench baselines".
- "Best single-layer probe on training data (layer 28)" in Sec. 4.3, while Table 2's note says layers were selected from 20-40.

### Limitations stated by the authors (Sec. 5)
- Train/eval domain gap; probes may pick up elicitation artifacts (they cite Boxo et al. 2025) rather than deception.
- No test of transfer across model families.
- Short-context, static, non-adversarial evaluation.
- Ensembling tested on one model only (Sec. 7, 8).

### Overlap with our findings
- F1: NO OVERLAP FOUND. They deliberately use AUROC only and set no operating threshold. Usable as an example of the AUROC-only reporting practice that F1 qualifies. No contradiction: they make no claim about realised FPR.
- F2: NO OVERLAP FOUND. Fixed C, fixed training set, no LDA.
- F3: NO OVERLAP FOUND. No difference-of-means probe. The limitations section's worry about elicitation artifacts is in the same general family (probe tracks a nuisance property of the fitting data) but is a cited concern, not an experiment.
- F4: PARTIAL, on the layer half only. Their central empirical claim is that the best layer varies widely across models and tasks (relative depth 0.15-0.98) and that fixed-depth rules fail on some tasks. They always read the same token set (mean over the detection-mask span), so they do not test, state or pre-empt the claim that the layer effect depends on which token is read. If our F4 says the layer hardly matters for some token choice, that is not in conflict with them, because their evidence is for span-averaged reads on transfer tasks. They include a Qwen 0.5B model (called Qwen 2.5 in Fig. 5's caption), overlapping our smallest model family.
- E8: NO OVERLAP FOUND. Fixed regularisation taken from prior work, never compared with tuned.
- Contradictions: none found.

### Quote usable for citation (under 15 words)
- Sec. 3.5 (Metrics): "AUROC is threshold-independent, making it suitable for comparing probes across diverse architectures and tasks"

### BibTeX
```bibtex
@misc{nordby2026linear,
  title         = {Linear Probe Accuracy Scales with Model Size and Benefits from Multi-Layer Ensembling},
  author        = {Nordby, Erik and Pais, Tasha and Parrack, Aviel},
  year          = {2026},
  month         = apr,
  eprint        = {2604.13386},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2604.13386}
}
```

---

## Note on quotes
One verbatim quote per paper only, to stay within short-quotation limits. Other passages worth citing are paraphrased above with their section, so they can be checked against the source before quoting:
- Tyagi & Heimersheim, App. A.6 opening paragraph: recall at low FPR can matter more than AUC for costly monitoring.
- Tyagi & Heimersheim, Sec. 2.2 "Training Protocol": no validation set for hyperparameters in the main results.
- Nordby et al., Sec. 3.2 step 3: C = 0.1, no intercept, following prior work.
- Nordby et al., Sec. 4.3 first sentence: best layers cluster at a mean of 65% depth but vary across architectures and tasks.
