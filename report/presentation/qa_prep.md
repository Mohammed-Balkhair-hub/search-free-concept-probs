# Q&A prep: How Much Shrinkage?

Two minutes of questions after the talk. Each question goes to whoever owns that part:

- **Saeed:** data, splits, gates, transfer.
- **Turki:** thresholds, metrics, logistic baselines.
- **Mohammed:** estimators, shrinkage, fixed λ, layers, model size.

Keep each answer to two or three sentences, then stop. Every number here is from the final report draft.

---

### 1. Why not just always use `cvlr`? (Mohammed)

You can, and it wins, so we recommend it when the last points of recall matter. Our point is *why* it wins. It's the amount of regularisation, not the logistic loss or the search itself: at its best λ, the closed form is within 0.002 AUROC of `cvlr` in all 14 rows. Even `cvlr` is three times over its false-alarm promise when θ is set on its fitting data, so the threshold rule matters whichever estimator you pick.

### 2. Isn't λ = 0.1 overfit to the pilot cell? (Mohammed)

It was chosen on the pilot cell after looking at test results. We say so, and the pilot cell isn't counted as evidence. The 12 confirmation rows and the pass rule were written down before we ran them. It passed on all 5 AI-risk rows, beat the formula but not `cvlr` on hallucination data, and didn't help consistently on persona. That's why we call one constant a compromise.

### 3. Why only Qwen? (Saeed)

We had one 8 GB GPU, and three sizes of one family let us vary size without also changing the tokenizer and the training recipe. It's a stated limitation. The tokenizer matters here: Qwen splits " (A)" into `(`, `A`, `)`, which is why AI-risk probes read the same bracket for both answers. Another family could change that.

### 4. Are these directions causal? (Saeed)

No. They're readable, but we didn't show the model uses them, and the causal check from the midterm plan was dropped. The gates are correlational too: they catch leaks such as answer length and probes that fit random labels. They don't prove the model relies on the direction.

### 5. Why a 2% false-positive rate? (Turki)

A deployed monitor is budgeted by false alarms, so we fixed one operating point before seeing any result. With about 200 negatives in the threshold split, the 98th percentile is still estimable; its expected false-positive rate on new data is about 0.025, which is the 0.025–0.030 we see. Goldowsky-Dill et al. use 1% for deception probes. We didn't test other rates, so we don't claim the multiples carry over unchanged.

### 6. Does this hold for bigger models? (Mohammed)

We tested 0.5B, 1.5B and 7B. On AI-risk concepts the closed form trails `cvlr` at every size: 0.892 against 0.921, 0.958 against 0.980, and 0.965 against 0.985. The fixed λ matched `cvlr` on all 10 MWE confirmation rows, including both 7B layers. Three sizes aren't enough to claim a trend, and nothing above 7B was tested.

### 7. Why do the seeds share splits across concepts? (Saeed)

Each 1,000-item concept is split by item index, so for a given seed every such concept gets the same split. That's why one 2% Yes/No imbalance hit all 25 persona concepts at once. We treat the concept as the unit, with intervals over concepts, and list "three shared splits" as a limitation: seed-to-seed variation isn't independent evidence.

### 8. Logistic loss vs LDA: aren't they different methods? (Turki)

Both produce one direction, and both have a regularisation knob that moves them along the same axis. A strong L2 penalty pulls logistic regression towards the mean difference, and a weak one lets it fit the training rows. E8 shows that the loss isn't what matters: at its best λ, closed-form LDA is within 0.002 AUROC of tuned logistic regression everywhere.

---

### If a question has no owner

Whoever is closest answers in one sentence, and Mohammed adds to it if needed. If you don't know, say "we didn't test that". Don't guess.
