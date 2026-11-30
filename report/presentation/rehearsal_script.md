# Rehearsal script: How Much Shrinkage?

CS 394E final presentation, Monday 7 December 2026. **8:00 talk + 2:00 questions, strict.** Pace: 130 words per minute. Planned total: 8:00.

How to use it: rehearse your own block alone with a timer, then all three together. The clock on each slide is where you should be when the slide ends. In the deck, press **N** to show these notes under the slides.

| Block | Speaker | Slides | Planned | Words | Spoken at 130 wpm |
|---|---|---|---|---|---|
| 1 | Saeed Asiri | 1–6 | 0:00–2:40 (160 s) | 340 | 2:36 |
| 2 | Turki AlSuhaibani | 7–9 | 2:40–5:20 (160 s) | 348 | 2:40 |
| 3 | Mohammed Balkhair | 10–14 | 5:20–8:00 (160 s) | 344 | 2:38 |

**Total: 1032 words, 7:56 spoken at 130 wpm, against 8:00 planned.**

## Block 1: Saeed Asiri (0:00–2:40): The puzzle, the setup, and two traps

340 words ≈ 2:36 at 130 wpm.

### Slide 1: Title  ·  ends at 0:05  ·  5 s  ·  11 words

`[SAEED — 0:00–0:05]`

We are Mohammed, Turki and Saeed. Our question: how much shrinkage?

### Slide 2: The method  ·  ends at 0:40  ·  35 s  ·  77 words

`[SAEED — 0:05–0:40]`

[step 1] Every example is a question and an answer. We read the model at the last token.
[step 2] The text flows through all twenty-eight layers of Qwen.
[step 3] At layer eighteen we take the vector at that token: fifteen hundred and thirty-six numbers.
[step 4] Do this for hundreds of labelled examples, and you get two clouds.
[step 5] Building one needs a layer, a direction and a threshold. Everyone reports how well it ranks. We asked how well it works as an alarm.

### Slide 3: The puzzle  ·  ends at 1:00  ·  20 s  ·  46 words

`[SAEED — 0:40–1:00]`

So a probe is a smoke alarm. It runs on every request and promises a false-alarm rate, say two percent. Papers rate probes by AUROC, which ignores the threshold. Two probes: zero point nine seven three and zero point nine nine one. Which would you deploy?

### Slide 4: Our question  ·  ends at 1:25  ·  25 s  ·  52 words

`[SAEED — 1:00–1:25]`

Our question: does the amount of regularisation decide how good an alarm a probe is? Three Qwen sizes, forty concepts in two families. Persona answers end in Yes or No, so the probe reads the answer itself. AI-risk answers end in a bracket, the same token for both. Plus two hallucination datasets.

### Slide 5: Trap 1  ·  ends at 1:50  ·  25 s  ·  50 words

`[SAEED — 1:25–1:50]`

Our gates caught the first trap. In HaluEval-QA, hallucinated answers are usually longer. Nine surface features, with no model at all, score zero point nine eight four. Our probe scores zero point nine nine six. It is mostly a length detector. Our surface gate rejects this dataset on every seed.

### Slide 6: Trap 2  ·  ends at 2:40  ·  50 s  ·  104 words

`[SAEED — 1:50–2:40]`

The second trap was our own midterm mistake. We blamed mass-mean for being weak. It was our split. The probe reads the Yes or No token. A balanced split has two hundred and fifty Yes-matching items out of five hundred. Our seeds had two fifty, two forty-one and two fifty-seven. Mass-mean scores zero point nine on the balanced split, and zero point six eight seven and zero point six seven six on the others. Covariance-corrected probes do not move. AI-risk, which reads the same token for both answers, is the control. Covariance correction protects against that trap. But how much correction is right? Turki.

## Block 2: Turki AlSuhaibani (2:40–5:20): Finding 1: same ranking, different alarm

348 words ≈ 2:40 at 130 wpm.

### Slide 7: Finding 1  ·  ends at 3:30  ·  50 s  ·  109 words

`[TURKI — 2:40–3:30]`

Thanks, Saeed. Every probe we compare sits on one axis. The knob is lambda: how much we shrink the covariance. At lambda one, we ignore it. That is mass-mean, which falls for Saeed's token trap. At lambda zero, we trust it fully. That is plain LDA. It fits its training rows too well, because we have more dimensions than rows. Ledoit-Wolf and OAS pick lambda by formula. At a thousand rows, it is tiny: zero point zero zero zero two to zero point zero one six. CV-LR is logistic regression tuned per concept, and Copy-LR copies one penalty, thirty. Their penalty plays the same role. Remember the grey point.

### Slide 8: Finding 1  ·  ends at 4:35  ·  65 s  ·  140 words

`[TURKI — 3:30–4:35]`

Now, Saeed's puzzle. On the left, AUROC. LW, OAS and CV-LR are within zero point zero one eight on persona, and zero point zero two two on AI-risk. A tie. On the right, what the alarm user sees: the real false-alarm rate on new data. The dashed line is the two percent promise. With the threshold on a separate split, every probe lands between two point five and three percent. Fine. Set it on the fitting data, and the tie breaks. LW fires on forty-two percent of harmless inputs: twenty-one times the promise. OAS ten times. CV-LR three times. AI-risk: twelve, twelve, three. So probe A fires on forty-two percent, probe B on six point eight. Why? The less a probe is regularised, the better it separates its own fitting rows. A threshold set there lands in the wrong place.

### Slide 9: Finding 1  ·  ends at 5:20  ·  45 s  ·  99 words

`[TURKI — 4:35–5:20]`

You might say: just use a separate threshold split. We do. Even then, the tie breaks. This is recall at two percent false alarms. Persona: LW zero point eight three three, OAS zero point nine one four, CV-LR zero point nine two seven. AI-risk: LW zero point seven six nine, OAS zero point seven six five, CV-LR zero point eight seven four. A spread of zero point zero two two in AUROC becomes zero point one zero nine in recall. So why does the closed-form probe fall behind on AI-risk, and can we fix it without a search? Mohammed.

## Block 3: Mohammed Balkhair (5:20–8:00): Finding 2, the test, what didn't work, takeaways

344 words ≈ 2:38 at 130 wpm.

### Slide 10: Finding 2  ·  ends at 6:05  ·  45 s  ·  97 words

`[MOHAMMED — 5:20–6:05]`

Thanks, Turki. Here is why. We grew the fitting rows from fifty to a thousand. On AI-risk, CV-LR keeps learning: recall from zero point seven five two to zero point eight seven four. OAS barely moves: zero point seven three eight to zero point seven six five. The gap is zero point one zero nine, and CV-LR wins on fourteen of fifteen concepts. The cause is the formula. As data grows twenty times, its lambda falls from zero point two three to zero point zero one six. More data, less regularisation. On persona, the two stay close.

### Slide 11: Finding 2  ·  ends at 6:25  ·  20 s  ·  42 words

`[MOHAMMED — 6:05–6:25]`

Is it the search? No. Copy-LR uses one penalty, copied and never tuned. On AI-risk it matches CV-LR: zero point nine seven nine against zero point nine eight zero. The formula picks lambda to estimate the covariance, not to separate new data.

### Slide 12: The test  ·  ends at 7:05  ·  40 s  ·  88 words

`[MOHAMMED — 6:25–7:05]`

We tested it. We replaced the formula with one fixed lambda, zero point one, chosen on a pilot cell. Then we fixed twelve confirmation rows and the pass rule, before running them. On AI-risk, the fixed lambda beats the formula in five of five rows, and comes within zero point zero two AUROC of CV-LR in all five. On hallucination data it beats the formula but stays behind CV-LR. On persona it does not help consistently. Better than the formula in nine of twelve, matching CV-LR in ten.

### Slide 13: The test  ·  ends at 7:20  ·  15 s  ·  33 words

`[MOHAMMED — 7:05–7:20]`

But one constant is a compromise. The best lambda differs by family. At its best lambda, the closed form is within zero point zero zero two of CV-LR. A per-concept search still wins.

### Slide 14: Lessons  ·  ends at 8:00  ·  40 s  ·  84 words

`[MOHAMMED — 7:20–8:00]`

What did not work. Probes do not transfer between the two hallucination datasets: AUROC drops to zero point five one to zero point six eight. And the fixed lambda does not replace the search. If you deploy a probe: set the threshold on rows it was not fitted on. With a few hundred rows or more, do not let a covariance formula pick the shrinkage. Balance the answer token, or correct for covariance. And report recall at your false-alarm rate, per family. Thank you.
