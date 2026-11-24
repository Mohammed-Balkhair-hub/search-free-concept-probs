# Shrinkage intensity in Ledoit-Wolf (2004) and Chen et al. (2010): notes from the text

Read 2026-11-24. Everything below is from the paper text unless tagged **[derivation]** (mine, not in the paper) or **[unverified]**.

## Sources actually read

| Paper | Copy read | Status |
|---|---|---|
| Ledoit & Wolf | Preprint dated February 2001, http://www.ledoit.net/ole1a.pdf (43 pp.) | read in full (body), appendix skimmed |
| Ledoit & Wolf | Published layout, JMVA 88 (2004) 365-411, copy at http://perso.ens-lyon.fr/patrick.flandrin/LedoitWolf_JMA2004.pdf | key passages cross-checked; theorem/lemma/equation numbers (Thm 2.1, eq. 5, 9, 14, Thm 3.1-3.4) are the same as the preprint. Section numbering in Sec. 4 differs (see below). |
| Chen, Wiesel, Eldar & Hero | arXiv:0907.4698v1 (27 Jul 2009, 28 pp., only version on arXiv) | read in full (body), appendix skimmed |
| Chen et al. | Published IEEE TSP version | **[unverified]** not obtained (author copy at cs.huji.ac.il refused connection). Equation numbers below are arXiv v1 numbers. scikit-learn cites "Eq. 23" for the OAS formula with the same content, which suggests the numbering carried over, but I did not see the IEEE text. |
| scikit-learn | `sklearn/covariance/_shrunk_covariance.py` and `_empirical_covariance.py`, `main` branch (version string 1.10.dev0) | read |

## 1. Ledoit & Wolf (2004)

### Setting and assumptions
- Data: X is p x n, n iid observations on p variables with mean zero (stated as an assumption) and covariance Sigma (Sec. 2; again Sec. 3.1).
- Sample covariance S = X X^t / n (Sec. 2). No mean subtraction, divisor n. The paper does not discuss an estimated mean.
- Norm: ||A||^2 = tr(A A^t)/p, i.e. squared Frobenius norm divided by p (Sec. 2; Definitions 1-2 in Sec. 3.1). Inner product <A1,A2> = tr(A1 A2^t)/p.
- Distribution-free. Sec. 2.1: no specific distribution, but finite fourth moments needed so that beta^2 and delta^2 are finite. For the asymptotic results (Sec. 3.1): Assumption 1, p_n/n <= K1 (bounded ratio, no need to converge, p may stay fixed); Assumption 2, average eighth moment of the rotated variables y bounded; Assumption 3, a condition that products of uncorrelated variables are (on average, in the limit) uncorrelated, satisfied for normal or elliptical data.

### Objective and oracle (finite sample), Sec. 2.1
Four scalars: mu = <Sigma, I> = tr(Sigma)/p; alpha^2 = ||Sigma - mu I||^2; beta^2 = E||S - Sigma||^2; delta^2 = E||S - mu I||^2.

- Lemma 2.1: alpha^2 + beta^2 = delta^2.
- Theorem 2.1, eq. (4): minimise E||Sigma* - Sigma||^2 over nonrandom rho1, rho2 subject to Sigma* = rho1 I + rho2 S.
- Solution, eq. (5): Sigma* = (beta^2/delta^2) mu I + (alpha^2/delta^2) S.
- Minimum risk, eq. (6): E||Sigma* - Sigma||^2 = alpha^2 beta^2 / delta^2.
- In the proof the problem is reparametrised (eq. 7) as Sigma* = rho nu I + (1 - rho) S; optimal nu = mu and optimal rho = beta^2/(alpha^2 + beta^2) = beta^2/delta^2.
- Text after the proof: mu I is called the shrinkage target and beta^2/delta^2, the weight on mu I, the shrinkage intensity. Eq. (9): the percentage relative improvement in average loss (PRIAL) over S equals beta^2/delta^2 too.

So the oracle intensity (weight on the scaled identity) is

    rho* = beta^2 / delta^2 = E||S - Sigma||^2 / E||S - mu I||^2.

Note the oracle optimises the target scale as well; the optimal scale is the true mu = tr(Sigma)/p, and the feasible estimator replaces it by m = tr(S)/p.

### Estimator, Sec. 3.3
- Lemma 3.2: m_n = <S_n, I_n> = tr(S)/p.
- Lemma 3.3: d_n^2 = ||S_n - m_n I_n||^2.
- Lemma 3.4: bbar_n^2 = (1/n^2) sum_{k=1..n} ||x_k x_k^t - S_n||^2, and b_n^2 = min(bbar_n^2, d_n^2).
- Lemma 3.5: a_n^2 = d_n^2 - b_n^2.
- Eq. (14): S*_n = (b_n^2/d_n^2) m_n I_n + (a_n^2/d_n^2) S_n.

Estimated intensity = b_n^2/d_n^2 (in [0,1] by construction). All norms are the 1/p-scaled Frobenius norm; the 1/p cancels in the ratio.
- Computational form, eq. (21) (preprint Sec. 4.1; published Sec. 4.1.4): bbar^2 = (1/(pn)) sum_ij [ (1/n) (X^2)(X^2)^t ]_ij - (1/(pn)) sum_ij [ ((1/n) X X^t)^2 ]_ij, with ^2 elementwise.

### Optimality claimed
- Theorem 3.2: S*_n has the same asymptotic expected loss as the oracle Sigma*_n.
- Theorem 3.4: under general asymptotics S*_n has asymptotically minimum quadratic risk among all linear combinations of I and S (including random coefficients and those using knowledge of Sigma).
- So: finite-sample optimality is for the oracle only; the feasible estimator is asymptotically optimal. The abstract says the optimality is with respect to a quadratic loss, asymptotically as n and p go to infinity together.

### Dependence on n and p: what the paper states
- Sec. 3 opening (published p. 375): standard asymptotics (p fixed, n -> infinity) imply that the optimal shrinkage intensity vanishes in the limit; under general asymptotics the optimal intensity in general does not vanish and tends to a limiting constant. The Introduction says the same (standard asymptotics = special case where asymptotically all weight goes on S). The Conclusions repeat the limiting-constant statement.
- Theorem 3.1: with theta_n^2 = Var[(1/p) sum_i y_i1^2] (y = data rotated to the eigenbasis),
      lim_{n->inf} ( E||S_n - Sigma_n||^2 - (p_n/n)(mu_n^2 + theta_n^2) ) = 0.
  i.e. beta_n^2 ~ (p/n)(mu^2 + theta^2). theta^2 = 0 in the normal case (Sec. 3.2).
- Sec. 3.2 ("When does shrinkage matter?"): shrinkage matters unless p_n/n is negligible with respect to delta_n^2/mu_n^2 (scale-free dispersion of sample eigenvalues).
- Sec. 4.2 (published: "Experiment design"; preprint: Sec. 4.2 "Results"): for the simulation setting (normal data, mu = 1) the asymptotic PRIAL implied by Theorems 2.1, 3.1, 3.2 is (p/n) / (p/n + alpha^2) x 100. By eq. (9) PRIAL equals the shrinkage intensity, so this is also the paper's limiting intensity for that setting.
- The paper does NOT state a "1/n" rate for the intensity anywhere. (The only "order 1/n" remark, end of Sec. 3.2, is about typical gains from shrinkage in other problems such as estimating a mean.)

### Rate: derivation **[derivation]**
- From the proof of Lemma 3.1 (Appendix A.1, a line of the paper): E||S - Sigma||^2 = (1/p) sum_ij (1/n) Var[y_i1 y_j1]. Hence, exactly, beta^2 = C/n with C = (1/p) sum_ij Var[y_i y_j], which does not depend on n.
- Therefore rho* = (C/n) / (alpha^2 + C/n) = C / (C + n alpha^2).
  - Fixed p, fixed Sigma not proportional to I (alpha^2 > 0): rho* = C/(n alpha^2) (1 + O(1/n)). So the rate is exactly 1/n, with constant C/alpha^2.
  - Sigma proportional to I (alpha^2 = 0): rho* = 1 for every n. No decay.
- Gaussian case: Var[y_i y_j] = lambda_i lambda_j (i != j), 2 lambda_i^2 (i = j), so C = (tr(Sigma^2) + tr(Sigma)^2)/p and, with alpha^2 = (tr(Sigma^2) - tr(Sigma)^2/p)/p,
      rho*_LW,Gauss = (tr(Sigma^2) + tr(Sigma)^2) / ( (n+1) tr(Sigma^2) + (1 - n/p) tr(Sigma)^2 ).
  This is Chen et al. eq. (7) without the 2/p terms; the 2/p terms come from Chen's target using tr(S)/p (random) instead of the true mu.
- General asymptotics, p/n -> c > 0, mu, alpha^2, theta^2 converging: rho* -> c(mu^2 + theta^2) / (alpha^2 + c(mu^2 + theta^2)), a constant in (0,1]. With mu = 1 and normal data this is (p/n)/(p/n + alpha^2), matching the paper's Sec. 4.2 expression. No decay in n along such a sequence.
- A compact way to say both: rho* ~ (p/n) (mu^2 + theta^2)/alpha^2 when that quantity is small. The intensity is governed by p/n relative to the scale-free eigenvalue dispersion alpha^2/mu^2, not by n alone.

### Classification / downstream tasks
- Motivating applications named in the Introduction: mean-variance portfolio selection, GLS regressions, GMM weighting matrices. No mention of classification or discriminant analysis anywhere in the text (searched preprint and published copy for "classif", "discrimin").
- Loss is the Frobenius-type quadratic loss on the covariance matrix itself. The inverse is discussed only for invertibility and conditioning (Theorem 3.5: condition number bounded in probability), not as an optimality target.
- The paper says explicitly that its conclusions do not carry over to other criteria: preprint Sec. 4.2 (end), published footnote 5 (Sec. 4.3). Context: comparison with Stein-Haff and minimax estimators designed for another loss.

### Quote supporting the objective (verbatim, Abstract)
"Optimality is meant with respect to a quadratic loss function" (Ledoit & Wolf 2004, Abstract).

## 2. Chen, Wiesel, Eldar & Hero (2010)

### Setting and assumptions
- Sec. II: x_1..x_n iid p-dimensional Gaussian vectors with zero mean and covariance Sigma; n >= p is not assumed.
- Eq. (2): S = (1/n) sum_i x_i x_i^T. No mean subtraction, divisor n. No discussion of an estimated mean.
- Eq. (3): target F = (Tr(S)/p) I. Eq. (4): Sigma_hat = (1 - rho) S + rho F, rho in [0,1] the "shrinkage coefficient" = weight on the scaled identity. Same convention as the claim.
- Gaussianity is used for the closed-form oracle (7), for RBLW (Rao-Blackwell with S as sufficient statistic) and hence for OAS. The paper notes (after Theorem 1) that (6) holds for any distribution while (7) holds only for Gaussian data.

### Objective and oracle
- Eq. (1): MSE = E || Sigma_hat - Sigma ||_F^2 (plain Frobenius norm, no 1/p).
- Eq. (5): oracle = argmin over nonrandom rho of E||Sigma_O - Sigma||_F^2 s.t. Sigma_O = (1 - rho) S + rho F.
- Theorem 1:
      (6)  rho_O = E{ Tr( (Sigma - S)(F - S) ) } / E{ ||S - F||_F^2 }            (any distribution)
      (7)  rho_O = [ (1 - 2/p) Tr(Sigma^2) + Tr^2(Sigma) ] / [ (n + 1 - 2/p) Tr(Sigma^2) + (1 - n/p) Tr^2(Sigma) ]   (Gaussian)
  using (10) E Tr S = Tr Sigma, (11) E Tr S^2 = ((n+1)/n) Tr Sigma^2 + (1/n) Tr^2 Sigma, (12) E Tr^2 S = Tr^2 Sigma + (2/n) Tr Sigma^2.

### Estimators
- LW as written by Chen et al., eq. (13): rho_LW = sum_i ||x_i x_i^T - S||_F^2 / ( n^2 [ Tr(S^2) - Tr^2(S)/p ] ); eq. (14): rho*_LW = min(rho_LW, 1). (This equals LW's bbar^2/d^2 and b^2/d^2.)
- RBLW, Theorem 2: Sigma_RBLW = E[Sigma_LW | S] = (1 - rho_RBLW) S + rho_RBLW F with
      (17)  rho_RBLW = [ ((n-2)/n) Tr(S^2) + Tr^2(S) ] / [ (n+2) ( Tr(S^2) - Tr^2(S)/p ) ],
  and (19) rho*_RBLW = min(rho_RBLW, 1). Eq. (18): MSE(RBLW) <= MSE(LW) for every Sigma (Gaussian).
- OAS, Sec. III-C: iterate the oracle with Sigma replaced by the current estimate,
      (20)  rho_{j+1} = [ (1 - 2/p) Tr(Sigma_j S) + Tr^2(Sigma_j) ] / [ (n + 1 - 2/p) Tr(Sigma_j S) + (1 - n/p) Tr^2(Sigma_j) ],
      (21)  Sigma_{j+1} = (1 - rho_{j+1}) S + rho_{j+1} F.
  Theorem 3: for any initial rho_0 in [0,1] the iteration converges to Sigma_OAS = (1 - rho*_OAS) S + rho*_OAS F with
      (23)  rho*_OAS = min( [ (1 - 2/p) Tr(S^2) + Tr^2(S) ] / [ (n + 1 - 2/p) ( Tr(S^2) - Tr^2(S)/p ) ] , 1 ),   0 < rho*_OAS <= 1.
- Sec. III-D: both RBLW and OAS written as (31) rho = min(alpha + beta/U_hat, 1) with (32) U_hat = (1/(p-1)) ( p Tr(S^2)/Tr^2(S) - 1 ), the sphericity statistic. (33) alpha_OAS = 1/(n+1-2/p), beta_OAS = (p+1)/((n+1-2/p)(p-1)). (34) alpha_RBLW = (n-2)/(n(n+2)), beta_RBLW = ((p+1)n - 2)/(n(n+2)(p-1)). Smaller U_hat (more spherical) gives more shrinkage.

OAS is not shown to minimise the MSE; it is the fixed point of plugging the estimate back into the Gaussian oracle formula. The paper's evidence for it is simulation (Sec. IV), and it gives a counter-example where RBLW beats OAS (Table I).

**[derivation] internal inconsistency in arXiv v1.** The proof's phi_hat in eq. (25) is printed as (Tr S^2 - Tr^2 S / p)/(Tr S^2 + Tr^2 S); substituting it into (29)-(30) gives numerator Tr S^2 + Tr^2 S, not (1 - 2/p) Tr S^2 + Tr^2 S as in (23). Solving the fixed point of (20)-(21) by hand and numerically (script check_oas.py in the scratchpad `scripts` folder) reproduces (23) exactly; (25), (30) and the constants in (33) are consistent with each other but differ from (23) by the missing (1 - 2/p) factor. The (alpha, beta) consistent with (23) are alpha = (1 - 2/p)/(n + 1 - 2/p), beta = (p + 2)/(p (n + 1 - 2/p)). The RBLW constants (34) are consistent with (17). The difference is O(1/p) relative and immaterial for large p. Whether the IEEE version corrects this is **[unverified]**.

### Dependence on n and p: what the paper states
- Sec. IV-A: the oracle coefficient rho_O decreases in n (qualitative; the paper points to its eq. (5) and to the simulations), interpreted as growing confidence in S; in their small-n simulations (p = 100, n = 6..30) OAS shows this behaviour, RBLW and LW do not.
- Sec. III-C: LW (and RBLW) approximate the oracle asymptotically for large samples; the paper says there is no such guarantee for very small n and motivates OAS with an n = 1 example. (The example as printed in arXiv v1 reads oddly: it gives both coefficients as 1 yet says the estimators equal S. I did not resolve this; it does not affect anything above.)
- No rate in n is stated. No fixed-p large-n limit of rho_OAS is stated.

### Rate: derivation **[derivation]**
Write A = (1 - 2/p) Tr(Sigma^2) + Tr^2(Sigma), B = Tr(Sigma^2) - Tr^2(Sigma)/p >= 0 (B = 0 iff Sigma proportional to I). Eq. (7) rearranges exactly to

    rho_O = A / (A + n B).

- Fixed p, B > 0: rho_O = (A/B)/n (1 + O(1/n)). Rate exactly 1/n.
- Sigma proportional to I: rho_O = 1 for all n.
- In terms of r = Tr(Sigma^2)/Tr^2(Sigma), which lies in [1/p, 1] (1/p = flat spectrum, 1 = rank one):
      rho_O = [ (1 - 2/p) r + 1 ] / [ (1 - 2/p) r + 1 + n (r - 1/p) ].
  So the intensity is small when n (r - 1/p) >> 1 + r, i.e. when n is large compared with roughly 1/(r - 1/p). For a concentrated spectrum (r >> 1/p) this is n >> effective rank 1/r, and the 1/n decay holds even when p > n. For a near-flat spectrum (r - 1/p small) the intensity stays near 1 until n is of the order of p/(p r - 1).
- p/n -> c with bounded spectrum moments m1 = Tr(Sigma)/p, m2 = Tr(Sigma^2)/p: rho_O -> c m1^2 / ( (m2 - m1^2) + c m1^2 ), a constant; same as the LW general-asymptotics limit with mu = m1, alpha^2 = m2 - m1^2.
- OAS closed form, p fixed, n -> infinity: S -> Sigma, so with r_hat = Tr(S^2)/Tr^2(S)
      rho_OAS = [ (1 - 2/p) r_hat + 1 ] / [ (n + 1 - 2/p) ( r_hat - 1/p ) ]   (when below 1)
      n rho_OAS -> [ (1 - 2/p) r + 1 ] / ( r - 1/p ).
  It depends on the data only through r_hat (equivalently the sphericity U_hat = (p r_hat - 1)/(p - 1)), plus n and p. Limits of the constant: r = 1 gives rho ~ 2/n; r -> 1/p gives rho capped at 1.
- For comparison, large-n limits of the other two: n rho_RBLW -> (r + 1)/(r - 1/p); for Gaussian data n rho_LW -> (r + 1)/(r - 1/p) as well.

### Classification / downstream tasks
- Introduction lists classification of gene-expression microarray data among application areas where high-dimensional covariance estimation arises. That is the only mention of classification; no discriminant analysis, no claim about classification accuracy.
- The only downstream task evaluated is Capon beamforming (Sec. IV-B), empirically (output SINR), which uses the inverse covariance. No optimality claim for it.
- The paper does not state in so many words that the optimum is not for a downstream task; the criterion is stated as covariance MSE throughout (title, abstract, eq. 1). Sec. I notes that other shrinkage estimators were derived under other performance measures (e.g. Stein's entropy loss).

### Sentence supporting the objective
Sec. II, last paragraph, first two sentences: the paper restricts attention to estimators of form (4) and states its goal as finding the shrinkage coefficient that minimises the MSE (1). The verbatim sentence is given in the report returned with these notes (kept out of this file to limit verbatim quotation to one sentence per document).

## 3. scikit-learn (main branch, 1.10.dev0)

Both functions return the weight on the scaled-identity target, same convention as the claim. Docstrings of both: regularised covariance = (1 - shrinkage) * cov + shrinkage * mu * I, mu = trace(cov)/n_features.

- `ledoit_wolf_shrinkage(X, assume_centered=False, block_size=1000)`:
  - centres X by column means unless `assume_centered=True`;
  - mu = trace(S)/p with S = X^T X / n;
  - `beta = (1/(p n)) * ( sum((X**2).T @ (X**2))/n - sum((X.T @ X)**2)/n**2 )`, which is exactly LW eq. (21) for bbar^2;
  - `delta = ( ||S||_F^2 - 2 mu tr(S) + p mu^2 ) / p` = d^2 = ||S - mI||^2 (Lemma 3.3);
  - `beta = min(beta, delta)`; `shrinkage = beta/delta` (0 if beta == 0). This is b^2/d^2 of eq. (14). Matches the paper.
- `oas` / `_oas`:
  - `alpha = mean(S**2)` = tr(S^2)/p^2, `mu = trace(S)/p`;
  - `num = alpha + mu**2`, `den = (n + 1) * (alpha - mu**2 / p)`, `shrinkage = min(num/den, 1)` (1 if den == 0);
  - i.e. rho = min( (tr S^2 + tr^2 S) / ( (n+1)(tr S^2 - tr^2 S / p) ), 1 ): eq. (23) with both 2/p terms dropped. The docstring says so explicitly (the omission is justified there by large p).
  - [derivation] This equals the Gaussian LW oracle form with plug-in S, and n rho -> (r+1)/(r - 1/p) for fixed p.
- Centring: `empirical_covariance` uses X^T X / n if `assume_centered`, else `np.cov(X.T, bias=1)` (mean removed, divisor n). The `LedoitWolf` and `OAS` classes subtract the mean then call the private function with `assume_centered=True`. In all cases the formulas use n = n_samples; no n-1 correction for the estimated mean. Both papers assume a known zero mean, so default sklearn usage (estimated mean) is outside the papers' stated setting by one degree of freedom **[my observation; neither paper discusses it]**.
- **[unverified]** which scikit-learn version the project uses (scikit-learn is not importable from the default Python on this machine); the formulas above are from the current `main` source.

## 4. Verdict on the claim

Claim: "Ledoit-Wolf and OAS choose the shrinkage intensity (weight on the scaled identity target in Sigma_hat = (1 - lambda) S + lambda (tr S / p) I) to minimise the expected squared (Frobenius) error of Sigma_hat as an estimate of the true covariance, and that optimal intensity goes to zero as the sample size n grows, at rate 1/n."

- Estimator form and convention: correct for both papers and for scikit-learn.
- Objective: correct. LW: E||.||^2 with squared Frobenius norm divided by p (Thm 2.1). Chen: E||.||_F^2 (eq. 1, 5). Precision: neither feasible estimator minimises it exactly. LW's is a consistent estimate of the oracle intensity and asymptotically optimal (Thm 3.2, 3.4). OAS is the fixed point of a plug-in iteration on the Gaussian oracle, with no optimality theorem. "Estimate the intensity that minimises..." is the accurate wording.
- "Goes to zero as n grows": stated by LW only for standard asymptotics (p fixed). Under LW's own general asymptotics (p/n bounded away from 0) LW state that it does not vanish and tends to a constant. Chen et al. state only that rho_O decreases in n.
- "At rate 1/n": stated by neither paper. It follows exactly from both oracle formulas for fixed p and fixed Sigma not proportional to I: rho = C/(C + n alpha^2) (LW), rho_O = A/(A + nB) (Chen). The constant is proportional to p and inversely proportional to eigenvalue dispersion, so the informative statement is "of order (p/n) x mu^2/alpha^2", or in Chen's terms "of order 1/(n (r - 1/p))".
- Scope: both optima are for covariance estimation error. LW say explicitly that their conclusions say nothing about other criteria; neither paper analyses classification or discriminant analysis.

Suggested wording: "Ledoit-Wolf and OAS estimate the shrinkage intensity that minimises the expected squared Frobenius error of Sigma_hat as an estimate of the true covariance (Ledoit & Wolf 2004, Thm 2.1; Chen et al. 2010, eq. 5-7). For a fixed dimension and a non-spherical covariance that optimal intensity falls as 1/n, with a constant that grows with p and with the flatness of the spectrum; when p grows in proportion to n it tends to a non-zero constant instead (Ledoit & Wolf 2004, Sec. 3). The criterion is covariance error, not the error of a downstream classifier."

## 5. Bibliography

Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 88(2), 365-411. doi:10.1016/S0047-259X(03)00096-4. (Received 26 February 2001; verified on the published first page.)

Chen, Y., Wiesel, A., Eldar, Y. C. and Hero, A. O. (2010). Shrinkage algorithms for MMSE covariance estimation. IEEE Transactions on Signal Processing, 58(10), 5016-5029. doi:10.1109/TSP.2010.2053029. arXiv:0907.4698. (DOI from the arXiv record; volume, issue, pages from the scikit-learn reference and a university publication record, not from the IEEE page itself. On arXiv the fourth author is "Alfred O. Hero III".)

```bibtex
@article{ledoit2004well,
  author  = {Ledoit, Olivier and Wolf, Michael},
  title   = {A well-conditioned estimator for large-dimensional covariance matrices},
  journal = {Journal of Multivariate Analysis},
  volume  = {88},
  number  = {2},
  pages   = {365--411},
  year    = {2004},
  month   = feb,
  doi     = {10.1016/S0047-259X(03)00096-4}
}

@article{chen2010shrinkage,
  author        = {Chen, Yilun and Wiesel, Ami and Eldar, Yonina C. and Hero, Alfred O.},
  title         = {Shrinkage Algorithms for {MMSE} Covariance Estimation},
  journal       = {IEEE Transactions on Signal Processing},
  volume        = {58},
  number        = {10},
  pages         = {5016--5029},
  year          = {2010},
  month         = oct,
  doi           = {10.1109/TSP.2010.2053029},
  eprint        = {0907.4698},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME}
}
```

## Sources
- http://www.ledoit.net/ole1a.pdf
- http://perso.ens-lyon.fr/patrick.flandrin/LedoitWolf_JMA2004.pdf
- https://arxiv.org/abs/0907.4698 and https://arxiv.org/pdf/0907.4698
- https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/covariance/_shrunk_covariance.py
- https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/covariance/_empirical_covariance.py
