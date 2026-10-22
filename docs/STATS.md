# Statistics

The functions in `src/probepipe/stats/` are the only place where the analyses of plan Section 3.8 are computed. Experiment analysis scripts (T14 to T22) call them on a long-format metrics table (Section 2.4.5) and never compute a test, a correction or an interval by hand. Every constant comes from the `statistics` and `seeds` groups of `configs/base.yaml`; the values quoted below are the ones in that file.

## Reading values from a metrics table

`concept_values(frame, metric, where)` keeps the rows whose `metric` column equals `metric` and whose columns equal every entry of the `where` dictionary. It then averages `value` over seeds, one number per concept, sorted by concept name. It refuses four things that would otherwise produce a wrong number without warning: a filter that matches no rows, a NaN `value`, a filter that leaves more than one row for the same concept and seed, and concepts that do not all have the same set of seeds. The third error means a column that differs between the rows (for example `eval_split` or `threshold_rule`) is missing from the filter, and the values would have been averaged across unrelated settings. The fourth means a run is missing, and one concept's average would use fewer seeds than the others'. A missing column is also reported by name.

`seed_values(frame, metric, where)` applies the same filter and the same four checks, then averages `value` over concepts instead, giving one number per seed, sorted by seed. Because every concept has the same seeds, each seed's average covers every concept.

## Paired Wilcoxon over concepts

`paired_wilcoxon(a, b)` takes two equal-length vectors of per-concept values and tests the differences `a - b`. It calls `scipy.stats.wilcoxon` once, on the vector of differences, with `zero_method` set to `"pratt"`, `alternative` set to `"two-sided"`, and `method` set to `"auto"` (`statistics.wilcoxon_zero_method`, `statistics.wilcoxon_alternative`, `statistics.wilcoxon_method`). With `"pratt"`, zero differences stay in the ranking and are then dropped from the signed sum, which is conservative. With `"auto"`, scipy uses the exact distribution when there are no ties or zeros at this sample size and the normal approximation otherwise. The value `"approx"` is not a valid `method` in scipy 1.17.1 and is never used; a test checks the source tree for it. For the two-sided test the statistic scipy reports is the smaller of the positive-rank and negative-rank sums.

The result is a `PairedResult` with `statistic`, `p`, `n` (the number of pairs, zeros included), `mean_diff`, `median_diff`, and `ci_low` and `ci_high`, the bootstrap 95% interval of the median difference described below. The median difference and its interval are the effect size that Section 3.8 requires next to every p-value.

`compare(frame, metric, where_a, where_b)` builds the two vectors with `concept_values` and calls `paired_wilcoxon`. Both settings must cover exactly the same concepts and the same seeds; otherwise it raises, so a missing concept never shrinks n unnoticed. It also sets the result's `seeds` field to the spread across seeds of the concept-mean difference (next section). A `PairedResult` built by `paired_wilcoxon` from bare vectors has `seeds` set to `None`, because vectors carry no seeds.

## Spread across seeds

Section 3.8 requires every table to report the mean ± standard deviation across seeds next to the across-concept statistic. `seed_spread(per_seed)` takes one value per seed and returns a `SeedSpread` with `mean`, `sd` and `n_seeds`. `sd` is the sample standard deviation, `numpy.std` with `ddof=1`. It raises for fewer than two seeds, where no standard deviation exists.

The value per seed is the across-concept mean for that seed. For one setting (`concept_mean_ci`) it is `seed_values` of that setting. For a comparison (`compare`) it is `seed_values` of setting a minus `seed_values` of setting b, one difference per seed. In a balanced table the mean of these per-seed values equals the across-concept mean (or `mean_diff`), so the new number is the standard deviation, which shows how much the result moves between seeds. With a single seed, `compare` and `concept_mean_ci` set `seeds` to `None` instead of raising, so the test itself can still run; such a result cannot go into a table (see Results tables).

## Holm correction

`holm(pvalues)` calls `statsmodels.stats.multitest.multipletests` with the p-values, `alpha` set to `0.05` (`statistics.alpha`) and `method` set to `"holm"` (`statistics.holm_method`). It returns the adjusted p-values and the reject flags, in the order the p-values were given. One family is one results table: `family(results)` takes a dictionary from comparison name to `PairedResult`, applies `holm` to all of its p-values together, and returns one row per comparison with `n`, `mean_diff`, `median_diff`, `ci_low`, `ci_high`, `seed_mean_diff`, `seed_sd_diff`, `n_seeds`, `statistic`, `p`, `p_holm` and `reject`. For a result without a seed spread the two seed columns are NaN and `n_seeds` is 0.

## Bootstrap confidence intervals

`bootstrap_ci(values, statistic)` is a percentile bootstrap over the entries of `values` (concepts). It draws `10000` resamples (`statistics.bootstrap_resamples`) of the same size with replacement, using a new `numpy.random.default_rng(0)` generator on every call (`seeds.bootstrap`), computes `statistic` on each resample, and returns the `2.5` and `97.5` percentiles of those values (from `statistics.bootstrap_confidence` = 0.95) by `numpy.quantile` with its default linear interpolation. `statistic` is `numpy.mean` or `numpy.median`. Because the generator is created inside the call, the same input always gives the same interval.

`bootstrap_mean_ci(values)` returns the mean with its interval as a `MeanCI` (`mean`, `ci_low`, `ci_high`, `n`, and `seeds`, which is `None` for bare vectors). `concept_mean_ci(frame, metric, where)` does the same for one setting of a metrics table, after averaging over seeds, and fills `seeds` with that setting's spread across seeds.

## Variance decomposition (E1)

`eta_squared(frame, metric, factors=("layer_rule", "estimator"), where=None)` averages the table over seeds to one value per (concept, layer rule, estimator) cell and checks that the design is balanced: every concept has every combination of the two factors, and every cell has the same set of seeds. It then computes the classical two-way sums of squares with concept as a blocking factor, from cell means:

- SS_total is the sum of squared deviations of every cell from the grand mean.
- SS for concept, for the first factor and for the second factor is the number of cells per level times the sum of squared deviations of the level means from the grand mean.
- SS for the interaction is the number of concepts times the sum, over factor-level pairs, of (pair mean − first-factor mean − second-factor mean + grand mean) squared.
- SS_residual is SS_total minus the four above. It holds the concept × factor interactions.

It returns η² = SS / SS_total for the first factor, the second factor, their interaction (key `"layer_rule:estimator"`), `"concept"` and `"residual"`. The five values sum to 1 up to rounding. It raises when the table is unbalanced or when every cell is equal (η² undefined). Equality is checked on the cell values themselves: with equal cells, rounding in the grand mean leaves a tiny non-zero SS_total, and dividing by it would give meaningless ratios. No library call is involved. The number of estimator levels is read from the table, so the same function serves the three estimators of Section 3.8 and the four of T14.

## E3 match rule

`classify_match(mean_diff, p_holm)` takes the concept-mean AUROC of the closed-form estimator minus that of `cvlr` at one n, and the Holm-corrected Wilcoxon p-value for that comparison. It returns `"match"` when the absolute difference is at most `0.02` (`statistics.match_margin`) and the p-value is at least `0.05` (`statistics.alpha`); `"trails"` when the closed-form estimator is more than `0.02` below `cvlr` and the p-value is below `0.05`; and `"inconclusive"` in every other case. A closed-form estimator that is significantly more than `0.02` above `cvlr` is reported as `"inconclusive"`, because Section 3.8 defines only these three labels.

## Results tables

`format_table(family_table)` renders the output of `family` as a Markdown table with the columns comparison, n, median difference with its 95% CI, mean difference ± standard deviation across seeds (with the number of seeds), p, and Holm-corrected p. Numbers are printed with `3` significant digits (`statistics.table_significant_digits`). A `|` in a comparison name is escaped so it cannot add a column. It raises when any of these columns is absent or empty, or when a row has fewer than two seeds, so a p-value can never be printed without its effect size, interval, seed spread and n. In practice the comparisons in a table therefore come from `compare` on a metrics table, not from `paired_wilcoxon` on bare vectors.

The table contains `±`, which is not ASCII. Write it with `encoding="utf-8"`: on Windows, `open(path, "w")` without an encoding uses the system code page (cp1252 on the workstation), not UTF-8.
