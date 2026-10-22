"""Wilcoxon signed-rank, Holm correction and percentile bootstrap (Section 3.8)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from probepipe.config.loader import load_config
from probepipe.stats.select import concept_values, seed_values


@dataclass(frozen=True)
class SeedSpread:
    """Mean and sample standard deviation across seeds of an across-concept mean."""

    mean: float
    sd: float
    n_seeds: int


@dataclass(frozen=True)
class PairedResult:
    """One paired comparison over concepts: the test, n, and the effect size with its CI.

    `seeds` is the spread across seeds of the concept-mean difference. It is
    set by `compare`, which has the seeds; plain vectors have none.
    """

    statistic: float
    p: float
    n: int
    mean_diff: float
    median_diff: float
    ci_low: float
    ci_high: float
    seeds: SeedSpread | None = None


@dataclass(frozen=True)
class MeanCI:
    """Mean over concepts with its percentile bootstrap CI, and its spread across seeds."""

    mean: float
    ci_low: float
    ci_high: float
    n: int
    seeds: SeedSpread | None = None


def _as_vector(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size == 0:
        raise ValueError("need a non-empty 1-D vector")
    if not np.isfinite(v).all():
        raise ValueError("values must be finite")
    return v


def bootstrap_ci(
    values,
    statistic: Callable[..., np.ndarray] = np.mean,
    cfg: DictConfig | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI of `statistic` over the entries of `values`.

    Resamples with replacement `statistics.bootstrap_resamples` times from a
    fresh `default_rng(seeds.bootstrap)`, so every call is reproducible.
    `statistic` must accept an `axis` argument (np.mean, np.median).
    """
    cfg = load_config() if cfg is None else cfg
    v = _as_vector(values)
    rng = np.random.default_rng(cfg.seeds.bootstrap)
    index = rng.integers(0, v.size, size=(cfg.statistics.bootstrap_resamples, v.size))
    resampled = statistic(v[index], axis=1)
    tail = (1 - cfg.statistics.bootstrap_confidence) / 2
    low, high = np.quantile(resampled, [tail, 1 - tail])
    return float(low), float(high)


def seed_spread(per_seed) -> SeedSpread:
    """Mean and sample standard deviation (ddof 1) of one value per seed."""
    v = _as_vector(per_seed)
    if v.size < 2:
        raise ValueError("a standard deviation across seeds needs at least two seeds")
    return SeedSpread(mean=float(v.mean()), sd=float(v.std(ddof=1)), n_seeds=int(v.size))


def _spread_or_none(per_seed: pd.Series) -> SeedSpread | None:
    """The spread across seeds, or None for a single seed (no standard deviation exists)."""
    return seed_spread(per_seed.to_numpy()) if per_seed.size > 1 else None


def bootstrap_mean_ci(values, cfg: DictConfig | None = None) -> MeanCI:
    """Mean of `values` with its percentile bootstrap CI."""
    v = _as_vector(values)
    low, high = bootstrap_ci(v, np.mean, cfg)
    return MeanCI(mean=float(v.mean()), ci_low=low, ci_high=high, n=int(v.size))


def paired_wilcoxon(a, b, cfg: DictConfig | None = None) -> PairedResult:
    """Two-sided Wilcoxon signed-rank test of a − b, plus the median difference and its CI.

    Calls `scipy.stats.wilcoxon` with `zero_method`, `alternative` and `method`
    from the `statistics` config (pratt, two-sided, auto).
    """
    cfg = load_config() if cfg is None else cfg
    x, y = _as_vector(a), _as_vector(b)
    if x.shape != y.shape:
        raise ValueError(f"paired vectors differ in length: {x.size} and {y.size}")
    diff = x - y
    stats = cfg.statistics
    result = wilcoxon(
        diff,
        zero_method=stats.wilcoxon_zero_method,
        alternative=stats.wilcoxon_alternative,
        method=stats.wilcoxon_method,
    )
    low, high = bootstrap_ci(diff, np.median, cfg)
    return PairedResult(
        statistic=float(result.statistic),
        p=float(result.pvalue),
        n=int(diff.size),
        mean_diff=float(diff.mean()),
        median_diff=float(np.median(diff)),
        ci_low=low,
        ci_high=high,
    )


def compare(
    frame: pd.DataFrame,
    metric: str,
    where_a: Mapping,
    where_b: Mapping,
    cfg: DictConfig | None = None,
) -> PairedResult:
    """Paired Wilcoxon over concepts of setting a against setting b in a metrics table.

    Each side is averaged over seeds per concept first. Both sides must cover
    the same concepts and the same seeds, so n is never silently reduced.
    The result also carries the spread across seeds of the concept-mean
    difference (Section 3.8, reporting of seeds).
    """
    a = concept_values(frame, metric, where_a)
    b = concept_values(frame, metric, where_b)
    if not a.index.equals(b.index):
        missing = sorted(set(a.index) ^ set(b.index))
        raise ValueError(f"settings cover different concepts: {missing}")
    seeds_a = seed_values(frame, metric, where_a)
    seeds_b = seed_values(frame, metric, where_b)
    if not seeds_a.index.equals(seeds_b.index):
        missing = sorted(set(seeds_a.index) ^ set(seeds_b.index))
        raise ValueError(f"settings cover different seeds: {missing}")
    result = paired_wilcoxon(a.to_numpy(), b.to_numpy(), cfg)
    return replace(result, seeds=_spread_or_none(seeds_a - seeds_b))


def concept_mean_ci(
    frame: pd.DataFrame,
    metric: str,
    where: Mapping,
    cfg: DictConfig | None = None,
) -> MeanCI:
    """Mean over concepts (each averaged over seeds) with its bootstrap CI and seed spread."""
    result = bootstrap_mean_ci(concept_values(frame, metric, where).to_numpy(), cfg)
    return replace(result, seeds=_spread_or_none(seed_values(frame, metric, where)))


def holm(pvalues, cfg: DictConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Holm-adjusted p-values and reject flags for one family of tests.

    Calls `statsmodels.stats.multitest.multipletests` with `alpha` and
    `method` from the `statistics` config (0.05, holm).
    """
    cfg = load_config() if cfg is None else cfg
    p = _as_vector(pvalues)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("p-values must lie in [0, 1]")
    reject, adjusted, _, _ = multipletests(
        p, alpha=cfg.statistics.alpha, method=cfg.statistics.holm_method
    )
    return adjusted, reject


def family(results: Mapping[str, PairedResult], cfg: DictConfig | None = None) -> pd.DataFrame:
    """One results-table family: every comparison with its Holm-adjusted p-value.

    The seed columns are NaN (and `n_seeds` 0) for a result without a seed
    spread; `format_table` refuses to print such a row.
    """
    if not results:
        raise ValueError("a family needs at least one comparison")
    adjusted, reject = holm([r.p for r in results.values()], cfg)
    rows = [
        {
            "comparison": name,
            "n": r.n,
            "mean_diff": r.mean_diff,
            "median_diff": r.median_diff,
            "ci_low": r.ci_low,
            "ci_high": r.ci_high,
            "seed_mean_diff": r.seeds.mean if r.seeds else math.nan,
            "seed_sd_diff": r.seeds.sd if r.seeds else math.nan,
            "n_seeds": r.seeds.n_seeds if r.seeds else 0,
            "statistic": r.statistic,
            "p": r.p,
            "p_holm": float(p_holm),
            "reject": bool(rej),
        }
        for (name, r), p_holm, rej in zip(results.items(), adjusted, reject)
    ]
    return pd.DataFrame(rows)
