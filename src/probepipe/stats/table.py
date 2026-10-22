"""Results-table formatter that never prints a p-value without its effect size, CI and n."""

from __future__ import annotations

import pandas as pd
from omegaconf import DictConfig

from probepipe.config.loader import load_config

REQUIRED = (
    "comparison",
    "n",
    "median_diff",
    "ci_low",
    "ci_high",
    "seed_mean_diff",
    "seed_sd_diff",
    "n_seeds",
    "p",
    "p_holm",
)


def format_table(family: pd.DataFrame, cfg: DictConfig | None = None) -> str:
    """Render the output of `stats.family` as a Markdown table.

    Every row shows n, the median paired difference with its bootstrap CI,
    the mean difference ± standard deviation across seeds, the raw p-value
    and the Holm-corrected p-value. A row missing any of them is an error,
    not a blank cell, so results must come from `compare` (which knows the
    seeds), not from bare vectors.
    """
    cfg = load_config() if cfg is None else cfg
    missing = [c for c in REQUIRED if c not in family.columns]
    if missing:
        raise ValueError(f"table is missing columns: {', '.join(missing)}")
    if family.empty:
        raise ValueError("table has no rows")
    if family[list(REQUIRED)].isna().any().any() or (family["n_seeds"] < 2).any():
        raise ValueError("table has a missing effect size, CI, n, seed spread or p-value")
    digits = cfg.statistics.table_significant_digits
    confidence = f"{cfg.statistics.bootstrap_confidence:.0%}"

    def number(x: float) -> str:
        return f"{x:.{digits}g}"

    header = (
        f"| comparison | n | median diff [{confidence} CI] | mean diff ± SD over seeds "
        "| p | p (Holm) |"
    )
    lines = [header, "|---|---|---|---|---|---|"]
    for row in family.itertuples(index=False):
        name = str(row.comparison).replace("|", "\\|")
        effect = f"{number(row.median_diff)} [{number(row.ci_low)}, {number(row.ci_high)}]"
        spread = (
            f"{number(row.seed_mean_diff)} ± {number(row.seed_sd_diff)} ({int(row.n_seeds)} seeds)"
        )
        lines.append(
            f"| {name} | {int(row.n)} | {effect} | {spread} "
            f"| {number(row.p)} | {number(row.p_holm)} |"
        )
    return "\n".join(lines) + "\n"
