"""Statistics of Section 3.8, computed from long-format metrics tables."""

from probepipe.stats.inference import (
    MeanCI,
    PairedResult,
    SeedSpread,
    bootstrap_ci,
    bootstrap_mean_ci,
    compare,
    concept_mean_ci,
    family,
    holm,
    paired_wilcoxon,
    seed_spread,
)
from probepipe.stats.match import INCONCLUSIVE, MATCH, TRAILS, classify_match
from probepipe.stats.select import concept_values, seed_values
from probepipe.stats.table import format_table
from probepipe.stats.variance import eta_squared

__all__ = [
    "INCONCLUSIVE",
    "MATCH",
    "TRAILS",
    "MeanCI",
    "PairedResult",
    "SeedSpread",
    "bootstrap_ci",
    "bootstrap_mean_ci",
    "classify_match",
    "compare",
    "concept_mean_ci",
    "concept_values",
    "eta_squared",
    "family",
    "format_table",
    "holm",
    "paired_wilcoxon",
    "seed_spread",
    "seed_values",
]
