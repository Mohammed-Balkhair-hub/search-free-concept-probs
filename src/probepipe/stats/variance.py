"""Two-way eta-squared decomposition with concept as a blocking factor (Section 3.8, E1)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from probepipe.stats.select import (
    CONCEPT,
    SEED,
    VALUE,
    filter_rows,
    require_columns,
    require_same_seeds,
    require_unique,
)

RESIDUAL = "residual"


def eta_squared(
    frame: pd.DataFrame,
    metric: str,
    factors: tuple[str, str] = ("layer_rule", "estimator"),
    where: Mapping | None = None,
) -> dict[str, float]:
    """eta^2 = SS_effect / SS_total for both factors, their interaction, concept and residual.

    The table is first averaged over seeds, giving one value per
    (concept, factor A level, factor B level) cell. The design must be
    balanced: every concept has every combination of levels. Sums of squares
    come from cell means, so the five components sum to 1 exactly.
    Returns keys A, B, "A:B", "concept" and "residual".
    """
    first, second = factors
    require_columns(frame, [CONCEPT, first, second, SEED, VALUE])
    rows = filter_rows(frame, metric, where)
    require_unique(rows, [CONCEPT, first, second, SEED])
    require_same_seeds(rows, [CONCEPT, first, second])
    cells = rows.groupby([CONCEPT, first, second])[VALUE].mean()
    grid = pd.MultiIndex.from_product(
        [sorted(rows[c].unique()) for c in (CONCEPT, first, second)],
        names=[CONCEPT, first, second],
    )
    if len(cells) != len(grid):
        raise ValueError(
            f"unbalanced table: {len(cells)} of {len(grid)} concept x {first} x {second} cells"
        )
    shape = tuple(len(level) for level in grid.levels)
    cube = cells.reindex(grid).to_numpy().reshape(shape)
    n_concepts, n_first, n_second = shape

    # Checked on the values, not on SS_total: with equal cells, rounding in the
    # grand mean leaves a tiny non-zero SS_total and every ratio becomes noise.
    if np.ptp(cube) == 0:
        raise ValueError("all cell values are equal; eta^2 is undefined")
    grand = cube.mean()
    ss_total = float(((cube - grand) ** 2).sum())
    concept_means = cube.mean(axis=(1, 2))
    first_means = cube.mean(axis=(0, 2))
    second_means = cube.mean(axis=(0, 1))
    pair_means = cube.mean(axis=0)
    ss_concept = n_first * n_second * float(((concept_means - grand) ** 2).sum())
    ss_first = n_concepts * n_second * float(((first_means - grand) ** 2).sum())
    ss_second = n_concepts * n_first * float(((second_means - grand) ** 2).sum())
    interaction = pair_means - first_means[:, np.newaxis] - second_means[np.newaxis, :] + grand
    ss_interaction = n_concepts * float((interaction**2).sum())
    ss_residual = ss_total - ss_concept - ss_first - ss_second - ss_interaction
    return {
        first: ss_first / ss_total,
        second: ss_second / ss_total,
        f"{first}:{second}": ss_interaction / ss_total,
        CONCEPT: ss_concept / ss_total,
        RESIDUAL: ss_residual / ss_total,
    }
