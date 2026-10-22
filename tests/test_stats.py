"""Statistics of Section 3.8 (Task T13)."""

from __future__ import annotations

import ast
import itertools

import numpy as np
import pandas as pd
import pytest

from probepipe.config.loader import load_config, repo_root
from probepipe.stats import (
    INCONCLUSIVE,
    MATCH,
    TRAILS,
    bootstrap_ci,
    bootstrap_mean_ci,
    classify_match,
    compare,
    concept_mean_ci,
    eta_squared,
    family,
    format_table,
    holm,
    paired_wilcoxon,
    seed_spread,
)

CFG = load_config()
ATOL = CFG.metrics.test_atol_float64

# Hollander and Wolfe, Nonparametric Statistical Methods (1973), pp. 29f:
# Hamilton depression scale at the first (x) and second (y) visit, 9 patients.
# Published: T+ = 40, one-sided P(T+ >= 40) = 0.0195 (exact), so the
# two-sided p-value is 0.0390625. R's wilcox.test documentation uses the same data.
HW_X = [1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30]
HW_Y = [0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29]


def _table(value_of, concepts=("c1", "c2", "c3", "c4"), seeds=(11, 22, 33)) -> pd.DataFrame:
    """A small long-format metrics table; value_of(concept, layer_rule, estimator, seed)."""
    rows = []
    for concept, layer_rule, estimator, seed in itertools.product(
        concepts, ("copied", "swept"), ("mm", "lw", "oas"), seeds
    ):
        rows.append(
            {
                "concept": concept,
                "layer_rule": layer_rule,
                "estimator": estimator,
                "seed": seed,
                "metric": "auroc",
                "value": float(value_of(concept, layer_rule, estimator, seed)),
            }
        )
    return pd.DataFrame(rows)


LW_VS_MM = ({"estimator": "lw", "layer_rule": "swept"}, {"estimator": "mm", "layer_rule": "swept"})
SEED_SHIFT = {11: -0.01, 22: 0.0, 33: 0.01}
HW_CONCEPTS = tuple(f"c{i}" for i in range(len(HW_X)))


def _hw_table() -> pd.DataFrame:
    """HW_X under lw and HW_Y under mm, one concept per patient.

    lw is shifted by seed (mean shift 0), so the seed-averaged values are the
    textbook pairs and the concept-mean difference has an SD of 0.01 across seeds.
    """

    def value_of(concept, layer_rule, estimator, seed):
        i = HW_CONCEPTS.index(concept)
        return HW_X[i] + SEED_SHIFT[seed] if estimator == "lw" else HW_Y[i]

    return _table(value_of, concepts=HW_CONCEPTS)


# Wilcoxon


def test_wilcoxon_reproduces_textbook_p_value() -> None:
    result = paired_wilcoxon(HW_X, HW_Y)
    assert result.n == len(HW_X)
    assert result.p == pytest.approx(0.0390625, abs=ATOL)
    # scipy reports min(T+, T-) for the two-sided test: T- = 45 - 40 = 5.
    assert result.statistic == pytest.approx(5.0, abs=ATOL)
    diff = np.subtract(HW_X, HW_Y)
    assert result.median_diff == pytest.approx(np.median(diff), abs=ATOL)
    assert result.mean_diff == pytest.approx(diff.mean(), abs=ATOL)
    assert result.ci_low <= result.median_diff <= result.ci_high


def test_wilcoxon_keeps_zero_differences_with_pratt() -> None:
    a = [0.70, 0.72, 0.75, 0.80, 0.81, 0.90]
    b = [0.70, 0.70, 0.71, 0.74, 0.76, 0.83]
    result = paired_wilcoxon(a, b)
    assert result.n == len(a)
    assert 0 < result.p < 1


def test_wilcoxon_rejects_unpaired_input() -> None:
    with pytest.raises(ValueError):
        paired_wilcoxon([0.1, 0.2], [0.1])
    with pytest.raises(ValueError):
        paired_wilcoxon([0.1, float("nan")], [0.1, 0.2])


def test_method_approx_is_never_used() -> None:
    assert CFG.statistics.wilcoxon_method != "approx"
    found = []
    for path in sorted((repo_root() / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == "approx":
                found.append(f"{path}:{node.lineno}")
    assert found == []


def test_compare_pairs_concepts_after_seed_averaging() -> None:
    table = _table(lambda c, layer, est, seed: (0.9 if est == "lw" else 0.8) + seed / 1000)
    result = compare(
        table,
        "auroc",
        {"estimator": "lw", "layer_rule": "swept"},
        {"estimator": "mm", "layer_rule": "swept"},
    )
    assert result.n == 4
    assert result.median_diff == pytest.approx(0.1, abs=ATOL)


def test_compare_refuses_an_ambiguous_filter() -> None:
    table = _table(lambda *_: 0.8)
    with pytest.raises(ValueError, match="more than one row"):
        compare(table, "auroc", {"estimator": "lw"}, {"estimator": "mm"})


def test_compare_refuses_different_concepts() -> None:
    table = _table(lambda *_: 0.8)
    table = table[~((table["concept"] == "c4") & (table["estimator"] == "mm"))]
    with pytest.raises(ValueError, match="different concepts"):
        compare(
            table,
            "auroc",
            {"estimator": "lw", "layer_rule": "swept"},
            {"estimator": "mm", "layer_rule": "swept"},
        )


def test_compare_refuses_different_seeds() -> None:
    table = _table(lambda c, layer, est, seed: 0.8 + (est == "lw") * 0.1)
    table.loc[(table["estimator"] == "mm") & (table["seed"] == 33), "seed"] = 44
    with pytest.raises(ValueError, match="different seeds"):
        compare(table, "auroc", *LW_VS_MM)


# Spread across seeds (Section 3.8, reporting of seeds)


def test_seed_spread_is_mean_and_sample_sd() -> None:
    spread = seed_spread([0.80, 0.82, 0.84])
    assert spread.mean == pytest.approx(0.82, abs=ATOL)
    assert spread.sd == pytest.approx(0.02, abs=ATOL)
    assert spread.n_seeds == 3
    with pytest.raises(ValueError, match="two seeds"):
        seed_spread([0.8])


def test_compare_reports_spread_across_seeds() -> None:
    result = compare(_hw_table(), "auroc", *LW_VS_MM)
    diff = np.subtract(HW_X, HW_Y)
    assert result.p == pytest.approx(0.0390625, abs=ATOL)
    assert result.median_diff == pytest.approx(np.median(diff), abs=ATOL)
    assert result.seeds.mean == pytest.approx(diff.mean(), abs=ATOL)
    assert result.seeds.sd == pytest.approx(0.01, abs=ATOL)
    assert result.seeds.n_seeds == 3


def test_concept_mean_ci_reports_seed_spread() -> None:
    table = _table(lambda c, layer, est, seed: 0.8 + SEED_SHIFT[seed])
    result = concept_mean_ci(table, "auroc", LW_VS_MM[0])
    assert result.seeds.mean == pytest.approx(0.8, abs=ATOL)
    assert result.seeds.sd == pytest.approx(0.01, abs=ATOL)
    assert result.seeds.n_seeds == 3


def test_single_seed_has_no_spread_and_cannot_be_tabled() -> None:
    table = _table(
        lambda c, layer, est, seed: 0.8 + (est == "lw") * (0.1 + 0.01 * int(c[1:])), seeds=(11,)
    )
    result = compare(table, "auroc", *LW_VS_MM)
    assert result.seeds is None
    with pytest.raises(ValueError, match="seed spread"):
        format_table(family({"lw vs mm": result}))


# Holm


def test_holm_reproduces_known_adjusted_values() -> None:
    adjusted, reject = holm([0.01, 0.02, 0.03])
    # Sorted p times (m - rank): 0.03, 0.04, 0.03, then made monotone: 0.03, 0.04, 0.04.
    np.testing.assert_allclose(adjusted, [0.03, 0.04, 0.04], atol=ATOL)
    assert reject.tolist() == [True, True, True]


def test_holm_keeps_input_order() -> None:
    adjusted, reject = holm([0.04, 0.001, 0.5])
    np.testing.assert_allclose(adjusted, [0.08, 0.003, 0.5], atol=ATOL)
    assert reject.tolist() == [False, True, False]


# Bootstrap


def test_bootstrap_ci_contains_sample_mean() -> None:
    values = np.random.default_rng(1).normal(0.8, 0.05, size=40)
    result = bootstrap_mean_ci(values)
    assert result.mean == pytest.approx(values.mean(), abs=ATOL)
    assert result.ci_low < result.mean < result.ci_high
    assert result.n == 40


def test_bootstrap_ci_is_reproducible() -> None:
    values = np.random.default_rng(2).normal(size=40)
    assert bootstrap_ci(values) == bootstrap_ci(values)


def test_concept_mean_ci_from_table() -> None:
    table = _table(lambda c, layer, est, seed: {"c1": 0.7, "c2": 0.8, "c3": 0.9, "c4": 0.6}[c])
    result = concept_mean_ci(table, "auroc", {"estimator": "lw", "layer_rule": "swept"})
    assert result.mean == pytest.approx(0.75, abs=ATOL)
    assert result.ci_low <= result.mean <= result.ci_high


# eta squared


def test_eta_squared_only_estimator_varies() -> None:
    level = {"mm": 0.6, "lw": 0.8, "oas": 0.85}
    table = _table(lambda c, layer, est, seed: level[est])
    eta = eta_squared(table, "auroc")
    assert eta["estimator"] == pytest.approx(1.0, abs=ATOL)
    for key in ("layer_rule", "layer_rule:estimator", "concept", "residual"):
        assert eta[key] == pytest.approx(0.0, abs=ATOL)


def test_eta_squared_components_sum_to_one() -> None:
    rng = np.random.default_rng(3)
    noise = {
        key: rng.normal(0, 0.02)
        for key in itertools.product(
            ("c1", "c2", "c3", "c4"), ("copied", "swept"), ("mm", "lw", "oas"), (11, 22, 33)
        )
    }
    table = _table(
        lambda c, layer, est, seed: (
            0.7 + (layer == "swept") * 0.05 + (est != "mm") * 0.03 + noise[(c, layer, est, seed)]
        )
    )
    eta = eta_squared(table, "auroc")
    assert sum(eta.values()) == pytest.approx(1.0, abs=ATOL)
    assert all(v >= -ATOL for v in eta.values())


def test_eta_squared_refuses_equal_cells_despite_rounding() -> None:
    # 0.7 averages to a grand mean that differs from 0.7 in the last bit, so
    # SS_total is tiny but not zero; that must not give eta^2 values like 4.0.
    table = _table(lambda *_: 0.7)
    with pytest.raises(ValueError, match="all cell values are equal"):
        eta_squared(table, "auroc")


def test_missing_seed_is_refused() -> None:
    table = _table(lambda c, layer, est, seed: 0.7 + (est == "lw") * 0.1)
    table = table[~((table["concept"] == "c1") & (table["seed"] == 22))]
    with pytest.raises(ValueError, match="same seeds"):
        eta_squared(table, "auroc")
    with pytest.raises(ValueError, match="same seeds"):
        compare(
            table,
            "auroc",
            {"estimator": "lw", "layer_rule": "swept"},
            {"estimator": "mm", "layer_rule": "swept"},
        )


def test_missing_factor_column_is_a_clear_error() -> None:
    table = _table(lambda *_: 0.7).drop(columns="layer_rule")
    with pytest.raises(ValueError, match="missing columns: layer_rule"):
        eta_squared(table, "auroc")


def test_eta_squared_refuses_unbalanced_table() -> None:
    table = _table(lambda c, layer, est, seed: 0.7 + (est == "lw") * 0.1)
    table = table[
        ~(
            (table["concept"] == "c1")
            & (table["estimator"] == "oas")
            & (table["layer_rule"] == "swept")
        )
    ]
    with pytest.raises(ValueError, match="unbalanced"):
        eta_squared(table, "auroc")


# E3 rule


@pytest.mark.parametrize(
    ("mean_diff", "p_holm", "expected"),
    [
        (0.0, 0.5, MATCH),
        (-0.015, 0.2, MATCH),
        (0.015, 0.05, MATCH),
        (-0.05, 0.001, TRAILS),
        (-0.05, 0.2, INCONCLUSIVE),
        (-0.01, 0.001, INCONCLUSIVE),
        (0.05, 0.001, INCONCLUSIVE),
    ],
)
def test_classify_match(mean_diff, p_holm, expected) -> None:
    assert classify_match(mean_diff, p_holm) == expected


# Table formatter


def test_table_always_shows_effect_ci_seeds_n_and_corrected_p() -> None:
    table = _hw_table()
    results = {
        "lw vs mm": compare(table, "auroc", *LW_VS_MM),
        "mm vs lw": compare(table, "auroc", *reversed(LW_VS_MM)),
    }
    text = format_table(family(results))
    lines = text.strip().splitlines()
    assert lines[0] == (
        "| comparison | n | median diff [95% CI] | mean diff ± SD over seeds | p | p (Holm) |"
    )
    assert len(lines) == 4
    assert lines[2].startswith("| lw vs mm | 9 | ")
    # mean(HW_X - HW_Y) = 3.887 / 9 = 0.432; the seed shifts give SD 0.01.
    assert "| 0.432 ± 0.01 (3 seeds) | 0.0391 | 0.0781 |" in lines[2]


def test_table_escapes_pipes_in_names() -> None:
    text = format_table(family({"a | b": compare(_hw_table(), "auroc", *LW_VS_MM)}))
    assert text.splitlines()[2].startswith("| a \\| b | 9 | ")


def test_table_refuses_missing_pieces() -> None:
    table = family({"lw vs mm": compare(_hw_table(), "auroc", *LW_VS_MM)})
    with pytest.raises(ValueError, match="missing columns"):
        format_table(table.drop(columns=["ci_low"]))
    table.loc[0, "p_holm"] = float("nan")
    with pytest.raises(ValueError, match="missing"):
        format_table(table)


def test_table_refuses_results_without_seed_spread() -> None:
    # Bare vectors carry no seeds, so their p-value cannot be printed alone.
    with pytest.raises(ValueError, match="seed spread"):
        format_table(family({"lw vs mm": paired_wilcoxon(HW_X, HW_Y)}))
