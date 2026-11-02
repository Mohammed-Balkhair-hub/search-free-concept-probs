"""Task T16: the Section 5.4 classification, sweep counts, the known-good list and the study blocks (CPU, CI)."""

from __future__ import annotations

import importlib.util
import itertools

import numpy as np
import pandas as pd
import pytest

from probepipe.config.loader import load_config, repo_root
from probepipe.gates.table import (
    FALSE,
    MIXED,
    NONE,
    TRUE,
    classify,
    classify_unit,
    known_good,
    majority,
    study_rates,
    study_repetitions,
    sweep_counts,
    wilson,
)

CFG = load_config()
ESTIMATORS = ("mm", "lw", "oas", "cvlr")
SEEDS = (11, 22, 33)


def _script():
    path = repo_root() / "scripts" / "gate_table.py"
    spec = importlib.util.spec_from_file_location("t16_gate_table", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unit(rejected: set[tuple[str, int]], gate: str = "signal", point: int = 0, concept: str = "c") -> pd.DataFrame:
    """One unit's settings: every estimator × seed, `reject` where listed, else `pass`."""
    return pd.DataFrame(
        [
            {"dataset": "mwe", "concept": concept, "gate": gate, "sweep_point": point, "cutoff": 0.65,
             "estimator": e, "seed": s, "decision": "reject" if (e, s) in rejected else "pass"}
            for e, s in itertools.product(ESTIMATORS, SEEDS)
        ]
    )


def surface_unit(rejected_seeds: set[int]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"dataset": "haluqa", "concept": "haluqa", "gate": "surface", "sweep_point": 0, "cutoff": 0.9,
          "estimator": "none", "seed": s, "decision": "reject" if s in rejected_seeds else "pass"} for s in SEEDS]
    )


def test_true_rejection_needs_every_estimator_in_two_seeds() -> None:
    every = {(e, s) for e in ESTIMATORS for s in (11, 22)}
    assert classify_unit(unit(every), CFG) == TRUE
    one_short = every - {("cvlr", 22)}
    assert classify_unit(unit(one_short), CFG) == MIXED


def test_false_rejection_is_one_estimator_or_one_seed() -> None:
    assert classify_unit(unit({("mm", 11), ("mm", 22), ("mm", 33)}), CFG) == FALSE
    assert classify_unit(unit({("mm", 11), ("lw", 11)}), CFG) == FALSE
    assert classify_unit(unit({("mm", 11), ("lw", 22)}), CFG) == MIXED
    assert classify_unit(unit(set()), CFG) == NONE


def test_surface_units_count_seeds_only() -> None:
    assert classify_unit(surface_unit({11, 22}), CFG) == TRUE
    assert classify_unit(surface_unit({33}), CFG) == FALSE
    assert classify_unit(surface_unit(set()), CFG) == NONE


def test_sweep_counts_and_rates() -> None:
    rows = pd.concat(
        [
            unit({(e, s) for e in ESTIMATORS for s in SEEDS}, concept="a"),
            unit({("mm", 11)}, concept="b"),
            unit(set(), concept="c"),
            unit({("mm", 11), ("lw", 22)}, concept="d"),
        ],
        ignore_index=True,
    )
    counts = sweep_counts(classify(rows, CFG)).iloc[0]
    assert (counts["units"], counts["true"], counts["false"], counts["mixed"]) == (4, 1, 1, 1)
    assert counts["false_share_of_rejections"] == pytest.approx(1 / 3)
    assert counts["false_rate_per_unit"] == pytest.approx(1 / 4)


def test_study_blocks_are_disjoint_and_after_the_canonical_repetitions() -> None:
    n = int(CFG.gates.false_rejection.known_good_repetitions)
    blocks = [set(study_repetitions(k, CFG)) for k in range(n)]
    canonical = set(range(int(CFG.gates.random_label.repetitions)))
    assert all(len(block) == int(CFG.gates.random_label.repetitions) for block in blocks)
    assert all(not (a & b) for a, b in itertools.combinations(blocks, 2))
    assert all(not (block & canonical) for block in blocks)
    assert max(max(block) for block in blocks) < int(CFG.gates.random_label.seed_multiplier)


def test_wilson_interval() -> None:
    low, high = wilson(0, 200, CFG)
    assert low == pytest.approx(0, abs=1e-12) and high == pytest.approx(0.01884, abs=1e-4)
    low, high = wilson(2, 200, CFG)
    assert low < 0.01 < high


def test_study_rates_at_every_delta() -> None:
    study = pd.DataFrame({"statistic": [0.50, 0.54, 0.56, 0.60]})
    rates = study_rates(study, CFG).set_index("delta")
    assert rates.loc[0.05, "rejections"].tolist() == [2, 2]  # canonical δ and its sweep point
    assert rates.loc[0.03, "rejections"] == 3  # cut-off 0.53: 0.54, 0.56, 0.60
    assert rates.loc[0.08, "rejections"] == 1  # cut-off 0.58: 0.60


def test_majority_of_seeds() -> None:
    assert majority(pd.Series(["reject", "reject", "pass"]), CFG) == "reject"
    assert majority(pd.Series(["warn", "warn", "reject"]), CFG) == "warn"
    assert majority(pd.Series(["reject", "warn", "pass"]), CFG) == "pass"


def test_known_good_ranks_by_the_chosen_variant() -> None:
    rng = np.random.default_rng(0)
    records = []
    for index, concept in enumerate(f"c{i:02d}" for i in range(15)):
        for seed, estimator in itertools.product(SEEDS, ESTIMATORS):
            value = 0.9 + index * 0.005 + (0.05 if estimator == "lw" and index == 0 else 0) + rng.normal(0, 1e-4)
            records.append({"experiment": "E1", "layer_rule": "swept", "estimator": estimator, "eval_split": "test",
                            "label_mode": "real", "threshold_rule": "none", "metric": "auroc", "value": value,
                            "concept": concept, "seed": seed})
    chosen = known_good(pd.DataFrame(records), CFG)
    assert list(chosen.index) == [f"c{i:02d}" for i in range(14, 4, -1)]


def test_known_good_block_round_trip_and_is_never_changed(tmp_path) -> None:
    module = _script()
    values = pd.Series({"b-concept": 0.99, "a-concept": 0.98})
    block = module.known_good_block(values, CFG)
    assert module.read_known_good("# Gates\n\n" + block) == ["b-concept", "a-concept"]
    assert module.read_known_good("# Gates\n") == []
