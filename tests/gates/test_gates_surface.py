"""Task T10 surface-feature gate (test a)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from synthetic import constant_features, longer_positive_answers, pair_rows

from probepipe.config.loader import load_config
from probepipe.gates import result_concepts, surface_gate, surface_gate_rows, within_item_shuffle
from probepipe.splits import make_splits

CFG = load_config()
SEED = 11
ROWS = longer_positive_answers(pair_rows(2000), seed=0)
SPLITS = make_splits(ROWS, SEED, CFG)


def test_a_longer_positives_are_rejected() -> None:
    result = surface_gate(ROWS, SPLITS, SEED, CFG)
    print(f"surface_auroc_real={result.statistic:.6f} decision={result.decision}")
    assert result.statistic >= 0.95
    assert result.decision == "reject"
    assert result.n_fit_rows == int((SPLITS["split"] == "fit").sum())
    assert result.n_thr_rows == int((SPLITS["split"] == "thr").sum())


def test_a_same_texts_with_shuffled_labels_pass() -> None:
    shuffled = ROWS.assign(label=within_item_shuffle(ROWS["label"], ROWS["item_id"], SEED, 0, CFG))
    result = surface_gate(shuffled, SPLITS, SEED, CFG)
    print(f"surface_auroc_shuffled={result.statistic:.6f} decision={result.decision}")
    assert result.statistic < 0.60
    assert result.decision == "pass"


def test_identical_features_give_exactly_one_half_without_warnings() -> None:
    rows = constant_features(ROWS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = surface_gate(rows, SPLITS, SEED, CFG)
    assert result.statistic == 0.5
    assert result.decision == "pass"


def test_missing_features_are_refused() -> None:
    rows = ROWS.copy()
    rows.loc[0, "n_chars_answer"] = np.nan
    with pytest.raises(ValueError, match="add_surface_features"):
        surface_gate(rows, SPLITS, SEED, CFG)


def test_wrong_seed_is_refused() -> None:
    with pytest.raises(ValueError, match="seed"):
        surface_gate(ROWS, SPLITS, 22, CFG)


def test_surface_gate_rows_pool_result_concepts_only() -> None:
    concepts = result_concepts(CFG)[:2]
    held_out = next(str(e.name) for e in CFG.concepts.entries if str(e.role) == "held_out")
    mwe = pd.concat(
        [
            longer_positive_answers(pair_rows(150, concept=name, dataset="mwe"), seed=index)
            for index, name in enumerate([*concepts, held_out])
        ],
        ignore_index=True,
    )
    tqa = constant_features(longer_positive_answers(pair_rows(150, concept="tqa", dataset="tqa"), seed=9))
    data = {"mwe": mwe, "tqa": tqa}

    def splits_for(dataset: str, seed: int) -> pd.DataFrame:
        return make_splits(data[dataset], seed, CFG)

    rows = surface_gate_rows(data, splits_for, "run", CFG)
    seeds = [int(seed) for seed in CFG.seeds.experiments]
    assert len(rows) == len(seeds) * (1 + len(concepts) + 1)
    assert set(rows["concept"]) == {"mwe", *concepts, "tqa"}
    assert held_out not in set(rows["concept"])
    assert (rows["model"] == "none").all() and (rows["estimator"] == "none").all()
    assert (rows["layer"] == -1).all() and (rows["sweep_point"] == 0).all()
    assert (rows["n_target"] == -1).all()
    pooled = rows[(rows["concept"] == "mwe") & (rows["seed"] == SEED)].iloc[0]
    fit = splits_for("mwe", SEED)
    fit = fit[(fit["split"] == "fit") & fit["concept"].isin(concepts)]
    assert pooled["n_train"] == len(fit)
    tqa_rows = rows[rows["concept"] == "tqa"]
    assert (tqa_rows["statistic"] == 0.5).all() and (tqa_rows["decision"] == "pass").all()
