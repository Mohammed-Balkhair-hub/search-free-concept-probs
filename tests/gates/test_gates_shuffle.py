"""Task T10 within-item shuffle (test c)."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import pair_rows

from probepipe.config.loader import load_config
from probepipe.gates import within_item_shuffle

CFG = load_config()
ROWS = pair_rows(300)


def test_c_exactly_one_positive_per_item() -> None:
    labels = ROWS["label"].to_numpy()
    items = ROWS["item_id"].to_numpy()
    for seed in (11, 22, 33, 110):
        for repetition in range(int(CFG.gates.random_label.repetitions)):
            shuffled = within_item_shuffle(labels, items, seed, repetition, CFG)
            per_item = ROWS.assign(label=shuffled).groupby("item_id")["label"].agg(["sum", "size"])
            assert (per_item["sum"] == 1).all() and (per_item["size"] == 2).all()


def test_input_is_not_mutated() -> None:
    labels = ROWS["label"].to_numpy()
    copy = labels.copy()
    within_item_shuffle(labels, ROWS["item_id"].to_numpy(), 11, 0, CFG)
    assert np.array_equal(labels, copy)


def test_result_per_row_is_independent_of_row_order() -> None:
    first = ROWS.assign(shuffled=within_item_shuffle(ROWS["label"], ROWS["item_id"], 11, 3, CFG))
    permuted = ROWS.sample(frac=1.0, random_state=1).reset_index(drop=True)
    second = permuted.assign(shuffled=within_item_shuffle(permuted["label"], permuted["item_id"], 11, 3, CFG))
    merged = first.merge(second, on="row_id", suffixes=("_a", "_b"))
    assert len(merged) == len(ROWS)
    assert (merged["shuffled_a"] == merged["shuffled_b"]).all()


def test_repetitions_and_seeds_differ() -> None:
    labels, items = ROWS["label"].to_numpy(), ROWS["item_id"].to_numpy()
    draws = [within_item_shuffle(labels, items, 11, r, CFG) for r in range(5)]
    for a in range(len(draws)):
        for b in range(a + 1, len(draws)):
            assert not np.array_equal(draws[a], draws[b])
    assert not np.array_equal(draws[0], within_item_shuffle(labels, items, 22, 0, CFG))


def test_about_half_the_items_swap() -> None:
    labels = ROWS["label"].to_numpy()
    shuffled = within_item_shuffle(labels, ROWS["item_id"].to_numpy(), 11, 0, CFG)
    swapped_items = (shuffled != labels).sum() / 2
    assert 0.4 * 300 < swapped_items < 0.6 * 300


def test_generator_seed_formula() -> None:
    labels, items = ROWS["label"].to_numpy(), ROWS["item_id"].to_numpy()
    multiplier = int(CFG.gates.random_label.seed_multiplier)
    swap = np.random.default_rng(11 * multiplier + 4).random(300) < float(CFG.gates.random_label.swap_probability)
    sorted_items = np.unique(items.astype(str))
    expected = labels.copy()
    flipped = np.isin(items.astype(str), sorted_items[swap])
    expected[flipped] = 1 - labels[flipped]
    assert np.array_equal(within_item_shuffle(labels, items, 11, 4, CFG), expected)


def test_repetition_must_stay_below_the_multiplier() -> None:
    multiplier = int(CFG.gates.random_label.seed_multiplier)
    labels, items = ROWS["label"].to_numpy(), ROWS["item_id"].to_numpy()
    within_item_shuffle(labels, items, 11, multiplier - 1, CFG)
    with pytest.raises(ValueError, match="collide"):
        within_item_shuffle(labels, items, 11, multiplier, CFG)
    with pytest.raises(ValueError):
        within_item_shuffle(labels, items, 11, -1, CFG)


def test_broken_items_are_refused() -> None:
    with pytest.raises(ValueError, match="one positive"):
        within_item_shuffle(np.array([1, 1]), np.array(["a", "a"]), 11, 0, CFG)
    with pytest.raises(ValueError, match="one positive"):
        within_item_shuffle(np.array([1]), np.array(["a"]), 11, 0, CFG)
