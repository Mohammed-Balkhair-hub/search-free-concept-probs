"""Task T04 S0 tests on a synthetic prompt-only cache (CPU, CI)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from probepipe.config.loader import load_config
from probepipe.splits import S0Error, check_prompts, copied_layer, make_splits, s0_numeric

CFG = load_config()
SEED = 11
N_LAYERS = 3
HIDDEN = 8


def rows_with_prompts(items_per_concept: dict[str, int]) -> pd.DataFrame:
    records = []
    for concept, n_items in items_per_concept.items():
        for index in range(n_items):
            item_id = f"mwe-{concept}-{index:05d}"
            prompt = f"question {concept} {index}\n\nAnswer:"
            for suffix, label in (("n", 0), ("p", 1)):
                records.append(
                    {
                        "row_id": f"{item_id}-{suffix}",
                        "item_id": item_id,
                        "concept": concept,
                        "label": label,
                        "prompt_text": prompt,
                    }
                )
    return pd.DataFrame.from_records(records)


def write_cache(path: Path, row_ids: list[str], acts: np.ndarray) -> Path:
    with h5py.File(path, "w") as handle:
        handle.create_dataset("acts", data=acts.astype(np.float16))
        handle.create_dataset("row_id", data=row_ids, dtype=h5py.string_dtype("utf-8"))
    return path


def paired_acts(rows: pd.DataFrame, leak: float = 0.0) -> np.ndarray:
    """Identical vectors for the two rows of an item, plus an optional label leak."""
    rng = np.random.default_rng(0)
    per_item = {item: rng.normal(size=(N_LAYERS, HIDDEN)) for item in rows["item_id"].unique()}
    acts = np.stack([per_item[item] for item in rows["item_id"]])
    acts[:, :, 0] += leak * rows["label"].to_numpy()[:, None]
    return acts


ROWS = rows_with_prompts({"alpha": 60, "beta": 45})


def test_check_prompts_counts_items() -> None:
    assert check_prompts(ROWS) == ROWS["item_id"].nunique()


def test_check_prompts_fails_loudly() -> None:
    broken = ROWS.copy()
    broken.loc[1, "prompt_text"] = broken.loc[1, "prompt_text"] + " "
    with pytest.raises(S0Error, match="1 items"):
        check_prompts(broken)


def test_copied_layer_rounds_half_up() -> None:
    assert copied_layer(CFG, 22) == 13
    assert copied_layer(CFG, 28) == 16
    assert copied_layer(CFG, 24) == 14
    assert copied_layer(CFG, 32) == 18


def test_e_identical_pairs_give_exactly_one_half(tmp_path: Path) -> None:
    cache = write_cache(tmp_path / "po.h5", ROWS["row_id"].tolist(), paired_acts(ROWS))
    splits = make_splits(ROWS, SEED, CFG)
    results = s0_numeric(cache, ROWS, splits, 1, CFG)
    assert [r.concept for r in results] == ["alpha", "beta"]
    for result in results:
        assert result.auroc == 0.5
        assert result.beta_norm == 0.0
        assert result.max_pair_abs_diff == 0.0
        assert result.passed
        assert result.n_pos_eval == result.n_neg_eval == result.n_thr_rows // 2


def test_label_leak_fails_the_check(tmp_path: Path) -> None:
    cache = write_cache(tmp_path / "leak.h5", ROWS["row_id"].tolist(), paired_acts(ROWS, leak=5.0))
    results = s0_numeric(cache, ROWS, make_splits(ROWS, SEED, CFG), 1, CFG)
    assert all(not result.passed for result in results)
    assert all(result.max_pair_abs_diff > 0 for result in results)


def test_cache_in_another_order_is_refused(tmp_path: Path) -> None:
    shuffled = ROWS.sample(frac=1.0, random_state=0)
    cache = write_cache(tmp_path / "order.h5", shuffled["row_id"].tolist(), paired_acts(shuffled))
    with pytest.raises(S0Error, match="row order"):
        s0_numeric(cache, ROWS, make_splits(ROWS, SEED, CFG), 1, CFG)


def test_cache_with_half_an_item_is_refused(tmp_path: Path) -> None:
    partial = ROWS.iloc[1:]
    cache = write_cache(tmp_path / "half.h5", partial["row_id"].tolist(), paired_acts(partial))
    with pytest.raises(S0Error, match="both rows"):
        s0_numeric(cache, ROWS, make_splits(ROWS, SEED, CFG), 1, CFG)
