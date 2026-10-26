"""Task T04 split tests on small synthetic manifests (CPU, CI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from probepipe.config.loader import load_config
from probepipe.data.hashes import xxhash_file
from probepipe.schemas.errors import SchemaError
from probepipe.schemas.splits import validate_splits
from probepipe.splits import (
    COLUMNS,
    SplitError,
    make_splits,
    split_seeds,
    split_sizes,
    subsample_fit,
    table_xxhash,
    write_splits,
)

CFG = load_config()
SEED = 11


def synthetic_rows(items_per_concept: dict[str, int]) -> pd.DataFrame:
    """Two rows per item, IDs in the Section 2.2 pattern, deliberately unsorted."""
    records = []
    for concept, n_items in items_per_concept.items():
        for index in reversed(range(n_items)):
            item_id = f"mwe-{concept}-{index:05d}"
            records.append({"row_id": item_id + "-p", "item_id": item_id, "concept": concept, "label": 1})
            records.append({"row_id": item_id + "-n", "item_id": item_id, "concept": concept, "label": 0})
    return pd.DataFrame.from_records(records)


ROWS = synthetic_rows({"alpha": 101, "beta": 40, "gamma": 7})


def items_of(splits: pd.DataFrame) -> pd.DataFrame:
    return splits.drop_duplicates("item_id")


def test_rounding_sweep_within_one_item_and_toward_fit() -> None:
    fractions = {
        "fit": float(CFG.splits.fit_fraction),
        "thr": float(CFG.splits.thr_fraction),
        "test": float(CFG.splits.test_fraction),
    }
    tolerance = float(CFG.splits.proportion_tolerance_items)
    for n in range(1, 2001):
        counts = dict(zip(("fit", "thr", "test"), split_sizes(n, CFG)))
        assert sum(counts.values()) == n
        assert min(counts.values()) >= 0
        assert counts["fit"] >= n * fractions["fit"], n
        for name, count in counts.items():
            # same comparison as the Section 2.4.2 validator
            assert not abs(count - n * fractions[name]) > tolerance, (n, name, count)


def test_rounding_examples() -> None:
    assert split_sizes(1000, CFG) == (500, 200, 300)
    assert split_sizes(817, CFG) == (409, 163, 245)
    assert split_sizes(9, CFG) == (5, 2, 2)


def test_columns_dtypes_and_row_order() -> None:
    splits = make_splits(ROWS, SEED, CFG)
    assert tuple(splits.columns) == COLUMNS
    assert str(splits["seed"].dtype) == "int32"
    assert str(splits["cv_fold"].dtype) == "int8"
    assert str(splits["fit_rank"].dtype) == "int32"
    assert splits["row_id"].tolist() == sorted(ROWS["row_id"])
    assert (splits["seed"] == SEED).all()


def test_a_validator_passes(tmp_path: Path) -> None:
    path = tmp_path / "splits_s11.parquet"
    write_splits(make_splits(ROWS, SEED, CFG), path, CFG)
    validate_splits(path)


def test_validator_rejects_a_broken_pair(tmp_path: Path) -> None:
    splits = make_splits(ROWS, SEED, CFG)
    fit_row = splits.index[splits["split"] == "fit"][0]
    splits.loc[fit_row, "split"] = "test"
    path = tmp_path / "splits_bad.parquet"
    write_splits(splits, path, CFG)
    with pytest.raises(SchemaError):
        validate_splits(path)


def test_b_regenerating_gives_identical_hashes(tmp_path: Path) -> None:
    first = make_splits(ROWS, SEED, CFG)
    second = make_splits(ROWS.sample(frac=1.0, random_state=0), SEED, CFG)
    assert table_xxhash(first) == table_xxhash(second)
    file_one = write_splits(first, tmp_path / "one.parquet", CFG)
    file_two = write_splits(second, tmp_path / "two.parquet", CFG)
    assert file_one == file_two
    assert xxhash_file(tmp_path / "one.parquet", int(CFG.hash_chunk_bytes)) == file_one


def test_c_no_item_in_two_splits_and_pairs_share_split_fold_rank() -> None:
    splits = make_splits(ROWS, SEED, CFG)
    per_item = splits.groupby("item_id").agg(
        rows=("row_id", "size"),
        splits=("split", "nunique"),
        folds=("cv_fold", "nunique"),
        ranks=("fit_rank", "nunique"),
    )
    assert (per_item["rows"] == 2).all()
    assert (per_item[["splits", "folds", "ranks"]] == 1).all().all()


def test_per_concept_proportions() -> None:
    items = items_of(make_splits(ROWS, SEED, CFG))
    for concept, group in items.groupby("concept"):
        counts = group["split"].value_counts()
        expected = split_sizes(len(group), CFG)
        assert (counts.get("fit", 0), counts.get("thr", 0), counts.get("test", 0)) == expected, concept


def test_fit_rank_and_cv_fold_are_consistent() -> None:
    items = items_of(make_splits(ROWS, SEED, CFG))
    n_folds = int(CFG.splits.n_cv_folds)
    for _, group in items.groupby("concept"):
        fit = group[group["split"] == "fit"]
        assert sorted(fit["fit_rank"]) == list(range(len(fit)))
        assert (fit["cv_fold"] == fit["fit_rank"] % n_folds).all()
        other = group[group["split"] != "fit"]
        assert (other["cv_fold"] == int(CFG.splits.cv_fold_outside_fit)).all()
        assert (other["fit_rank"] == int(CFG.splits.fit_rank_outside_fit)).all()


def test_different_seeds_give_different_splits() -> None:
    first = make_splits(ROWS, 11, CFG)
    second = make_splits(ROWS, 22, CFG)
    assert table_xxhash(first.assign(seed=0)) != table_xxhash(second.assign(seed=0))


def test_split_follows_the_seeded_generator_with_offset() -> None:
    """Reproduce one concept's cut by hand: sorted IDs permuted by default_rng(seed + offset)."""
    offset = int(CFG.seeds.numpy_offsets.splits)
    rows = synthetic_rows({"alpha": 50})
    splits = items_of(make_splits(rows, SEED, CFG)).set_index("item_id")
    ids = np.array(sorted(rows["item_id"].unique()), dtype=object)
    permuted = ids[np.random.default_rng(SEED + offset).permutation(len(ids))]
    n_fit, _, _ = split_sizes(len(ids), CFG)
    assert splits.loc[list(permuted[:n_fit]), "fit_rank"].tolist() == list(range(n_fit))
    shifted = ids[np.random.default_rng(SEED + offset + 1).permutation(len(ids))]
    assert splits.loc[list(shifted[:n_fit]), "fit_rank"].tolist() != list(range(n_fit))


def test_concept_split_does_not_depend_on_other_concepts() -> None:
    alone = make_splits(ROWS[ROWS["concept"] == "beta"], SEED, CFG)
    together = make_splits(ROWS, SEED, CFG)
    assert table_xxhash(alone) == table_xxhash(together[together["concept"] == "beta"])


def test_subsample_fit_is_nested_and_sized() -> None:
    splits = make_splits(ROWS, SEED, CFG)
    previous: set[str] = set()
    for n in (2, 4, 6, 8):
        chosen = subsample_fit(splits, n, CFG)
        assert (chosen["split"] == "fit").all()
        per_concept = chosen.groupby("concept")["row_id"].size()
        assert (per_concept == n).all()
        ids = set(chosen["row_id"])
        assert previous <= ids
        previous = ids


def test_subsample_fit_rejects_bad_n() -> None:
    splits = make_splits(ROWS, SEED, CFG)
    with pytest.raises(SplitError):
        subsample_fit(splits, 3, CFG)
    with pytest.raises(SplitError):
        subsample_fit(splits, 0, CFG)
    gamma_fit = split_sizes(7, CFG)[0]
    with pytest.raises(SplitError):
        subsample_fit(splits, 2 * (gamma_fit + 1), CFG)


def test_split_seeds_follow_config() -> None:
    experiments = [int(seed) for seed in CFG.seeds.experiments]
    e6 = [int(seed) for seed in CFG.seeds.e6]
    assert split_seeds(CFG, "haluqa") == experiments
    for dataset in CFG.splits.e6_datasets:
        assert sorted(split_seeds(CFG, str(dataset))) == sorted(set(experiments) | set(e6))
