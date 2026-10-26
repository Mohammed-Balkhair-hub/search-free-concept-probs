"""Task T04 acceptance tests on the real manifests, split files and cache.

Each test skips when its files are absent (CI has no `data/`). Run
`scripts/make_splits.py` first so the split files exist.
"""

from __future__ import annotations

import pandas as pd
import pytest

from probepipe.config.loader import load_config, repo_root
from probepipe.data.manifest import rows_path
from probepipe.extract.cache import cache_paths
from probepipe.extract.selection import cache_name
from probepipe.schemas.splits import validate_splits
from probepipe.splits import (
    copied_layer,
    make_splits,
    read_splits,
    s0_numeric,
    split_seeds,
    splits_path,
    table_xxhash,
)

CFG = load_config()
ROOT = repo_root()
DATASETS = [str(name) for name in CFG.data.build_datasets]
SPLIT_FILES = [(dataset, seed) for dataset in DATASETS for seed in split_seeds(CFG, dataset)]


def manifest(dataset: str) -> pd.DataFrame:
    path = rows_path(CFG, ROOT, dataset)
    if not path.is_file():
        pytest.skip(f"{path} is absent")
    return pd.read_parquet(path, columns=["row_id", "item_id", "concept", "label"])


def split_file(dataset: str, seed: int):
    path = splits_path(CFG, ROOT, dataset, seed)
    if not path.is_file():
        pytest.skip(f"{path} is absent; run scripts/make_splits.py")
    return path


def test_thirty_three_split_files_are_expected() -> None:
    assert len(SPLIT_FILES) == 33


@pytest.mark.parametrize(("dataset", "seed"), SPLIT_FILES)
def test_a_split_file_passes_the_validator(dataset: str, seed: int) -> None:
    validate_splits(split_file(dataset, seed))


@pytest.mark.parametrize("dataset", DATASETS)
def test_b_regenerating_gives_the_stored_table_hash(dataset: str) -> None:
    seed = int(CFG.seeds.experiments[0])
    stored = read_splits(split_file(dataset, seed))
    assert table_xxhash(make_splits(manifest(dataset), seed, CFG)) == table_xxhash(stored)


@pytest.mark.parametrize("dataset", DATASETS)
def test_c_split_file_covers_every_row_once(dataset: str) -> None:
    seed = int(CFG.seeds.experiments[0])
    stored = read_splits(split_file(dataset, seed))
    rows = manifest(dataset)
    assert sorted(stored["row_id"]) == sorted(rows["row_id"])
    per_item = stored.groupby("item_id")[["split", "cv_fold", "fit_rank"]].nunique()
    assert (per_item == 1).all().all()


def test_d_tqa_threshold_split_has_enough_negatives() -> None:
    rows = manifest("tqa").set_index("row_id")
    for seed in split_seeds(CFG, "tqa"):
        stored = read_splits(split_file("tqa", seed))
        thr = stored[stored["split"] == str(CFG.splits.names.thr)]
        negatives = int((rows.loc[thr["row_id"], "label"] == int(CFG.labels.negative)).sum())
        assert negatives >= int(CFG.splits.certifiable_thr_negatives)
        assert negatives == 163


def test_e_s0_auroc_on_the_prompt_only_cache() -> None:
    s0 = CFG.s0
    name = cache_name(CFG, str(s0.dataset), str(s0.cache_subset), True, None)
    cache, _ = cache_paths(CFG, ROOT, str(s0.model), name)
    if not cache.is_file():
        pytest.skip(f"{cache} is absent")
    layer = copied_layer(CFG, int(CFG.models[str(s0.model)].blocks))
    stored = read_splits(split_file(str(s0.dataset), int(s0.seed)))
    results = s0_numeric(cache, manifest(str(s0.dataset)), stored, layer, CFG)
    assert len(results) == 8
    for result in results:
        assert abs(result.auroc - float(s0.auroc_expected)) <= float(s0.auroc_tolerance), result
