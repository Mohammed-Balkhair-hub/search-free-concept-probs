"""Item-grouped splits of Section 3.4 and the split manifest of Section 2.4.2.

The split file is a pure function of (`rows.parquet`, `seed`): fixed row order
(sorted by `row_id`), fixed column order and types, fixed Parquet settings, and
no timestamp or pandas metadata in the payload.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
from omegaconf import DictConfig

from probepipe.data.hashes import xxhash_file

COLUMNS = ("row_id", "item_id", "concept", "seed", "split", "cv_fold", "fit_rank")
_STRING_COLUMNS = ("row_id", "item_id", "concept", "split")
_DTYPES = {"seed": "int32", "cv_fold": "int8", "fit_rank": "int32"}
_PARTIAL_SUFFIX = ".partial"
_FIELD_END = b"\x00"


class SplitError(Exception):
    """Raised when splits cannot be built or subsampled as asked."""


def split_sizes(n_items: int, cfg: DictConfig) -> tuple[int, int, int]:
    """Item counts (fit, thr, test) for a concept with `n_items` items.

    fit = ceil(fit_fraction * n), so an odd count rounds toward fit (T04 risks);
    thr = floor(thr_fraction * n + 0.5), round half up, never banker's rounding;
    test takes the rest. fit is off by at most +0.5 items and thr by at most
    0.5, so test is off by less than 1 (docs/DECISIONS.md, 2026-10-26).
    """
    n_fit = math.ceil(n_items * float(cfg.splits.fit_fraction))
    n_thr = math.floor(n_items * float(cfg.splits.thr_fraction) + 0.5)
    n_test = n_items - n_fit - n_thr
    if n_test < 0:
        raise SplitError(f"{n_items} items cannot be cut into fit, thr and test")
    return n_fit, n_thr, n_test


def make_splits(rows: pd.DataFrame, seed: int, cfg: DictConfig) -> pd.DataFrame:
    """The split manifest for one dataset and seed (Section 3.4).

    Per concept: sort the item IDs, permute them with
    `default_rng(seed + numpy_offsets.splits)`, and cut in the order fit, thr,
    test. Each concept gets a fresh generator, so its split does not depend on
    which other concepts are in the manifest. `fit_rank` is the item's position
    inside the fit split in permuted order, and `cv_fold` = `fit_rank` mod
    `n_cv_folds`; rows outside fit carry the configured outside values.
    """
    names = cfg.splits.names
    offset = int(cfg.seeds.numpy_offsets.splits)
    n_folds = int(cfg.splits.n_cv_folds)
    outside_fold = int(cfg.splits.cv_fold_outside_fit)
    outside_rank = int(cfg.splits.fit_rank_outside_fit)
    items = rows[["item_id", "concept"]].drop_duplicates("item_id")
    if items.groupby("item_id")["concept"].nunique().gt(1).any():
        raise SplitError("an item_id appears under more than one concept")
    assigned: list[pd.DataFrame] = []
    for concept in sorted(items["concept"].unique()):
        item_ids = np.array(sorted(items.loc[items["concept"] == concept, "item_id"]), dtype=object)
        n_fit, n_thr, _ = split_sizes(len(item_ids), cfg)
        rng = np.random.default_rng(seed + offset)
        permuted = item_ids[rng.permutation(len(item_ids))]
        position = np.arange(len(permuted))
        in_fit = position < n_fit
        split = np.where(
            in_fit, str(names.fit), np.where(position < n_fit + n_thr, str(names.thr), str(names.test))
        )
        assigned.append(
            pd.DataFrame(
                {
                    "item_id": permuted,
                    "split": split,
                    "cv_fold": np.where(in_fit, position % n_folds, outside_fold),
                    "fit_rank": np.where(in_fit, position, outside_rank),
                }
            )
        )
    by_item = pd.concat(assigned, ignore_index=True) if assigned else _empty_assignment()
    frame = rows[["row_id", "item_id", "concept"]].merge(by_item, on="item_id", how="left")
    frame["seed"] = seed
    frame = frame[list(COLUMNS)].sort_values("row_id", kind="mergesort").reset_index(drop=True)
    return frame.astype(_DTYPES)


def subsample_fit(splits: pd.DataFrame, n: int, cfg: DictConfig) -> pd.DataFrame:
    """The n-row training set: the first n/2 items by `fit_rank`, per concept.

    Section 3.4: smaller sets are nested in larger ones because they are
    prefixes of the same ranking. Raises when n is odd or when a concept has
    fewer than n/2 fit items.
    """
    if n <= 0 or n % 2:
        raise SplitError(f"n must be a positive even row count, got {n}")
    wanted = n // 2
    fit = splits[splits["split"] == str(cfg.splits.names.fit)]
    for concept, group in fit.groupby("concept", sort=True):
        available = group["item_id"].nunique()
        if wanted > available:
            raise SplitError(f"concept {concept} has {available} fit items, fewer than n/2 = {wanted}")
    chosen = fit[fit["fit_rank"] < wanted]
    return chosen.sort_values("row_id", kind="mergesort").reset_index(drop=True)


def table_xxhash(splits: pd.DataFrame) -> str:
    """xxhash64 of the table contents sorted by `row_id` (Section 2.4.2).

    Each column contributes its name and its values; strings are UTF-8 with a
    NUL terminator and integers their little-endian bytes at the schema dtype,
    so the hash depends on the data only, not on Parquet or pandas versions.
    """
    frame = splits.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    hasher = xxhash.xxh64()
    for column in COLUMNS:
        hasher.update(column.encode("utf-8") + _FIELD_END)
        if column in _STRING_COLUMNS:
            for value in frame[column].astype(str):
                hasher.update(value.encode("utf-8") + _FIELD_END)
        else:
            values = frame[column].to_numpy(dtype=np.dtype(_DTYPES[column]).newbyteorder("<"))
            hasher.update(np.ascontiguousarray(values).tobytes())
    return hasher.hexdigest()


def arrow_schema() -> pa.Schema:
    """Fixed column order and types of Section 2.4.2."""
    types = {"seed": pa.int32(), "cv_fold": pa.int8(), "fit_rank": pa.int32()}
    return pa.schema(
        [pa.field(name, types.get(name, pa.string()), nullable=False) for name in COLUMNS]
    )


def write_splits(splits: pd.DataFrame, path: Path, cfg: DictConfig) -> str:
    """Write the split manifest with fixed settings; return the file's xxhash."""
    frame = splits.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    table = pa.table({name: frame[name].to_numpy() for name in COLUMNS}, schema=arrow_schema())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + _PARTIAL_SUFFIX)
    pq.write_table(
        table,
        partial,
        compression=str(cfg.data.parquet_compression),
        version=str(cfg.data.parquet_version),
        row_group_size=int(cfg.data.parquet_row_group_size),
        write_statistics=bool(cfg.data.parquet_write_statistics),
        store_schema=True,
    )
    os.replace(partial, path)
    return xxhash_file(path, int(cfg.hash_chunk_bytes))


def read_splits(path: Path) -> pd.DataFrame:
    """Read a split manifest back as a DataFrame."""
    return pd.read_parquet(path)


def splits_path(cfg: DictConfig, root: Path, dataset: str, seed: int) -> Path:
    """`data/manifests/<dataset>/splits_s<seed>.parquet`."""
    name = str(cfg.splits.filename_template).format(seed=seed)
    return Path(root) / str(cfg.data.manifest_dirname) / dataset / name


def split_seeds(cfg: DictConfig, dataset: str) -> list[int]:
    """Seeds that get a split file: the experiment seeds for every dataset, plus
    the E6 seeds for the datasets listed in `splits.e6_datasets`."""
    seeds = [int(seed) for seed in cfg.seeds.experiments]
    if dataset in {str(name) for name in cfg.splits.e6_datasets}:
        seeds += [int(seed) for seed in cfg.seeds.e6 if int(seed) not in seeds]
    return seeds


def _empty_assignment() -> pd.DataFrame:
    return pd.DataFrame({"item_id": [], "split": [], "cv_fold": [], "fit_rank": []})
