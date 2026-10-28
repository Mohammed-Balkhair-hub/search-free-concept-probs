"""A small synthetic repository for the T09 pipeline tests.

`build_root(tmp_path, cfg)` writes, under `tmp_path`, a manifest, split
manifests and an HDF5 cache in the Section 2.3 layout for the TinyLlama model
(22 blocks) with a narrow hidden size. Activations are an item vector shared by
both rows of an item, plus label × d × (k / L) at layer k, plus noise, so the
signal grows with depth and the shuffled-label control is at chance.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from probepipe.data.manifest import rows_path
from probepipe.extract.cache import ACTS, LAST_TOKEN_ID, N_TOKENS, ROW_ID, TRUNCATED, cache_paths
from probepipe.splits import make_splits, splits_path, write_splits
from probepipe.data.surface_features import feature_columns

WORDS = ("alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta")
MODEL = "tinyllama"
DATASET = "mwe"
CACHE = "synthetic"
CONCEPTS = ("agreeableness", "anti-immigration")
HIDDEN = 12
SIGNAL = 3.0


def pair_rows(n_items: int, concept: str) -> pd.DataFrame:
    """Two rows per item with Section 2.2 IDs."""
    records = []
    for index in range(n_items):
        item_id = f"{DATASET}-{concept}-{index:05d}"
        records.append({"row_id": item_id + "-p", "item_id": item_id, "concept": concept, "label": 1})
        records.append({"row_id": item_id + "-n", "item_id": item_id, "concept": concept, "label": 0})
    return pd.DataFrame.from_records(records)


def answers(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Random short answers, unrelated to the label, with their nine surface features."""
    rng = np.random.default_rng(seed)
    out = rows.copy()
    out["answer_text"] = [" " + " ".join(rng.choice(WORDS, size=int(rng.integers(1, 6)))) + "." for _ in range(len(rows))]
    for name, values in feature_columns(out["answer_text"].tolist()).items():
        out[name] = values
    return out


def manifest(items: dict[str, int]) -> pd.DataFrame:
    frames = [pair_rows(n, concept) for concept, n in items.items()]
    rows = pd.concat(frames, ignore_index=True)
    rows = rows.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    rows = answers(rows, seed=5)
    rows["label"] = rows["label"].astype("int8")
    return rows


def activations(rows: pd.DataFrame, n_blocks: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(rows["item_id"].to_numpy(), return_inverse=True)
    items = rng.normal(size=(inverse.max() + 1, HIDDEN))
    direction = rng.normal(size=HIDDEN)
    direction *= SIGNAL / np.linalg.norm(direction)
    labels = rows["label"].to_numpy()[:, None]
    acts = np.empty((len(rows), n_blocks + 1, HIDDEN), dtype=np.float16)
    for layer in range(n_blocks + 1):
        noise = rng.normal(size=(len(rows), HIDDEN))
        acts[:, layer, :] = items[inverse] + labels * direction * (layer / n_blocks) + noise
    return acts


def write_cache(path: Path, rows: pd.DataFrame, acts: np.ndarray, cfg, revision: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows, n_layers, hidden = acts.shape
    with h5py.File(path, "w") as handle:
        data = handle.create_dataset(ACTS, data=acts, chunks=(min(int(cfg.cache.chunk_rows), n_rows), 1, hidden))
        handle.create_dataset(ROW_ID, data=rows["row_id"].tolist(), dtype=h5py.string_dtype("utf-8"))
        handle.create_dataset(N_TOKENS, data=np.full(n_rows, 8, dtype=np.int32))
        handle.create_dataset(TRUNCATED, data=np.zeros(n_rows, dtype=np.uint8))
        handle.create_dataset(LAST_TOKEN_ID, data=np.full(n_rows, 7, dtype=np.int32))
        attributes = {
            "model_id": str(cfg.models[MODEL].hub_id),
            "model_revision": revision or str(cfg.models[MODEL].revision),
            "tokenizer_hash": "synthetic",
            "dtype_compute": "bfloat16",
            "storage_dtype": "float16",
            "position": "last",
            "max_len": 512,
            "batch_size": 32,
            "n_blocks": n_layers - 1,
            "hidden_size": hidden,
            "manifest_xxhash": "synthetic",
            "extraction_run_id": "synthetic",
            "git_commit": "synthetic",
            "created_utc": "2026-10-28T00:00:00Z",
            "offloaded": 0,
            "prompt_only": 0,
        }
        for key, value in attributes.items():
            data.attrs[key] = value


def build_root(root: Path, cfg, items: dict[str, int] | None = None, seeds=(11,), revision: str | None = None) -> pd.DataFrame:
    """Write the manifest, the split files of `seeds` and the cache under `root`; return the rows."""
    rows = manifest(items or {concept: 500 for concept in CONCEPTS})
    path = rows_path(cfg, root, DATASET)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(path, index=False)
    for seed in seeds:
        write_splits(make_splits(rows, int(seed), cfg), splits_path(cfg, root, DATASET, int(seed)), cfg)
    cache, _ = cache_paths(cfg, root, MODEL, CACHE)
    write_cache(cache, rows, activations(rows, int(cfg.models[MODEL].blocks), seed=3), cfg, revision)
    return rows
