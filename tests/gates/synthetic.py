"""Synthetic manifests and activations shared by the T10 gate tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from probepipe.data.manifest import SURFACE_COLUMNS
from probepipe.data.surface_features import feature_columns
from probepipe.splits import make_splits

WORDS = ("alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta")


def pair_rows(n_items: int, concept: str = "toy", dataset: str = "toy") -> pd.DataFrame:
    """Two rows per item, Section 2.2 IDs, positive row first."""
    records = []
    for index in range(n_items):
        item_id = f"{dataset}-{concept}-{index:05d}"
        records.append({"row_id": item_id + "-p", "item_id": item_id, "concept": concept, "label": 1})
        records.append({"row_id": item_id + "-n", "item_id": item_id, "concept": concept, "label": 0})
    return pd.DataFrame.from_records(records)


def longer_positive_answers(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Answers where the positive row always has more words than its negative row."""
    rng = np.random.default_rng(seed)
    answers = []
    for _, group in rows.groupby("item_id", sort=False):
        short = int(rng.integers(1, 5))
        extra = int(rng.integers(3, 7))
        for label in group["label"]:
            n_words = short + extra if label == 1 else short
            answers.append(" " + " ".join(rng.choice(WORDS, size=n_words)) + ".")
    out = rows.copy()
    out["answer_text"] = answers
    return with_features(out)


def with_features(rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    for name, values in feature_columns(out["answer_text"].tolist()).items():
        out[name] = values
    return out


def constant_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Every row gets the same nine feature values (the MWE "(A)"/"(B)" case)."""
    out = rows.copy()
    for name in SURFACE_COLUMNS:
        out[name] = np.float32(1)
    return out


def activations(rows: pd.DataFrame, dim: int, signal: float, seed: int) -> np.ndarray:
    """x = item vector + label × d + noise, float32; both rows of an item share the item vector."""
    rng = np.random.default_rng(seed)
    items, inverse = np.unique(rows["item_id"].to_numpy(), return_inverse=True)
    item_vectors = rng.normal(size=(len(items), dim))
    direction = rng.normal(size=dim)
    direction *= signal / np.linalg.norm(direction)
    noise = rng.normal(size=(len(rows), dim))
    x = item_vectors[inverse] + rows["label"].to_numpy()[:, None] * direction + noise
    return x.astype(np.float32)


def split_arrays(rows: pd.DataFrame, x: np.ndarray, seed: int, cfg):
    """(fit, thr) tuples of (x, labels, item_ids), cut 50/20/30 by item with T04's splits."""
    splits = make_splits(rows, seed, cfg).set_index("row_id")["split"]
    split = splits.loc[rows["row_id"]].to_numpy()
    out = []
    for name in (str(cfg.splits.names.fit), str(cfg.splits.names.thr)):
        mask = split == name
        out.append((x[mask], rows["label"].to_numpy()[mask], rows["item_id"].to_numpy()[mask]))
    return out
