"""Which manifest rows go into a cache, in which order, and the cache's name.

A cache holds rows in manifest order (Section 2.3). The development cache of
T03 holds the development concepts plus the held-out concepts; a prompt-only
cache holds the S0 subset of Section 3.3 with the answer left off.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
from omegaconf import DictConfig

_HELD_OUT = "held_out"
_COLUMNS = ("row_id", "item_id", "concept", "prompt_text", "answer_text", "text")


class SelectionError(Exception):
    """Raised when a subset names a concept the manifest does not have."""


@dataclass(frozen=True)
class Selection:
    """The rows of one cache file, in manifest order."""

    name: str
    dataset: str
    row_ids: list[str]
    texts: list[str]
    answers: list[str]
    prompt_only: bool
    manifest_positions: np.ndarray


def cache_name(
    cfg: DictConfig,
    dataset: str,
    subset: str | None = None,
    prompt_only: bool = False,
    limit_rows: int | None = None,
) -> str:
    """File stem: `<dataset>[_<subset>][_prompt_only][_limit<N>]`, e.g. `mwe_dev`."""
    parts = [dataset]
    if subset is not None:
        parts.append(subset)
    if prompt_only:
        parts.append(str(cfg.extract.prompt_only_tag))
    if limit_rows is not None:
        parts.append(f"{cfg.extract.limit_tag}{int(limit_rows)}")
    return str(cfg.extract.name_separator).join(parts)


def subset_concepts(cfg: DictConfig, subset: str | None) -> list[str] | None:
    """The concepts of a named subset; None means every concept of the manifest.

    The only subset is the development one: the development concepts of
    `extract.dev_concepts` followed by the held-out concepts of `concepts.yaml`.
    """
    if subset is None:
        return None
    if subset != str(cfg.extract.dev_subset):
        raise SelectionError(f"unknown subset {subset}; known: {cfg.extract.dev_subset}")
    dev = [str(name) for name in cfg.extract.dev_concepts]
    held_out = [str(entry.name) for entry in cfg.concepts.entries if str(entry.role) == _HELD_OUT]
    overlap = sorted(set(dev) & set(held_out))
    if overlap:
        raise SelectionError(f"development concepts are also held out: {overlap}")
    return dev + held_out


def prompt_only_items(item_ids: np.ndarray, concepts: np.ndarray, n_items: int, seed: int) -> set[str]:
    """The S0 items: `n_items` per concept, drawn with a generator seeded by `seed`.

    Each concept gets its own generator on its sorted item IDs, so a concept's
    subset does not depend on which other concepts are in the cache.
    """
    chosen: set[str] = set()
    for concept in sorted(set(concepts.tolist())):
        items = np.array(sorted(set(item_ids[concepts == concept].tolist())), dtype=object)
        rng = np.random.default_rng(seed)
        take = min(n_items, len(items))
        picks = rng.choice(len(items), size=take, replace=False)
        chosen.update(str(item) for item in items[picks])
    return chosen


def select_rows(
    cfg: DictConfig,
    table: pa.Table,
    dataset: str,
    subset: str | None = None,
    prompt_only: bool = False,
    limit_rows: int | None = None,
) -> Selection:
    """Pick the rows of one cache from a row manifest, keeping manifest order."""
    columns = {name: np.array(table.column(name).to_pylist(), dtype=object) for name in _COLUMNS}
    concepts = columns["concept"]
    mask = np.ones(len(concepts), dtype=bool)
    wanted = subset_concepts(cfg, subset)
    if wanted is not None:
        present = set(concepts.tolist())
        missing = [name for name in wanted if name not in present]
        if missing:
            raise SelectionError(f"{dataset} manifest has no concept {missing}")
        mask &= np.isin(concepts, wanted)
    if prompt_only:
        items = prompt_only_items(
            columns["item_id"][mask],
            concepts[mask],
            int(cfg.prompts.prompt_only_items),
            int(cfg.seeds.prompt_only),
        )
        mask &= np.isin(columns["item_id"], list(items))
    positions = np.flatnonzero(mask)
    if limit_rows is not None:
        # Rows come in item pairs, so an odd limit is rounded down to keep both rows.
        positions = positions[: int(limit_rows) - int(limit_rows) % 2]
    texts = columns["prompt_text"] if prompt_only else columns["text"]
    answers = [""] * len(positions) if prompt_only else [str(v) for v in columns["answer_text"][positions]]
    return Selection(
        name=cache_name(cfg, dataset, subset, prompt_only, limit_rows),
        dataset=dataset,
        row_ids=[str(value) for value in columns["row_id"][positions]],
        texts=[str(value) for value in texts[positions]],
        answers=answers,
        prompt_only=prompt_only,
        manifest_positions=positions,
    )
