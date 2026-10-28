"""The inputs of one pipeline run: a cache, its manifest rows and the split manifests (T09 steps 1–2).

`PipelineInputs` opens the cache read-only and checks it before anything is
fitted:

- the cache passes `validate_cache` (Section 2.3);
- its `model_revision` equals `models.yaml` and its `n_blocks` the model's L;
- its `row_id` index is a subsequence of the manifest in manifest order
  (Section 2.3 "row order"), and every row is in the manifest;
- with `check_registry`, the cache, the manifest and every split file used
  pass the data registry (`require_registered`), so a run never uses a file
  that differs from the shared one.

Layer slabs are read one at a time as float32 and the last
`pipeline.layer_slabs_kept` are kept, so settings ordered by layer read each
slab once.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from probepipe.data.manifest import SURFACE_COLUMNS, rows_path
from probepipe.data.registry import content_hash, require_registered
from probepipe.extract.cache import cache_paths, read_layer, read_row_ids, validate_cache
from probepipe.gates import GateResult, surface_gate
from probepipe.splits import read_splits, splits_path

_SPLITS_KIND = "splits"
_MANIFEST_COLUMNS = ("row_id", "item_id", "concept", "label", *SURFACE_COLUMNS)
POSITION = "position"


class InputError(Exception):
    """Raised when a cache, manifest or split file fails a pipeline check."""


class PipelineInputs:
    """One cache with its manifest rows and split manifests, checked once."""

    def __init__(
        self,
        cfg: DictConfig,
        root: Path,
        model: str,
        dataset: str,
        cache: str,
        check_registry: bool = True,
        log: logging.Logger | None = None,
    ) -> None:
        self.cfg = cfg
        self.root = Path(root)
        self.model = model
        self.dataset = dataset
        self.check_registry = check_registry
        self.log = log or logging.getLogger(__name__)
        self.cache_path, _ = cache_paths(cfg, self.root, model, cache)
        self.manifest_path = rows_path(cfg, self.root, dataset)
        self.attributes = validate_cache(self.cache_path)
        self._check_model()
        self.rows = self._rows()
        if check_registry:
            require_registered(cfg, self.root, self.cache_path)
            require_registered(cfg, self.root, self.manifest_path)
        self.n_blocks = int(self.attributes["n_blocks"])
        self.hidden_size = int(self.attributes["hidden_size"])
        self._slabs: OrderedDict[int, np.ndarray] = OrderedDict()
        self._splits: dict[int, pd.DataFrame] = {}
        self._split_hashes: dict[int, str] = {}
        self._surface: dict[tuple[str, int], GateResult] = {}
        self.log.info(
            "inputs cache %s rows %s n_blocks %s hidden %s model_revision %s",
            self.cache_path, len(self.rows), self.n_blocks, self.hidden_size, self.attributes["model_revision"],
        )

    @property
    def model_revision(self) -> str:
        return str(self.attributes["model_revision"])

    def _check_model(self) -> None:
        spec = self.cfg.models[self.model]
        expected = spec.get("revision", None)
        stored = str(self.attributes["model_revision"])
        if expected is not None and stored != str(expected):
            raise InputError(f"{self.cache_path}: model_revision {stored} differs from models.yaml {expected}")
        if int(self.attributes["n_blocks"]) != int(spec.blocks):
            raise InputError(f"{self.cache_path}: n_blocks {self.attributes['n_blocks']} differs from models.yaml")

    def _rows(self) -> pd.DataFrame:
        """Manifest rows in cache order, with each row's position in the cache."""
        manifest = pd.read_parquet(self.manifest_path, columns=list(_MANIFEST_COLUMNS))
        manifest["manifest_order"] = np.arange(len(manifest))
        cached = pd.DataFrame({"row_id": read_row_ids(self.cache_path)})
        cached[POSITION] = np.arange(len(cached))
        table = cached.merge(manifest, on="row_id", how="left", validate="one_to_one")
        if table["manifest_order"].isna().any():
            raise InputError(f"{self.cache_path}: rows that are not in {self.manifest_path}")
        if not table["manifest_order"].is_monotonic_increasing:
            raise InputError(f"{self.cache_path}: row order differs from the manifest")
        table["label"] = table["label"].astype(np.int64)
        return table.drop(columns="manifest_order")

    def layer(self, layer: int) -> np.ndarray:
        """`acts[:, layer, :]` as float32, all cache rows."""
        if layer in self._slabs:
            self._slabs.move_to_end(layer)
            return self._slabs[layer]
        slab = read_layer(self.cache_path, int(layer))
        self._slabs[layer] = slab
        while len(self._slabs) > int(self.cfg.pipeline.layer_slabs_kept):
            self._slabs.popitem(last=False)
        return slab

    def splits(self, seed: int) -> pd.DataFrame:
        """The split manifest of `seed`, checked against the registry once."""
        if seed not in self._splits:
            path = splits_path(self.cfg, self.root, self.dataset, seed)
            if self.check_registry:
                require_registered(self.cfg, self.root, path)
            self._splits[seed] = read_splits(path)
            self._split_hashes[seed] = content_hash(self.cfg, path, _SPLITS_KIND)
        return self._splits[seed]

    def split_hash(self, seed: int) -> str:
        """The registry hash of the split manifest of `seed` (probe metadata `split_manifest_xxhash`)."""
        self.splits(seed)
        return self._split_hashes[seed]

    def concept_rows(self, concept: str, seed: int) -> pd.DataFrame:
        """The cached rows of one concept with `split`, `cv_fold` and `fit_rank` for `seed`."""
        part = self.rows[self.rows["concept"] == concept]
        if part.empty:
            raise InputError(f"{self.cache_path} has no rows of concept {concept}")
        splits = self.splits(seed)[["row_id", "split", "cv_fold", "fit_rank"]]
        table = part.merge(splits, on="row_id", how="left", validate="one_to_one")
        if table["split"].isna().any():
            raise InputError(f"rows of {concept} are missing from the split manifest of seed {seed}")
        return table

    def surface(self, concept: str, seed: int) -> GateResult:
        """The surface gate of one concept (or of a single-concept dataset) at `seed`, computed once."""
        key = (concept, seed)
        if key not in self._surface:
            part = self.rows[self.rows["concept"] == concept]
            splits = self.splits(seed)
            self._surface[key] = surface_gate(part, splits[splits["row_id"].isin(part["row_id"])], seed, self.cfg)
        return self._surface[key]
