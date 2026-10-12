"""The HDF5 activation cache of Section 2.3: write, resume, finish, read.

A cache is written as `<name>.partial.h5` and renamed to `<name>.h5` only when
every row is in. Rows are written one window at a time, in manifest order, and
the number of finished windows is stored on the partial file, so a crashed run
continues from the last finished window. Readers open final files only.
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import xxhash
from omegaconf import DictConfig

ACTS = "acts"
ROW_ID = "row_id"
N_TOKENS = "n_tokens"
TRUNCATED = "truncated"
LAST_TOKEN_ID = "last_token_id"
ATTRIBUTES = (
    "model_id",
    "model_revision",
    "tokenizer_hash",
    "dtype_compute",
    "storage_dtype",
    "position",
    "max_len",
    "batch_size",
    "n_blocks",
    "hidden_size",
    "manifest_xxhash",
    "extraction_run_id",
    "git_commit",
    "created_utc",
    "offloaded",
    "prompt_only",
)
# A partial file is resumed only when these match the new run.
IDENTITY = (
    "model_id",
    "model_revision",
    "tokenizer_hash",
    "dtype_compute",
    "storage_dtype",
    "position",
    "max_len",
    "batch_size",
    "n_blocks",
    "hidden_size",
    "manifest_xxhash",
    "prompt_only",
)
_WINDOWS_DONE = "windows_done"
_WINDOW_ROWS = "window_rows"
_PER_ROW = {N_TOKENS: np.int32, TRUNCATED: np.uint8, LAST_TOKEN_ID: np.int32}


class CacheError(Exception):
    """Raised when a cache file is missing, malformed, or cannot be resumed."""


def cache_dir(cfg: DictConfig, root: Path, model: str) -> Path:
    """`data/cache/<model-short>/`, created if missing."""
    path = Path(root) / str(cfg.extract.cache_dirname) / model
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_paths(cfg: DictConfig, root: Path, model: str, name: str) -> tuple[Path, Path]:
    """(final, partial) paths of one cache file."""
    folder = cache_dir(cfg, root, model)
    return folder / f"{name}{cfg.extract.cache_suffix}", folder / f"{name}{cfg.cache.partial_suffix}"


def open_partial(
    path: Path,
    row_ids: list[str],
    identity: dict,
    n_layers: int,
    hidden: int,
    chunk_rows: int,
    window_rows: int,
) -> tuple[h5py.File, int]:
    """Create a partial cache, or reopen one that matches; return it and its finished windows."""
    path = Path(path)
    storage = np.dtype(str(identity["storage_dtype"]))
    if path.exists():
        handle = h5py.File(path, "a")
        try:
            _check_resumable(handle, row_ids, identity, n_layers, hidden, storage, window_rows)
        except CacheError:
            handle.close()
            raise
        return handle, int(handle.attrs[_WINDOWS_DONE])
    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(row_ids)
    handle = h5py.File(path, "w")
    acts = handle.create_dataset(
        ACTS,
        shape=(n_rows, n_layers, hidden),
        dtype=storage,
        chunks=(min(chunk_rows, n_rows), 1, hidden),
    )
    handle.create_dataset(ROW_ID, data=row_ids, dtype=h5py.string_dtype(encoding="utf-8"))
    for name, dtype in _PER_ROW.items():
        handle.create_dataset(name, shape=(n_rows,), dtype=dtype)
    for key in IDENTITY:
        acts.attrs[key] = identity[key]
    handle.attrs[_WINDOW_ROWS] = window_rows
    handle.attrs[_WINDOWS_DONE] = 0
    handle.flush()
    return handle, 0


def write_window(
    handle: h5py.File,
    start: int,
    acts: np.ndarray,
    n_tokens: np.ndarray,
    truncated: np.ndarray,
    last_token_id: np.ndarray,
    window: int,
) -> None:
    """Write one window of rows, then mark it finished."""
    stop = start + len(acts)
    handle[ACTS][start:stop] = acts
    handle[N_TOKENS][start:stop] = n_tokens
    handle[TRUNCATED][start:stop] = truncated
    handle[LAST_TOKEN_ID][start:stop] = last_token_id
    handle.flush()
    handle.attrs[_WINDOWS_DONE] = window + 1
    handle.flush()


def finish(handle: h5py.File, partial: Path, final: Path, attributes: dict) -> None:
    """Write the Section 2.3 attributes, close, and rename the partial file."""
    missing = [key for key in ATTRIBUTES if key not in attributes]
    if missing:
        raise CacheError(f"missing cache attributes {missing}")
    for key in ATTRIBUTES:
        handle[ACTS].attrs[key] = attributes[key]
    for key in (_WINDOWS_DONE, _WINDOW_ROWS):
        if key in handle.attrs:
            del handle.attrs[key]
    handle.close()
    os.replace(partial, final)


def read_row_ids(path: Path) -> list[str]:
    """The `row_id` index of a cache, in stored order."""
    with h5py.File(path, "r") as handle:
        return [str(value) for value in handle[ROW_ID].asstr()[...]]


def read_layer(path: Path, layer: int, row_ids: list[str] | None = None) -> np.ndarray:
    """One layer slab `acts[:, layer, :]` as float32 (Section 2.3 read pattern).

    When `row_ids` is given, the cache's index must equal it, so a consumer never
    pairs activations with the wrong manifest rows.
    """
    with h5py.File(path, "r") as handle:
        if row_ids is not None:
            stored = [str(value) for value in handle[ROW_ID].asstr()[...]]
            if stored != list(row_ids):
                raise CacheError(f"{path}: row_id index differs from the rows asked for")
        return handle[ACTS][:, layer, :].astype(np.float32)


def read_attributes(path: Path) -> dict:
    """The attributes on `acts`."""
    with h5py.File(path, "r") as handle:
        return {key: _plain(value) for key, value in handle[ACTS].attrs.items()}


def acts_xxhash(path: Path) -> str:
    """xxhash of the `acts` payload, read one layer slab at a time."""
    hasher = xxhash.xxh64()
    with h5py.File(path, "r") as handle:
        acts = handle[ACTS]
        for layer in range(acts.shape[1]):
            hasher.update(np.ascontiguousarray(acts[:, layer, :]).tobytes())
    return hasher.hexdigest()


def validate_cache(path: Path, row_ids: list[str] | None = None) -> dict:
    """Check a final cache against Section 2.3; return its attributes."""
    path = Path(path)
    if not path.is_file():
        raise CacheError(f"{path}: no such cache")
    with h5py.File(path, "r") as handle:
        for name in (ACTS, ROW_ID, *_PER_ROW):
            if name not in handle:
                raise CacheError(f"{path}: missing dataset {name}")
        acts = handle[ACTS]
        attributes = {key: _plain(value) for key, value in acts.attrs.items()}
        missing = [key for key in ATTRIBUTES if key not in attributes]
        if missing:
            raise CacheError(f"{path}: missing attributes {missing}")
        if _WINDOWS_DONE in handle.attrs:
            raise CacheError(f"{path}: carries partial-file progress; it was not finished")
        n_rows, n_layers, hidden = acts.shape
        if n_layers != int(attributes["n_blocks"]) + 1 or hidden != int(attributes["hidden_size"]):
            raise CacheError(f"{path}: acts shape {acts.shape} does not match n_blocks and hidden_size")
        if acts.dtype != np.dtype(str(attributes["storage_dtype"])):
            raise CacheError(f"{path}: acts dtype {acts.dtype} is not {attributes['storage_dtype']}")
        if acts.chunks is None or acts.chunks[1:] != (1, hidden):
            raise CacheError(f"{path}: acts chunks {acts.chunks} are not (rows, 1, D)")
        for name, dtype in _PER_ROW.items():
            if handle[name].shape != (n_rows,) or handle[name].dtype != np.dtype(dtype):
                raise CacheError(f"{path}: {name} is not {np.dtype(dtype)} of length {n_rows}")
        stored = [str(value) for value in handle[ROW_ID].asstr()[...]]
        if len(stored) != n_rows or len(set(stored)) != n_rows:
            raise CacheError(f"{path}: row_id is not a unique index of length {n_rows}")
        if row_ids is not None and stored != list(row_ids):
            raise CacheError(f"{path}: row_id order differs from the manifest selection")
        if np.any(handle[N_TOKENS][...] <= 0):
            raise CacheError(f"{path}: a row has no tokens")
    return attributes


def _check_resumable(handle, row_ids, identity, n_layers, hidden, storage, window_rows) -> None:
    if _WINDOWS_DONE not in handle.attrs or ACTS not in handle:
        raise CacheError(f"{handle.filename}: not a partial cache; delete it to start over")
    acts = handle[ACTS]
    for key in IDENTITY:
        stored = _plain(acts.attrs.get(key))
        if stored != _plain(identity[key]):
            raise CacheError(
                f"{handle.filename}: {key} is {stored!r}, this run has {identity[key]!r}; "
                "delete the partial file to start over"
            )
    if acts.shape != (len(row_ids), n_layers, hidden) or acts.dtype != storage:
        raise CacheError(f"{handle.filename}: shape or dtype differs; delete it to start over")
    if int(handle.attrs[_WINDOW_ROWS]) != window_rows:
        raise CacheError(f"{handle.filename}: written with another window size; delete it to start over")
    if [str(value) for value in handle[ROW_ID].asstr()[...]] != list(row_ids):
        raise CacheError(f"{handle.filename}: row_id index differs; delete it to start over")


def _plain(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value
