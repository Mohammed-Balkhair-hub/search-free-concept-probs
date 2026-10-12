"""The extraction loop of Task T03: tokenise, batch by length, hook, write.

Rows are processed one window at a time in manifest order. Inside a window
they are sorted by token count and cut into batches, which removes most
padding; each row's vectors are written back at its manifest position, so the
cache is in manifest order. The same loop runs for on-GPU and offloaded models.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from omegaconf import DictConfig
from tqdm import tqdm

from probepipe.extract.cache import finish, open_partial, write_window
from probepipe.extract.hooks import LayerTaps, decoder_of
from probepipe.extract.selection import Selection
from probepipe.extract.tokens import encode_rows

_FLOAT16 = "float16"


class ActivationRangeError(Exception):
    """Raised when an activation is too large to store in float16 (Section 2.3)."""


@dataclass(frozen=True)
class ExtractSettings:
    """The fixed parameters of T03, read from the config."""

    batch_size: int
    max_len: int
    answer_cap: int
    chunk_rows: int
    window_rows: int
    storage_dtype: str
    activation_abs_max: float
    sort_by_length: bool
    sort_descending: bool
    tokenizer_batch_size: int

    @classmethod
    def from_config(cls, cfg: DictConfig, offloaded: bool, storage_dtype: str | None = None) -> "ExtractSettings":
        batch = cfg.offload.batch_size if offloaded else cfg.batch_size_ongpu
        return cls(
            batch_size=int(batch),
            max_len=int(cfg.prompts.max_len),
            answer_cap=int(cfg.prompts.answer_token_cap),
            chunk_rows=int(cfg.cache.chunk_rows),
            window_rows=int(cfg.extract.window_rows),
            storage_dtype=str(cfg.cache.storage_dtype if storage_dtype is None else storage_dtype),
            activation_abs_max=float(cfg.reproducibility.activation_abs_max),
            sort_by_length=bool(cfg.offload.microbatch_sorted_length),
            sort_descending=bool(cfg.extract.sort_descending),
            tokenizer_batch_size=int(cfg.data.tokenizer_batch_size),
        )


@dataclass
class ExtractResult:
    """What one extraction run did, for the run log and ENVIRONMENT.md."""

    path: Path
    rows: int
    rows_this_run: int
    windows_resumed: int
    wall_seconds: float
    rows_per_second: float
    peak_gpu_bytes: int
    max_abs: float
    truncated_rows: int
    answers_over_cap: int
    longest_answer_tokens: int


def extract_to_cache(
    model,
    tokenizer,
    selection: Selection,
    partial: Path,
    final: Path,
    settings: ExtractSettings,
    identity: dict,
    attributes: dict,
    log: logging.Logger | None = None,
    progress: bool = True,
    on_batch: Callable[[int], None] | None = None,
) -> ExtractResult:
    """Write one cache file. `on_batch` is called with the batch count after each batch."""
    import torch

    log = logging.getLogger(__name__) if log is None else log
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    encoded = encode_rows(
        tokenizer,
        selection.texts,
        selection.answers,
        settings.max_len,
        settings.answer_cap,
        settings.tokenizer_batch_size,
        progress=progress,
    )
    base = decoder_of(model)
    n_blocks = len(base.layers)
    hidden = int(base.embed_tokens.weight.shape[-1])
    device = base.embed_tokens.weight.device
    pad_id = tokenizer.pad_token_id
    storage = np.dtype(settings.storage_dtype)
    n_rows = len(selection.row_ids)
    windows = [(start, min(start + settings.window_rows, n_rows)) for start in range(0, n_rows, settings.window_rows)]
    handle, done = open_partial(
        partial, selection.row_ids, identity, n_blocks + 1, hidden, settings.chunk_rows, settings.window_rows
    )
    resumed_rows = windows[done - 1][1] if done else 0
    if done:
        log.info("resume %s windows_done %s of %s rows_done %s", partial.name, done, len(windows), resumed_rows)
    log.info(
        "extract %s rows %s windows %s batch_size %s max_len %s storage %s truncated %s answers_over_cap %s",
        selection.name,
        n_rows,
        len(windows),
        settings.batch_size,
        settings.max_len,
        settings.storage_dtype,
        int(encoded.truncated.sum()),
        encoded.answers_over_cap,
    )
    max_abs = float(0)
    batches = 0
    bar = tqdm(total=n_rows, initial=resumed_rows, desc=selection.name, unit="row", disable=not progress, dynamic_ncols=True)
    try:
        with LayerTaps(model) as taps, torch.inference_mode():
            for window in range(done, len(windows)):
                start, stop = windows[window]
                lengths = encoded.n_tokens[start:stop]
                order = _length_order(lengths, settings)
                block = np.empty((stop - start, n_blocks + 1, hidden), dtype=storage)
                last_ids = np.empty(stop - start, dtype=np.int32)
                filled = np.zeros(stop - start, dtype=bool)
                for first in range(0, len(order), settings.batch_size):
                    local = order[first : first + settings.batch_size]
                    rows = [encoded.input_ids[start + index] for index in local]
                    input_ids, mask, positions = _pad(rows, pad_id, torch)
                    taps.aim(positions)
                    base(input_ids=input_ids.to(device), attention_mask=mask.to(device), use_cache=False)
                    vectors = taps.vectors()
                    if not bool(torch.isfinite(vectors).all()):
                        raise ActivationRangeError(f"{selection.name}: non-finite activation in window {window}")
                    batch_max = float(vectors.abs().max())
                    max_abs = max(max_abs, batch_max)
                    if settings.storage_dtype == _FLOAT16 and batch_max >= settings.activation_abs_max:
                        raise ActivationRangeError(
                            f"{selection.name}: max |activation| {batch_max} is not below "
                            f"{settings.activation_abs_max}; extract this model with float32 storage"
                        )
                    block[local] = vectors.numpy().astype(storage)
                    last_ids[local] = [row[-1] for row in rows]
                    filled[local] = True
                    batches += 1
                    bar.update(len(local))
                    if on_batch is not None:
                        on_batch(batches)
                if not filled.all():
                    raise RuntimeError(f"window {window}: rows were not restored to manifest order")
                write_window(
                    handle,
                    start,
                    block,
                    encoded.n_tokens[start:stop],
                    encoded.truncated[start:stop],
                    last_ids,
                    window,
                )
        bar.close()
        finish(handle, Path(partial), Path(final), attributes)
    except BaseException:
        bar.close()
        if handle.id.valid:
            handle.close()
        raise
    wall = time.perf_counter() - started
    rows_now = n_rows - resumed_rows
    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    return ExtractResult(
        path=Path(final),
        rows=n_rows,
        rows_this_run=rows_now,
        windows_resumed=done,
        wall_seconds=wall,
        rows_per_second=rows_now / wall if wall > 0 else float(0),
        peak_gpu_bytes=peak,
        max_abs=max_abs,
        truncated_rows=int(encoded.truncated.sum()),
        answers_over_cap=encoded.answers_over_cap,
        longest_answer_tokens=encoded.longest_answer_tokens,
    )


def _length_order(lengths: np.ndarray, settings: ExtractSettings) -> np.ndarray:
    """Positions within a window, sorted by token count when length sorting is on."""
    if not settings.sort_by_length:
        return np.arange(len(lengths))
    key = -lengths.astype(np.int64) if settings.sort_descending else lengths
    return np.argsort(key, kind="stable")


def _pad(rows: list[list[int]], pad_id: int, torch):
    """Right-pad a batch; the read position is each row's last real token."""
    width = max(len(row) for row in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
        mask[index, : len(row)] = 1
    positions = mask.sum(dim=1) - 1
    return input_ids, mask, positions
