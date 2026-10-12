"""Activation extraction and the HDF5 cache (Task T03)."""

from probepipe.extract.cache import (
    ACTS,
    ATTRIBUTES,
    CacheError,
    acts_xxhash,
    cache_paths,
    read_attributes,
    read_layer,
    read_row_ids,
    validate_cache,
)
from probepipe.extract.extractor import (
    ActivationRangeError,
    ExtractResult,
    ExtractSettings,
    extract_to_cache,
)
from probepipe.extract.hooks import HookError, LayerTaps, decoder_of
from probepipe.extract.model import (
    LoadedModel,
    ModelLoadError,
    load_model,
    load_tokenizer,
    resolve_revision,
    tokenizer_hash,
)
from probepipe.extract.selection import Selection, SelectionError, cache_name, select_rows
from probepipe.extract.tokens import Encoded, EncodingError, encode_rows

__all__ = [
    "ACTS",
    "ATTRIBUTES",
    "ActivationRangeError",
    "CacheError",
    "Encoded",
    "EncodingError",
    "ExtractResult",
    "ExtractSettings",
    "HookError",
    "LayerTaps",
    "LoadedModel",
    "ModelLoadError",
    "Selection",
    "SelectionError",
    "acts_xxhash",
    "cache_name",
    "cache_paths",
    "decoder_of",
    "encode_rows",
    "extract_to_cache",
    "load_model",
    "load_tokenizer",
    "read_attributes",
    "read_layer",
    "read_row_ids",
    "resolve_revision",
    "select_rows",
    "tokenizer_hash",
    "validate_cache",
]
