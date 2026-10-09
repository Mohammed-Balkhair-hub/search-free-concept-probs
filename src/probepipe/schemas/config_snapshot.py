"""Validator for the config snapshot, Section 2.4.3."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError


def validate_config_snapshot(path: Path | str) -> None:
    """Raise SchemaError when the snapshot is missing provenance."""
    try:
        loaded = OmegaConf.load(path)
    except Exception as exc:
        raise SchemaError([f"config snapshot is not readable yaml: {exc}"]) from exc
    problems: list[str] = []
    if "_provenance" not in loaded:
        raise SchemaError(["config snapshot is missing _provenance"])
    provenance = loaded["_provenance"]
    required = [str(key) for key in load_config().provenance_keys]
    for key in required:
        if key not in provenance:
            problems.append(f"provenance is missing {key}")
    if problems:
        raise SchemaError(problems)
    if "git_dirty" in provenance and not isinstance(provenance["git_dirty"], bool):
        raise SchemaError(["git_dirty must be a boolean"])
