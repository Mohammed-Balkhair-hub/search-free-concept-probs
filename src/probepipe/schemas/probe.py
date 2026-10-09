"""Validator for a probe safetensors file, Section 2.4.4."""

from __future__ import annotations

from pathlib import Path

from safetensors import safe_open

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError

_VECTORS = ("beta", "mu_pos", "mu_neg")
_SCALE = ("scale_mean", "scale_std")


def validate_probe(path: Path | str) -> None:
    """Raise SchemaError when a probe file violates Section 2.4.4."""
    cfg = load_config()
    problems: list[str] = []
    with safe_open(str(path), framework="numpy") as handle:
        names = set(handle.keys())
        metadata = handle.metadata() or {}
        tensors = {name: handle.get_tensor(name) for name in names}
    required_meta = [str(key) for key in cfg.probe.metadata_keys]
    for key in required_meta:
        if key not in metadata or str(metadata[key]) == "":
            problems.append(f"probe metadata is missing {key}")
    rule_order = str(metadata.get("rule_order", ""))
    expected_order = ",".join(str(rule) for rule in cfg.thresholds.rule_order)
    if rule_order != expected_order:
        problems.append("rule_order does not match the fixed rule order")
    for name in _VECTORS:
        if name not in tensors:
            problems.append(f"probe is missing tensor {name}")
    if problems:
        raise SchemaError(problems)
    width = tensors["beta"].shape
    if len(width) != 1:
        problems.append("beta must be a one-dimensional vector")
    for name in _VECTORS:
        if tensors[name].shape != tensors["beta"].shape:
            problems.append(f"{name} shape does not match beta")
        if str(tensors[name].dtype) != "float32":
            problems.append(f"{name} must be float32")
    rules = [part for part in rule_order.split(",") if part != ""]
    if "theta" not in tensors:
        problems.append("probe is missing tensor theta")
    else:
        theta = tensors["theta"]
        if len(theta.shape) != 1 or theta.shape[0] != len(rules):
            problems.append("theta length does not match rule_order")
        if str(theta.dtype) != "float32":
            problems.append("theta must be float32")
    scaled = {str(name) for name in cfg.probe.scaled_estimators}
    estimator = str(metadata.get("estimator", ""))
    has_scale = all(name in tensors for name in _SCALE)
    if estimator in scaled and not has_scale:
        problems.append("scaled estimators require scale_mean and scale_std")
    if estimator not in scaled and any(name in tensors for name in _SCALE):
        problems.append("scale tensors are only stored for scaled estimators")
    if problems:
        raise SchemaError(problems)
