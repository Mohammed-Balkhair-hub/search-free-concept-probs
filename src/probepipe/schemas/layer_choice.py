"""Validator for `results/derived/layer_choice.json`, Section 2.4.8 (Task T11).

One entry per model short name. The entry names the swept layer (1 … L when
the embedding is excluded), the closed-form variant, the held-out concepts and
seeds the sweep used, and the full per-layer table of mean thr AUROC per
estimator plus the `choice_mean` the rule maximised, so the choice can be
audited from the file alone.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from omegaconf import DictConfig

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError

_KEYS = (
    "layer",
    "n_blocks",
    "relative_depth",
    "closed_form_variant",
    "near_tie",
    "held_out_concepts",
    "seeds",
    "mean_auroc_by_layer",
    "run_id",
)
CHOICE_MEAN = "choice_mean"


def validate_layer_choice(path: Path | str, cfg: DictConfig | None = None) -> None:
    """Raise SchemaError when a layer-choice file violates Section 2.4.8."""
    cfg = cfg or load_config()
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    problems: list[str] = []
    if not isinstance(record, dict) or not record:
        raise SchemaError(["layer_choice.json must map at least one model to its entry"])
    for model, entry in record.items():
        problems += [f"{model}: {problem}" for problem in _entry_problems(str(model), entry, cfg)]
    if problems:
        raise SchemaError(problems)


def _entry_problems(model: str, entry, cfg: DictConfig) -> list[str]:
    if model not in cfg.models:
        return [f"unknown model {model}"]
    if not isinstance(entry, dict):
        return ["entry must be an object"]
    missing = [key for key in _KEYS if key not in entry]
    if missing:
        return [f"missing keys {missing}"]
    problems = []
    blocks = int(cfg.models[model].blocks)
    first = 1 if bool(cfg.layers.selection_excludes_embedding) else 0
    layer = entry["layer"]
    if entry["n_blocks"] != blocks:
        problems.append(f"n_blocks {entry['n_blocks']} is not the model's {blocks}")
    if not isinstance(layer, int) or not first <= layer <= blocks:
        problems.append(f"layer {layer!r} is not in {first} … {blocks}")
    elif not math.isclose(float(entry["relative_depth"]), layer / blocks):
        problems.append("relative_depth is not layer / n_blocks")
    choice = [str(name) for name in cfg.layers.choice_estimators]
    if entry["closed_form_variant"] not in choice:
        problems.append(f"closed_form_variant {entry['closed_form_variant']!r} is not one of {choice}")
    if not isinstance(entry["near_tie"], bool):
        problems.append("near_tie must be true or false")
    held_out = sorted(str(item.name) for item in cfg.concepts.entries if str(item.role) == "held_out")
    if sorted(entry["held_out_concepts"]) != held_out:
        problems.append("held_out_concepts are not the held-out concepts of concepts.yaml")
    if not entry["seeds"] or not all(isinstance(seed, int) for seed in entry["seeds"]):
        problems.append("seeds must be a non-empty list of integers")
    if not isinstance(entry["run_id"], str) or not entry["run_id"]:
        problems.append("run_id must be a non-empty string")
    problems += _table_problems(entry["mean_auroc_by_layer"], first, blocks, cfg)
    return problems


def _table_problems(table, first: int, blocks: int, cfg: DictConfig) -> list[str]:
    if not isinstance(table, dict):
        return ["mean_auroc_by_layer must be an object"]
    expected = {str(layer) for layer in range(first, blocks + 1)}
    if set(table) != expected:
        return [f"mean_auroc_by_layer must hold layers {first} … {blocks}"]
    columns = {str(name) for name in cfg.layers.selection_estimators} | {CHOICE_MEAN}
    problems = []
    for layer, row in table.items():
        if not isinstance(row, dict) or set(row) != columns:
            problems.append(f"layer {layer} must hold {sorted(columns)}")
            continue
        if not all(isinstance(value, float) and 0 <= value <= 1 for value in row.values()):
            problems.append(f"layer {layer} holds a value outside [0, 1]")
    return problems
