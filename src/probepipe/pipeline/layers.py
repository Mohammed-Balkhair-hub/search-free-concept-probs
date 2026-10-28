"""Layer rules of the pipeline and the Section 3.9 selection rule (Tasks T09, T11).

`copied` = `copied_layer_fraction` × L rounded half up; `middle` = L/2 rounded
half up; `swept` = the layer the held-out sweep chose, read from a layer-choice
file; `sweep` = every layer of the sweep itself (1 … L, or 0 … L when the
embedding is not excluded).

`select_swept_layer` applies Section 3.9 to the `auroc` rows of a layer sweep:
per layer, the mean over seeds and held-out concepts of each estimator in
`layers.choice_estimators`, then the mean over those estimators; the best layer,
except that a lower layer within `layers.near_tie_margin` of the best wins (T11
risk rule). The closed-form variant is the better choice estimator at that
layer, ties to `layers.tie_favours`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from probepipe.splits import copied_layer

SWEEP = "sweep"
COPIED = "copied"
MIDDLE = "middle"
SWEPT = "swept"


class LayerError(Exception):
    """Raised when a layer rule cannot be resolved."""


def middle_layer(n_blocks: int) -> int:
    """round(L / 2), half up (Section 3.9)."""
    return int(math.floor(n_blocks / 2 + 0.5))


def sweep_layers(n_blocks: int, cfg: DictConfig) -> list[int]:
    """The layers of a sweep: 1 … L, or 0 … L when the embedding is not excluded."""
    first = 1 if bool(cfg.layers.selection_excludes_embedding) else 0
    return list(range(first, n_blocks + 1))


def resolve_layer(rule: str, n_blocks: int, cfg: DictConfig, swept_layer: int | None = None) -> int:
    """The layer index of a `copied`, `middle` or `swept` rule."""
    if rule == COPIED:
        return copied_layer(cfg, n_blocks)
    if rule == MIDDLE:
        return middle_layer(n_blocks)
    if rule == SWEPT:
        if swept_layer is None:
            raise LayerError("the swept layer is not known: run the layer sweep (T11) first")
        if not 0 <= int(swept_layer) <= n_blocks:
            raise LayerError(f"swept layer {swept_layer} is outside 0 … {n_blocks}")
        return int(swept_layer)
    raise LayerError(f"layer rule {rule} names no single layer")


@dataclass(frozen=True)
class LayerChoice:
    """The outcome of Section 3.9 for one model."""

    model: str
    layer: int
    closed_form_variant: str
    near_tie: bool
    table: pd.DataFrame

    def to_json(self, held_out: list[str], run_id: str, seeds: list[int], n_blocks: int) -> dict:
        """The `layer_choice.json` entry of Section 2.4.8 (validated by `validate_layer_choice`)."""
        means = {
            str(int(layer)): {str(name): float(value) for name, value in row.items()}
            for layer, row in self.table.iterrows()
        }
        return {
            "layer": self.layer,
            "n_blocks": int(n_blocks),
            "relative_depth": self.layer / int(n_blocks),
            "closed_form_variant": self.closed_form_variant,
            "near_tie": self.near_tie,
            "held_out_concepts": list(held_out),
            "seeds": [int(seed) for seed in seeds],
            "mean_auroc_by_layer": means,
            "run_id": run_id,
        }


def select_swept_layer(metrics: pd.DataFrame, model: str, cfg: DictConfig) -> LayerChoice:
    """Section 3.9 from the `auroc` rows of a layer sweep (`layer_rule = sweep`, `eval_split = thr`)."""
    rows = metrics[
        (metrics["model"] == model)
        & (metrics["layer_rule"] == SWEEP)
        & (metrics["metric"] == "auroc")
        & (metrics["label_mode"] == str(cfg.pipeline.real_labels))
    ]
    if (rows["eval_split"] != str(cfg.layers.selection_split)).any():
        raise LayerError("the layer sweep must be evaluated on the threshold split only")
    if rows.empty:
        raise LayerError(f"no layer-sweep AUROC rows for {model}")
    counts = rows.groupby(["layer", "estimator"]).size()
    if counts.nunique() != 1:
        raise LayerError(f"the sweep of {model} is incomplete: cells hold {sorted(set(counts.tolist()))} rows")
    table = rows.pivot_table(index="layer", columns="estimator", values="value", aggfunc="mean").sort_index()
    choice = [str(name) for name in cfg.layers.choice_estimators]
    missing = [name for name in choice if name not in table.columns]
    if missing:
        raise LayerError(f"the sweep has no rows for {missing}")
    combined = table[choice].mean(axis=1)
    best = float(combined.max())
    margin = float(cfg.layers.near_tie_margin)
    candidates = combined[combined >= best - margin]
    layer = int(candidates.index.min())
    near_tie = len(candidates) > 1
    at_layer = table.loc[layer, choice]
    favoured = str(cfg.layers.tie_favours)
    top = float(at_layer.max())
    variant = favoured if float(at_layer[favoured]) == top else str(at_layer.idxmax())
    table = table.assign(choice_mean=combined)
    return LayerChoice(model=model, layer=layer, closed_form_variant=variant, near_tie=near_tie, table=table)


def write_layer_choice(path: Path, choices: dict[str, dict], merge: bool = False) -> Path:
    """Write `{model: entry}` as JSON (UTF-8, LF, sorted keys).

    With `merge`, entries of other models already in the file are kept (T20 adds
    `qwen7b` and `llama8b` to T11's file).
    """
    path = Path(path)
    record = {}
    if merge and path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
    record.update(choices)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return path


def read_swept_layer(path: Path, model: str) -> int:
    """The swept layer of `model` from a layer-choice file."""
    path = Path(path)
    if not path.is_file():
        raise LayerError(f"{path} does not exist; the layer sweep (T11) writes it")
    record = json.loads(path.read_text(encoding="utf-8"))
    if model not in record or "layer" not in record[model]:
        raise LayerError(f"{path} has no swept layer for {model}")
    return int(record[model]["layer"])
