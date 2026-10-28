"""Gate rows of Section 2.4.6: building, writing and sweeping them."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from probepipe.config.loader import load_config
from probepipe.gates.decisions import GateResult, decide, n_sweep_points, require_finite
from probepipe.schemas.errors import SchemaError
from probepipe.schemas.gate import _COLUMNS as GATE_COLUMNS
from probepipe.schemas.gate import validate_gate

_DTYPES = {
    "layer": "int16",
    "n_train": "int32",
    "n_target": "int32",
    "seed": "int32",
    "statistic": "float64",
    "cutoff": "float64",
    "sweep_point": "int8",
}
_PARTIAL_SUFFIX = ".partial.parquet"


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[list(GATE_COLUMNS)].astype(_DTYPES).reset_index(drop=True)


def to_gate_rows(
    result: GateResult,
    *,
    run_id: str,
    model: str,
    dataset: str,
    concept: str,
    layer: int,
    estimator: str,
    n_train: int,
    n_target: int,
    seed: int,
    sweep_point: int = 0,
    cfg: DictConfig | None = None,
) -> pd.DataFrame:
    """One Section 2.4.6 row for a gate result at a sweep point.

    At point 0 the result's own cut-off and decision are used; at other points
    both are recomputed from the statistic by `decide`.
    """
    if sweep_point == 0:
        cutoff, decision = result.cutoff, result.decision
    else:
        cutoff, decision = decide(result.gate, result.statistic, sweep_point, cfg or load_config())
    row = {
        "run_id": run_id,
        "model": model,
        "dataset": dataset,
        "concept": concept,
        "layer": layer,
        "estimator": estimator,
        "n_train": n_train,
        "n_target": n_target,
        "seed": seed,
        "gate": result.gate,
        "statistic": require_finite(result.statistic, result.gate),
        "cutoff": float(cutoff),
        "decision": decision,
        "sweep_point": sweep_point,
    }
    return _typed(pd.DataFrame([row]))


def concat_gate_rows(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate gate-row frames with the schema's column order and types."""
    if not frames:
        return _typed(pd.DataFrame(columns=list(GATE_COLUMNS)))
    return _typed(pd.concat(frames, ignore_index=True))


def sweep(gate_rows: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Rows for sweep points 1 … k of every canonical row, decisions recomputed by `decide`.

    Nothing is refitted: only the stored statistic and `gates.yaml` are used.
    """
    canonical = gate_rows[gate_rows["sweep_point"] == 0]
    emitted = []
    for row in canonical.to_dict("records"):
        for point in range(1, n_sweep_points(str(row["gate"]), cfg) + 1):
            cutoff, decision = decide(str(row["gate"]), float(row["statistic"]), point, cfg)
            emitted.append({**row, "cutoff": cutoff, "decision": decision, "sweep_point": point})
    return concat_gate_rows([pd.DataFrame(emitted)] if emitted else [])


def write_gate_rows(frame: pd.DataFrame, path: Path | str) -> Path:
    """Append gate rows to `gate.parquet`, validating with Section 2.4.6 before replacing it."""
    path = Path(path)
    frame = _typed(frame)
    for value, gate in zip(frame["statistic"], frame["gate"]):
        require_finite(value, str(gate))
    if path.is_file():
        frame = concat_gate_rows([pd.read_parquet(path), frame])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + _PARTIAL_SUFFIX)
    frame.to_parquet(partial, index=False)
    try:
        validate_gate(partial)
    except SchemaError:
        partial.unlink()
        raise
    os.replace(partial, path)
    return path
