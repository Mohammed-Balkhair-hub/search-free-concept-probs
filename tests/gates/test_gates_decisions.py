"""Task T10 decision rules, boundaries and reproduction from stored rows (test d)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from probepipe.config.loader import load_config
from probepipe.gates import (
    RANDOM_LABEL,
    SIGNAL,
    SURFACE,
    GateResult,
    decide,
    n_sweep_points,
    random_label_cutoff,
    surface_cutoffs,
    sweep,
    to_gate_rows,
    write_gate_rows,
)
from probepipe.schemas.gate import validate_gate

CFG = load_config()


def test_signal_boundary() -> None:
    assert decide(SIGNAL, 0.65, 0, CFG) == (0.65, "pass")
    assert decide(SIGNAL, 0.6499, 0, CFG) == (0.65, "reject")


def test_surface_boundaries() -> None:
    assert decide(SURFACE, 0.5999, 0, CFG) == (0.9, "pass")
    assert decide(SURFACE, 0.60, 0, CFG) == (0.9, "warn")
    assert decide(SURFACE, 0.8999, 0, CFG) == (0.9, "warn")
    assert decide(SURFACE, 0.90, 0, CFG) == (0.9, "reject")


def test_random_label_boundary() -> None:
    cutoff = random_label_cutoff(0, CFG)
    assert cutoff == 0.5 + float(CFG.gates.random_label.delta)
    assert decide(RANDOM_LABEL, cutoff, 0, CFG) == (cutoff, "pass")
    assert decide(RANDOM_LABEL, cutoff + 1e-4, 0, CFG) == (cutoff, "reject")


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_statistic_raises(bad: float) -> None:
    for gate in (SIGNAL, SURFACE, RANDOM_LABEL):
        with pytest.raises(ValueError):
            decide(gate, bad, 0, CFG)
        with pytest.raises(ValueError):
            GateResult(gate, bad, 0.5, "pass", 1, 1)


def test_sweep_point_numbering() -> None:
    assert n_sweep_points(SIGNAL, CFG) == 5
    assert n_sweep_points(SURFACE, CFG) == 7
    assert n_sweep_points(RANDOM_LABEL, CFG) == 3
    assert [surface_cutoffs(k, CFG) for k in range(8)] == [
        (0.6, 0.9),
        (0.6, 0.8),
        (0.6, 0.85),
        (0.6, 0.9),
        (0.6, 0.95),
        (0.55, 0.9),
        (0.6, 0.9),
        (0.65, 0.9),
    ]
    assert [round(random_label_cutoff(k, CFG), 10) for k in range(4)] == [0.55, 0.53, 0.55, 0.58]
    for gate in (SIGNAL, SURFACE, RANDOM_LABEL):
        with pytest.raises(ValueError):
            decide(gate, 0.5, n_sweep_points(gate, CFG) + 1, CFG)


def canonical_rows() -> pd.DataFrame:
    statistics = {
        SIGNAL: [0.5, 0.58, 0.62, 0.65, 0.69, 0.73, 0.9],
        SURFACE: [0.5, 0.57, 0.6, 0.63, 0.82, 0.87, 0.9, 0.97],
        RANDOM_LABEL: [0.49, 0.52, 0.54, 0.55, 0.56, 0.6],
    }
    frames = []
    for gate, values in statistics.items():
        for index, value in enumerate(values):
            cutoff, decision = decide(gate, value, 0, CFG)
            result = GateResult(gate, value, cutoff, decision, 100, 40)
            frames.append(
                to_gate_rows(
                    result,
                    run_id="run",
                    model="none" if gate == SURFACE else "tinyllama",
                    dataset="mwe",
                    concept=f"c{index}",
                    layer=-1 if gate == SURFACE else 13,
                    estimator="none" if gate == SURFACE else "mm",
                    n_train=100,
                    n_target=-1 if gate == SURFACE else 100,
                    seed=11,
                    cfg=CFG,
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_d_decisions_reproduce_from_stored_rows(tmp_path: Path) -> None:
    canonical = canonical_rows()
    swept = sweep(canonical, CFG)
    assert len(swept) == 7 * 5 + 8 * 7 + 6 * 3
    path = tmp_path / "gate.parquet"
    write_gate_rows(canonical, path)
    write_gate_rows(swept, path)
    validate_gate(path)
    stored = pd.read_parquet(path)
    assert len(stored) == len(canonical) + len(swept)
    for row in stored.to_dict("records"):
        cutoff, decision = decide(row["gate"], row["statistic"], int(row["sweep_point"]), CFG)
        assert (cutoff, decision) == (row["cutoff"], row["decision"]), row


def test_to_gate_rows_recomputes_at_a_sweep_point() -> None:
    result = GateResult(SIGNAL, 0.62, 0.65, "reject", 10, 4)
    row = to_gate_rows(
        result, run_id="r", model="m", dataset="d", concept="c", layer=1, estimator="mm",
        n_train=10, n_target=10, seed=11, sweep_point=2, cfg=CFG,
    ).iloc[0]
    assert (row["cutoff"], row["decision"]) == (0.6, "pass")
