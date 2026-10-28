"""The exact call sequence T09 will use for the gates (Section 4, T09 step 7)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from synthetic import activations, pair_rows, split_arrays

from probepipe.config.loader import load_config
from probepipe.directions import get_estimator
from probepipe.gates import (
    decide,
    random_label_gate,
    signal_gate,
    sweep,
    to_gate_rows,
    write_gate_rows,
)
from probepipe.schemas.gate import validate_gate

CFG = load_config()


def test_t09_call_sequence(tmp_path: Path) -> None:
    seed, layer, estimator_name = 11, 13, "mm"
    rows = pair_rows(1200, concept="agreeableness", dataset="mwe")
    x = activations(rows, dim=32, signal=4.0, seed=3)
    (x_fit, y_fit, i_fit), (x_thr, y_thr, i_thr) = split_arrays(rows, x, seed, CFG)

    estimator = get_estimator(estimator_name, CFG)
    direction = estimator.fit(x_fit, y_fit, i_fit, seed)
    scores_thr = direction.score(x_thr)

    signal = signal_gate(scores_thr, y_thr, CFG, n_fit_rows=direction.n_train)

    def refit(xs, ys, items):
        return estimator.fit(xs, ys, items, seed).beta

    shuffled = random_label_gate(x_fit, y_fit, i_fit, x_thr, y_thr, i_thr, refit, seed, CFG)

    setting = dict(
        run_id="20261028-000000-T09-tinyllama-mwe-s11",
        model="tinyllama",
        dataset="mwe",
        concept="agreeableness",
        layer=layer,
        estimator=estimator_name,
        n_train=direction.n_train,
        n_target=direction.n_train,
        seed=seed,
    )
    canonical = pd.concat([to_gate_rows(result, cfg=CFG, **setting) for result in (signal, shuffled)])
    path = tmp_path / "gate.parquet"
    write_gate_rows(canonical, path)
    write_gate_rows(sweep(canonical, CFG), path)
    validate_gate(path)

    stored = pd.read_parquet(path)
    assert len(stored) == 2 + 5 + 3
    assert set(stored["gate"]) == {"signal", "random_label"}
    for row in stored.to_dict("records"):
        assert decide(row["gate"], row["statistic"], int(row["sweep_point"]), CFG) == (
            row["cutoff"],
            row["decision"],
        )
    print(
        f"signal={signal.statistic:.6f} {signal.decision} "
        f"random_label_median={shuffled.statistic:.6f} {shuffled.decision}"
    )
    assert signal.decision == "pass" and shuffled.decision == "pass"
