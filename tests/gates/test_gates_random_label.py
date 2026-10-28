"""Task T10 random-label and signal gates on synthetic activations (test b)."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import activations, pair_rows, split_arrays

from probepipe.config.loader import load_config
from probepipe.directions import get_estimator
from probepipe.gates import ShuffledLabelLeakError, check_leak, random_label_gate, signal_gate
from probepipe.metrics import auroc

CFG = load_config()
SEED = 11
ROWS = pair_rows(2000)
X = activations(ROWS, dim=64, signal=4.0, seed=0)
(X_FIT, Y_FIT, I_FIT), (X_THR, Y_THR, I_THR) = split_arrays(ROWS, X, SEED, CFG)
MM = get_estimator("mm", CFG)


def refit(x, y, items):
    return MM.fit(x, y, items, SEED).beta


def real_auroc() -> float:
    return float(auroc(Y_THR, MM.fit(X_FIT, Y_FIT, I_FIT, SEED).score(X_THR)))


def test_b_random_label_gate_destroys_real_signal() -> None:
    copies = [array.copy() for array in (X_FIT, Y_FIT, I_FIT, X_THR, Y_THR, I_THR)]
    before = real_auroc()
    result = random_label_gate(X_FIT, Y_FIT, I_FIT, X_THR, Y_THR, I_THR, refit, SEED, CFG)
    after = real_auroc()
    print(f"real_auroc={before:.6f} shuffled={[round(v, 6) for v in result.shuffled_aurocs]} "
          f"median={result.statistic:.6f} cutoff={result.cutoff} decision={result.decision}")
    assert before > 0.9
    assert before == after
    for original, copy in zip((X_FIT, Y_FIT, I_FIT, X_THR, Y_THR, I_THR), copies):
        assert np.array_equal(original, copy)
    assert len(result.shuffled_aurocs) == int(CFG.gates.random_label.repetitions)
    assert abs(result.statistic - 0.5) <= 0.05
    assert result.statistic == float(np.median(result.shuffled_aurocs))
    assert result.decision == "pass"
    assert (result.n_fit_rows, result.n_thr_rows) == (len(Y_FIT), len(Y_THR))


def test_custom_repetition_indices() -> None:
    result = random_label_gate(
        X_FIT, Y_FIT, I_FIT, X_THR, Y_THR, I_THR, refit, SEED, CFG, repetitions=range(20, 23)
    )
    assert len(result.shuffled_aurocs) == 3
    default = random_label_gate(X_FIT, Y_FIT, I_FIT, X_THR, Y_THR, I_THR, refit, SEED, CFG)
    assert result.shuffled_aurocs != default.shuffled_aurocs[:3]


def test_signal_gate_on_real_scores() -> None:
    scores = MM.fit(X_FIT, Y_FIT, I_FIT, SEED).score(X_THR)
    result = signal_gate(scores, Y_THR, CFG, n_fit_rows=len(Y_FIT))
    print(f"signal_auroc={result.statistic:.6f} decision={result.decision}")
    assert result.statistic > 0.9 and result.decision == "pass"
    weak = signal_gate(np.zeros(len(Y_THR)), Y_THR, CFG)
    assert (weak.statistic, weak.decision) == (0.5, "reject")


@pytest.mark.parametrize(("value", "raises"), [(0.70, True), (0.30, True), (0.60, False), (0.40, False)])
def test_leak_detector_bounds(value: float, raises: bool) -> None:
    if raises:
        with pytest.raises(ShuffledLabelLeakError) as info:
            check_leak(3, value, CFG)
        assert info.value.repetition == 3 and info.value.auroc == value
    else:
        check_leak(3, value, CFG)


def test_gate_stops_on_a_leaking_repetition(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shuffled repetition far from chance stops the gate instead of returning a statistic."""
    import probepipe.gates.random_label as module

    monkeypatch.setattr(module, "auroc", lambda labels, scores: 0.70)
    with pytest.raises(ShuffledLabelLeakError) as info:
        random_label_gate(X_FIT, Y_FIT, I_FIT, X_THR, Y_THR, I_THR, refit, SEED, CFG)
    assert info.value.repetition == 0


def test_overlapping_items_are_refused() -> None:
    with pytest.raises(ValueError, match="share items"):
        random_label_gate(X_FIT, Y_FIT, I_FIT, X_FIT, Y_FIT, I_FIT, refit, SEED, CFG)
