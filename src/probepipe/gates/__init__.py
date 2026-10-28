"""Signal, surface-feature and random-label gates (Section 5, Task T10).

    from probepipe.gates import signal_gate, random_label_gate, to_gate_rows, write_gate_rows, sweep

The API T09 calls is documented in `docs/SCHEMAS.md` under "Gates API".
"""

from probepipe.gates.decisions import (
    PASS,
    RANDOM_LABEL,
    REJECT,
    SIGNAL,
    SURFACE,
    WARN,
    GateResult,
    decide,
    n_sweep_points,
    random_label_cutoff,
    signal_cutoff,
    surface_cutoffs,
)
from probepipe.gates.random_label import (
    ShuffledLabelLeakError,
    check_leak,
    random_label_gate,
    within_item_shuffle,
)
from probepipe.gates.rows import concat_gate_rows, sweep, to_gate_rows, write_gate_rows
from probepipe.gates.signal import signal_gate
from probepipe.gates.surface import result_concepts, surface_gate, surface_gate_rows

__all__ = [
    "PASS",
    "RANDOM_LABEL",
    "REJECT",
    "SIGNAL",
    "SURFACE",
    "WARN",
    "GateResult",
    "ShuffledLabelLeakError",
    "check_leak",
    "concat_gate_rows",
    "decide",
    "n_sweep_points",
    "random_label_cutoff",
    "random_label_gate",
    "result_concepts",
    "signal_cutoff",
    "signal_gate",
    "surface_cutoffs",
    "surface_gate",
    "surface_gate_rows",
    "sweep",
    "to_gate_rows",
    "within_item_shuffle",
    "write_gate_rows",
]
