"""Each schema validator accepts its good fixture and rejects its bad fixture."""

from __future__ import annotations

import pytest

from probepipe.config.loader import repo_root
from probepipe.schemas import (
    SchemaError,
    validate_config_snapshot,
    validate_gate,
    validate_metrics,
    validate_probe,
    validate_rows,
    validate_splits,
)


def _fixture(name: str):
    return repo_root() / "tests" / "fixtures" / name


@pytest.mark.parametrize(
    ("validator", "good", "bad"),
    [
        (validate_rows, "rows_good.parquet", "rows_bad.parquet"),
        (validate_splits, "splits_good.parquet", "splits_bad.parquet"),
        (validate_config_snapshot, "config_good.yaml", "config_bad.yaml"),
        (validate_probe, "probe_good.safetensors", "probe_bad.safetensors"),
        (validate_metrics, "metrics_good.parquet", "metrics_bad.parquet"),
        (validate_gate, "gate_good.parquet", "gate_bad.parquet"),
    ],
)
def test_validator_accepts_good_and_rejects_bad(validator, good: str, bad: str) -> None:
    validator(_fixture(good))
    with pytest.raises(SchemaError):
        validator(_fixture(bad))
