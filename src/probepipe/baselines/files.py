"""Files a baseline fit leaves beside its probe file (Section 2.4.4, Task T08).

For a probe `probes/<run_id>/<stem>.safetensors`:
`<stem>_cvgrid.parquet` holds `cvlr`'s 44 grid points with their mean CV
AUROC, and `<stem>.skops` holds the fitted sklearn object, for inspection
only; the pipeline uses the probe file's β.
"""

from __future__ import annotations

from pathlib import Path

import skops.io as sio
from omegaconf import DictConfig
from sklearn.linear_model import LogisticRegression

from probepipe.directions.base import Direction, DirectionError


def cv_grid_path(probe_path: Path, cfg: DictConfig) -> Path:
    """`<stem>_cvgrid.parquet` beside the probe file."""
    probe_path = Path(probe_path)
    return probe_path.with_name(probe_path.stem + str(cfg.probe.cv_grid_suffix))


def model_path(probe_path: Path, cfg: DictConfig) -> Path:
    """`<stem>.skops` beside the probe file."""
    probe_path = Path(probe_path)
    return probe_path.with_name(probe_path.stem + str(cfg.probe.model_suffix))


def write_cv_grid(direction: Direction, probe_path: Path, cfg: DictConfig) -> Path:
    """Write `cvlr`'s CV grid; raises for a direction without one."""
    if "cv_grid" not in direction.details:
        raise DirectionError(f"{direction.estimator} has no CV grid")
    path = cv_grid_path(probe_path, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    direction.details["cv_grid"].to_parquet(path, index=False)
    return path


def save_model(direction: Direction, probe_path: Path, cfg: DictConfig) -> Path:
    """Save the fitted `LogisticRegression` with skops."""
    model = direction.details.get("model")
    if not isinstance(model, LogisticRegression):
        raise DirectionError(f"{direction.estimator} has no fitted sklearn model")
    path = model_path(probe_path, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(model, path)
    return path


def load_model(path: Path) -> LogisticRegression:
    """Load a saved baseline. Only types skops trusts by default are accepted."""
    model = sio.load(Path(path))
    if not isinstance(model, LogisticRegression):
        raise DirectionError(f"{path} does not hold a LogisticRegression")
    return model
