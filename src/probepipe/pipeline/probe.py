"""Probe files of Section 2.4.4: save, validate, reload (T09 step 9).

    probes/<run_id>/<concept>_<estimator>_L<layer>_n<n_target>_s<seed>.safetensors

`beta` is stored as float32 and the pipeline scores with exactly that stored
vector (`stored_beta`), so a reloaded probe reproduces every score, and every
metric, of the run that wrote it (T09 (c)). `theta` holds one threshold per rule
under `pipeline.probe_theta_objective` on `pipeline.probe_theta_split`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import DictConfig
from safetensors import safe_open
from safetensors.numpy import save_file

from probepipe.directions import Direction
from probepipe.schemas import validate_probe

_SUFFIX = ".safetensors"
_PARTIAL = ".partial"
_FLOAT32 = np.float32


def stored_beta(direction: Direction) -> np.ndarray:
    """β as the probe file stores it (float32), widened back to float64 for scoring."""
    return np.asarray(direction.beta, dtype=_FLOAT32).astype(np.float64)


def score(acts: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """s = β · x in float64 (Section 3.10)."""
    return np.asarray(acts, dtype=np.float64) @ np.asarray(beta, dtype=np.float64)


def probe_stem(concept: str, estimator: str, layer: int, n_target: int, seed: int, cfg: DictConfig) -> str:
    """`<concept>_<estimator>_L<layer>_n<n_target>_s<seed>`; n = -1 is written `nall`."""
    n = str(cfg.pipeline.all_rows_tag) if n_target == int(cfg.pipeline.unset_index) else str(n_target)
    return f"{concept}_{estimator}_L{layer}_n{n}_s{seed}"


def probe_path(root: Path, run_id: str, stem: str, cfg: DictConfig) -> Path:
    return Path(root) / str(cfg.pipeline.probes_dir) / run_id / f"{stem}{_SUFFIX}"


def save_probe(path: Path, direction: Direction, theta: np.ndarray, metadata: dict, cfg: DictConfig) -> Path:
    """Write the probe file through a partial file; validate it before it replaces anything."""
    path = Path(path)
    tensors = {
        "beta": np.asarray(direction.beta, dtype=_FLOAT32),
        "mu_pos": np.asarray(direction.mu_pos, dtype=_FLOAT32),
        "mu_neg": np.asarray(direction.mu_neg, dtype=_FLOAT32),
        "theta": np.asarray(theta, dtype=_FLOAT32),
    }
    if direction.estimator in {str(name) for name in cfg.probe.scaled_estimators}:
        tensors["scale_mean"] = np.asarray(direction.scale_mean, dtype=_FLOAT32)
        tensors["scale_std"] = np.asarray(direction.scale_std, dtype=_FLOAT32)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + _PARTIAL + _SUFFIX)
    save_file(tensors, str(partial), metadata={key: str(value) for key, value in metadata.items()})
    try:
        validate_probe(partial)
    except Exception:
        partial.unlink()
        raise
    os.replace(partial, path)
    return path


@dataclass(frozen=True)
class Probe:
    """A reloaded probe file."""

    beta: np.ndarray
    mu_pos: np.ndarray
    mu_neg: np.ndarray
    theta: np.ndarray
    metadata: dict
    scale_mean: np.ndarray | None = None
    scale_std: np.ndarray | None = None

    def score(self, acts: np.ndarray) -> np.ndarray:
        """Scores with the stored β, exactly as the run that wrote the file computed them."""
        return score(acts, self.beta.astype(np.float64))


def load_probe(path: Path) -> Probe:
    """Read and validate a probe file."""
    validate_probe(path)
    with safe_open(str(path), framework="numpy") as handle:
        metadata = dict(handle.metadata() or {})
        tensors = {name: handle.get_tensor(name) for name in handle.keys()}
    return Probe(
        beta=tensors["beta"],
        mu_pos=tensors["mu_pos"],
        mu_neg=tensors["mu_neg"],
        theta=tensors["theta"],
        metadata=metadata,
        scale_mean=tensors.get("scale_mean"),
        scale_std=tensors.get("scale_std"),
    )
