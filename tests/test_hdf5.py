"""HDF5 write, read-only reopen, and a single writer. Not a GPU test."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np


def test_hdf5_roundtrip_and_writer_lock(tmp_path: Path) -> None:
    path = tmp_path / "cache.h5"
    payload = np.zeros((4, 2, 3), dtype=np.float16)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("acts", data=payload, chunks=(2, 1, 3))
    with h5py.File(path, "r") as handle:
        slab = handle["acts"][:2, 0, :]
        assert slab.shape == (2, 3)
    writer = h5py.File(path, "a")
    try:
        # A second process, not a second handle in this one. HDF5 locking is per process.
        proc = subprocess.run(
            [sys.executable, "-c", "import h5py, sys; h5py.File(sys.argv[1], 'a').close()", str(path)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
    finally:
        writer.close()


def test_long_path_write(tmp_path: Path) -> None:
    # 220 characters, the margin called out for the workstation long-path check.
    name = "p" * 200 + ".txt"
    target = tmp_path / name
    if len(str(target)) < 220:
        name = "p" * (220 - len(str(tmp_path)) - 1)
        target = tmp_path / name
    target.write_text("ok", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "ok"
