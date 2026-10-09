"""Process start-up rules shared by every entry point."""

from __future__ import annotations

import multiprocessing
import sys


def configure_process() -> None:
    """Use spawn on Windows so child processes do not re-run entry points."""
    if sys.platform != "win32":
        return
    try:
        multiprocessing.set_start_method("spawn")
    except RuntimeError:
        return
