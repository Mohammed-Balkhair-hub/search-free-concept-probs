"""Start one logged run so the logging wrapper can be checked by hand."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.process import configure_process
from probepipe.logging.run import start_run


def main() -> None:
    configure_process()
    with start_run(task_id="T01", canonical=False) as run:
        print(run.run_id)


if __name__ == "__main__":
    main()
