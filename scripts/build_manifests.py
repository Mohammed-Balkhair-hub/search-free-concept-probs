"""Task T02 entry point: download the four sources and build the row manifests.

    python scripts/build_manifests.py                      # all four datasets
    python scripts/build_manifests.py --datasets mwe tqa    # a subset
    python scripts/build_manifests.py --limit-rows 40       # quick development run

Writes `data/raw/<dataset>/...` (never modified afterwards),
`data/manifests/<dataset>/rows.parquet`, `data/manifests/<dataset>/build.log`,
and records every raw file's SHA-256 in `configs/datasets.yaml` and
`configs/concepts.yaml` (mirrored into `configs/base.yaml`).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.data.build import build_dataset
from probepipe.data.cap import load_token_counter
from probepipe.data.config_record import record_raw_hashes
from probepipe.data.manifest import BuildReport, build_log_path, rows_path
from probepipe.logging.run import start_run

TASK_ID = "T02"
OWNER = "SA"


def parse_args(cfg) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(cfg.data.build_datasets),
        help="dataset short names to build, in order",
    )
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=None,
        help="debug row budget per dataset; halves into items",
    )
    parser.add_argument(
        "--keep-hashes",
        action="store_true",
        help="do not write newly computed SHA-256 values into the config files",
    )
    return parser.parse_args()


def main() -> None:
    configure_process()
    root = repo_root()
    args = parse_args(load_config(root=root))
    overrides = {} if args.limit_rows is None else {"limit_rows": args.limit_rows}
    with start_run(task_id=TASK_ID, owner=OWNER, overrides=overrides, root=root) as run:
        cfg = load_config(overrides=overrides, root=root)
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        counter = load_token_counter(cfg)
        for dataset in args.datasets:
            report = build_dataset(cfg, root, dataset, counter, log)
            run.record_output(rows_path(cfg, root, dataset))
            run.record_output(build_log_path(cfg, root, dataset))
            if not args.keep_hashes:
                changed = record_raw_hashes(root, report.raw)
                log.info("config keys updated %s", len(changed))
            _print_summary(report)


def _print_summary(report: BuildReport) -> None:
    print(
        f"{report.dataset}: items_read={report.items_read} "
        f"items_dropped={report.items_dropped} rows_written={report.rows_written} "
        f"longest_answer_chars={report.longest_answer_chars} "
        f"xxhash={report.manifest_xxhash}"
    )


if __name__ == "__main__":
    main()
