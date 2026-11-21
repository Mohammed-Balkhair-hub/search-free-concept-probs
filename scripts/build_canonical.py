"""Task T23: build, verify and freeze the canonical results file (Section 2.4.7).

    python scripts/build_canonical.py build     # MB: write results_v1.csv and FROZEN.json (refuses if FROZEN.json exists)
    python scripts/build_canonical.py verify    # TA, SA: rebuild in memory from the same run folders; print the SHA-256

`build` checks every listed run (clean tree, listed seed, model revision),
concatenates their metrics in the order of `configs/canonical_runs.yaml`,
writes the CSV, validates it against 2.4.5 and writes `FROZEN.json` with the
SHA-256, row count and run list. `verify` is the two-person check: it rebuilds
the CSV without writing it and compares its SHA-256 with `FROZEN.json` and
with the file on disk. The git tag `v1.0-frozen` is set by hand once the
three hashes agree (T23 step 5).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import hashlib

from omegaconf import OmegaConf

from probepipe.config.loader import load_config, repo_root
from probepipe.results.canonical import (
    FreezeError,
    build_frame,
    csv_bytes,
    frozen_record,
    paths,
    read_run_list,
    run_problems,
    sha256,
    validate_csv,
    write_csv,
    write_frozen,
)


def head_commit(root: Path) -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                          check=True).stdout.strip()


def tree_is_clean(root: Path) -> bool:
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True)
    return not status.stdout.strip()


def gate_sources(root: Path, cfg) -> dict:
    listed = OmegaConf.load(paths(root, cfg)["runs"])
    return OmegaConf.to_container(listed.gate_table, resolve=True)


def cmd_build(root: Path, cfg) -> None:
    where = paths(root, cfg)
    if where["frozen"].exists():
        raise FreezeError(f"{where['frozen']} exists: v1 is never rebuilt (T23 rule 6); use verify, or make v2")
    if not tree_is_clean(root):
        raise SystemExit("the git tree is not clean; commit first so FROZEN.json names the commit the file came from")
    runs = read_run_list(root, cfg)
    sources = gate_sources(root, cfg)
    if not sources.get("build"):
        raise SystemExit("canonical_runs.yaml: gate_table.build is not set")
    problems = run_problems(root, cfg, runs)
    if problems:
        raise SystemExit("run checks failed:\n  " + "\n  ".join(problems))
    frame = build_frame(root, cfg, runs)
    sha = write_csv(frame, where["results"], cfg)
    n_rows = validate_csv(where["results"], cfg, runs)
    if n_rows != len(frame):
        raise SystemExit(f"row count {n_rows} read back, {len(frame)} written")
    record = frozen_record(cfg, sha, n_rows, runs, head_commit(root), sha256(where["gate_table"]), sources)
    write_frozen(record, where["frozen"])
    size = where["results"].stat().st_size
    print(f"wrote {where['results'].relative_to(root).as_posix()}: {n_rows} rows, {size / 1e6:.1f} MB")
    print(f"sha256 {sha}")
    print(f"wrote {where['frozen'].relative_to(root).as_posix()}")


def cmd_verify(root: Path, cfg) -> None:
    where = paths(root, cfg)
    runs = read_run_list(root, cfg)
    problems = run_problems(root, cfg, runs)
    rebuilt = hashlib.sha256(csv_bytes(build_frame(root, cfg, runs), cfg)).hexdigest()
    record = json.loads(where["frozen"].read_text(encoding="utf-8")) if where["frozen"].exists() else {}
    on_disk = sha256(where["results"]) if where["results"].exists() else None
    print(f"rebuilt sha256     {rebuilt}")
    print(f"FROZEN.json sha256 {record.get('sha256')}")
    print(f"file sha256        {on_disk}")
    gate = sha256(where["gate_table"])
    print(f"gate table sha256  {gate} (FROZEN.json {record.get('gate_table_sha256')})")
    ok = not problems and rebuilt == record.get("sha256") == on_disk and gate == record.get("gate_table_sha256")
    for problem in problems:
        print(f"  run check: {problem}")
    print("verify: PASS" if ok else "verify: FAIL")
    if not ok:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "verify"])
    args = parser.parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    if args.command == "build":
        cmd_build(root, cfg)
    else:
        cmd_verify(root, cfg)


if __name__ == "__main__":
    main()
