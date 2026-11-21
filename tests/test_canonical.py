"""Task T23: the canonical results file, its checks and the n-axis gate class."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from probepipe.config.loader import load_config, repo_root
from probepipe.gates.table import FALSE, TRUE, classify_unit
from probepipe.results.canonical import (
    FreezeError,
    build_frame,
    csv_bytes,
    frozen_record,
    paths,
    read_frozen,
    read_run_list,
    run_problems,
    validate_csv,
    write_csv,
    write_frozen,
)
from probepipe.schemas.errors import SchemaError

FIXTURE = repo_root() / "tests" / "fixtures" / "metrics_good.parquet"
RUNS = {"E1": ["20260101-000000-T14-qwen1.5b-mwe-s11"], "E3": ["20260101-000001-T17-qwen1.5b-mwe-s11"]}


@pytest.fixture()
def cfg():
    return load_config()


def make_run(root: Path, cfg, run_id: str, experiment: str, dirty: bool = False, revision: str | None = None,
             seed: int = 11, rows: int = 3) -> None:
    base = pd.read_parquet(FIXTURE)
    frame = pd.concat([base] * rows, ignore_index=True)
    frame["run_id"] = run_id
    frame["experiment"] = experiment
    frame["seed"] = pd.Series([seed] * rows, dtype="int32")
    frame["value"] = [0.123456789 * (index + 1) for index in range(rows)]
    frame["concept"] = [f"concept-{index}" for index in range(rows)]
    run_dir = root / str(cfg.pipeline.results_dir) / run_id
    run_dir.mkdir(parents=True)
    frame.to_parquet(run_dir / str(cfg.pipeline.metrics_file), index=False)
    log_dir = root / str(cfg.logging.log_dirname) / run_id
    log_dir.mkdir(parents=True)
    revision = str(cfg.models["qwen1.5b"].revision) if revision is None else revision
    (log_dir / "run.log").write_text(
        f"2026-01-01 00:00:00,000 INFO git_dirty {dirty}\n"
        f"2026-01-01 00:00:01,000 INFO inputs cache x model_revision {revision}\n",
        encoding="utf-8",
    )


def make_repo(root: Path, cfg, runs=RUNS) -> None:
    for experiment, ids in runs.items():
        for run_id in ids:
            make_run(root, cfg, run_id, experiment)
    runs_file = paths(root, cfg)["runs"]
    runs_file.parent.mkdir(parents=True, exist_ok=True)
    lines = ["runs:"] + [f"  {e}:\n" + "\n".join(f"  - {r}" for r in ids) for e, ids in runs.items()]
    runs_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build_is_deterministic_and_valid(tmp_path: Path, cfg) -> None:
    make_repo(tmp_path, cfg)
    runs = read_run_list(tmp_path, cfg)
    assert runs == RUNS
    assert run_problems(tmp_path, cfg, runs) == []
    frame = build_frame(tmp_path, cfg, runs)
    path = paths(tmp_path, cfg)["results"]
    sha = write_csv(frame, path, cfg)
    assert sha == write_csv(build_frame(tmp_path, cfg, runs), path, cfg)
    assert validate_csv(path, cfg, runs) == len(frame) == 6
    raw = path.read_bytes()
    assert b"\r" not in raw
    assert b"0.123457" in raw and b"0.123456789" not in raw  # 6 significant digits
    assert list(frame["run_id"].unique()) == RUNS["E1"] + RUNS["E3"]  # list order


@pytest.mark.parametrize(
    "change, message",
    [
        ({"dirty": True}, "git_dirty"),
        ({"revision": "deadbeef"}, "model_revision"),
        ({"seed": 7}, "seed outside"),
        ({"experiment": "E2"}, "listed under"),
    ],
)
def test_run_checks_refuse(tmp_path: Path, cfg, change: dict, message: str) -> None:
    make_repo(tmp_path, cfg, {"E1": RUNS["E1"]})
    bad = "20260101-000002-T15-qwen1.5b-mwe-s11"
    make_run(tmp_path, cfg, bad, change.pop("experiment", "E1"), **change)
    runs = {"E1": RUNS["E1"] + [bad]}
    problems = run_problems(tmp_path, cfg, runs)
    assert any(message in problem and bad in problem for problem in problems)


def test_validate_refuses_a_run_outside_the_list(tmp_path: Path, cfg) -> None:
    make_repo(tmp_path, cfg)
    runs = read_run_list(tmp_path, cfg)
    path = paths(tmp_path, cfg)["results"]
    write_csv(build_frame(tmp_path, cfg, runs), path, cfg)
    with pytest.raises(SchemaError):
        validate_csv(path, cfg, {"E1": RUNS["E1"]})


def test_read_frozen_checks_the_hash(tmp_path: Path, cfg) -> None:
    make_repo(tmp_path, cfg)
    runs = read_run_list(tmp_path, cfg)
    where = paths(tmp_path, cfg)
    frame = build_frame(tmp_path, cfg, runs)
    sha = write_csv(frame, where["results"], cfg)
    write_frozen(frozen_record(cfg, sha, len(frame), runs, "abc", "0" * 64, {}), where["frozen"])
    record = json.loads(where["frozen"].read_text(encoding="utf-8"))
    assert record["n_rows"] == len(frame) and record["git_tag"] == str(cfg.freeze.git_tag)
    assert len(read_frozen(tmp_path, cfg)) == len(frame)
    where["results"].write_bytes(csv_bytes(frame.head(1), cfg))
    with pytest.raises(FreezeError):
        read_frozen(tmp_path, cfg)


def _rows(rejected_cells: set[tuple[str, int]], seeds=(11, 22, 33)) -> pd.DataFrame:
    records = []
    for estimator in ("mm", "oas"):
        for n in (50, 1000):
            for seed in seeds:
                decision = "reject" if (estimator, n) in rejected_cells else "pass"
                records.append({"gate": "signal", "estimator": estimator, "n_target": n, "seed": seed, "decision": decision})
    return pd.DataFrame.from_records(records)


def test_true_rejection_needs_every_n(cfg) -> None:
    every = {("mm", 50), ("mm", 1000), ("oas", 50), ("oas", 1000)}
    assert classify_unit(_rows(every), cfg) == TRUE
    # every estimator at n = 1,000 (the v1 definition) but not at n = 50: no longer true
    assert classify_unit(_rows({("mm", 1000), ("oas", 1000)}), cfg) != TRUE
    assert classify_unit(_rows({("mm", 50), ("mm", 1000)}), cfg) == FALSE  # one estimator only
