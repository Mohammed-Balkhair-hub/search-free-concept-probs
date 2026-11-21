"""The canonical results file and its freeze record (Section 2.4.7, Task T23).

    runs = read_run_list(root, cfg)                  # configs/canonical_runs.yaml
    problems = run_problems(root, cfg, runs)          # freezing definition (2)
    frame = build_frame(root, cfg, runs)              # the listed runs' metrics, in list order
    write_csv(frame, path, cfg)                       # columns of 2.4.5, UTF-8, LF, 6 significant digits
    validate_csv(path, cfg, runs)                     # freezing definition (3)
    record = frozen_record(...)                       # FROZEN.json, freezing definition (4)

The CSV is a pure function of the listed runs' `metrics.parquet` files: rows keep
the order of the run list and, within a run, the file's own order. Two machines
with the same run folders therefore write byte-identical files, which is what
T23's two-person check compares (`sha256`).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from probepipe.logging.run import RUN_LOG
from probepipe.schemas.errors import SchemaError
from probepipe.schemas.metrics import COLUMNS, validate_metrics_frame

INT_COLUMNS = {
    "layer": "int16",
    "n_train": "int32",
    "n_target": "int32",
    "repetition": "int8",
    "seed": "int32",
    "n_pos_eval": "int32",
    "n_neg_eval": "int32",
}
FLOAT_COLUMNS = ("lambda", "value")
_DIRTY = re.compile(r"INFO git_dirty (True|False)\s*$", re.MULTILINE)
_REVISION = re.compile(r"model_revision ([0-9a-f]+)")
_CHUNK = io.DEFAULT_BUFFER_SIZE


class FreezeError(RuntimeError):
    """Raised when the frozen file would be overwritten or does not match its record."""


def paths(root: Path, cfg: DictConfig) -> dict[str, Path]:
    spec = cfg.freeze
    out = root / str(spec.output_dir)
    return {
        "runs": root / str(spec.runs_file),
        "results": out / str(spec.results_file),
        "frozen": out / str(spec.frozen_file),
        "gate_table": root / str(cfg.gate_table.table_path),
    }


def read_run_list(root: Path, cfg: DictConfig) -> dict[str, list[str]]:
    """The run IDs per experiment, in the order of `canonical_runs.yaml`."""
    listed = OmegaConf.to_container(OmegaConf.load(paths(root, cfg)["runs"]).runs, resolve=True)
    return {str(experiment): [str(run_id) for run_id in run_ids] for experiment, run_ids in listed.items()}


def run_ids(runs: dict[str, list[str]]) -> list[str]:
    return [run_id for run_ids_ in runs.values() for run_id in run_ids_]


def _log(root: Path, cfg: DictConfig, run_id: str) -> Path:
    return root / str(cfg.logging.log_dirname) / run_id / RUN_LOG


def _metrics(root: Path, cfg: DictConfig, run_id: str) -> Path:
    return root / str(cfg.pipeline.results_dir) / run_id / str(cfg.pipeline.metrics_file)


def run_problems(root: Path, cfg: DictConfig, runs: dict[str, list[str]]) -> list[str]:
    """Freezing definition (2): clean tree, listed seeds, model revisions as in `models.yaml`; plus the plan's experiments."""
    problems = []
    allowed_experiments = {str(name) for name in cfg.freeze.experiments}
    seeds = {int(seed) for seed in cfg.seeds.experiments} | {int(seed) for seed in cfg.seeds.e6}
    all_ids = run_ids(runs)
    if len(all_ids) != len(set(all_ids)):
        problems.append("a run is listed twice")
    for experiment, ids in runs.items():
        if experiment not in allowed_experiments:
            problems.append(f"{experiment}: not an experiment of the frozen file")
        for run_id in ids:
            log, metrics = _log(root, cfg, run_id), _metrics(root, cfg, run_id)
            if not log.is_file() or not metrics.is_file():
                problems.append(f"{run_id}: run.log or metrics file missing")
                continue
            text = log.read_text(encoding="utf-8", errors="replace")
            dirty = _DIRTY.search(text)
            if dirty is None or dirty.group(1) != "False":
                problems.append(f"{run_id}: git_dirty is not False")
            frame = pd.read_parquet(metrics, columns=["experiment", "model", "seed"])
            if set(frame["experiment"].unique()) != {experiment}:
                problems.append(f"{run_id}: experiments {sorted(frame['experiment'].unique())}, listed under {experiment}")
            if not set(int(seed) for seed in frame["seed"].unique()) <= seeds:
                problems.append(f"{run_id}: a seed outside seeds.experiments and seeds.e6")
            revisions = set(_REVISION.findall(text))
            models = set(frame["model"].unique())
            expected = {str(cfg.models[model].revision) for model in models}
            if not revisions:
                problems.append(f"{run_id}: no model_revision in run.log")
            elif revisions != expected:
                problems.append(f"{run_id}: model_revision {sorted(revisions)} differs from models.yaml {sorted(expected)}")
    return problems


def build_frame(root: Path, cfg: DictConfig, runs: dict[str, list[str]]) -> pd.DataFrame:
    """The listed runs' metrics, concatenated in list order, columns of 2.4.5."""
    frames = [pd.read_parquet(_metrics(root, cfg, run_id)) for run_id in run_ids(runs)]
    frame = pd.concat(frames, ignore_index=True)
    return frame[list(COLUMNS)]


def csv_bytes(frame: pd.DataFrame, cfg: DictConfig) -> bytes:
    """The CSV text: UTF-8, LF, `.` decimal, floats with `metrics.export_significant_digits` significant digits."""
    buffer = io.StringIO()
    digits = int(cfg.metrics.export_significant_digits)
    frame.to_csv(buffer, index=False, lineterminator="\n", float_format=f"%.{digits}g")
    return buffer.getvalue().encode("utf-8")


def write_csv(frame: pd.DataFrame, path: Path, cfg: DictConfig) -> str:
    """Write the CSV and return its SHA-256."""
    data = csv_bytes(frame, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    """The CSV back as typed columns of 2.4.5 (strings stay strings; empty floats are NaN)."""
    dtypes = {column: "string" for column in COLUMNS if column not in INT_COLUMNS and column not in FLOAT_COLUMNS}
    dtypes.update(INT_COLUMNS)
    dtypes.update({column: "float64" for column in FLOAT_COLUMNS})
    frame = pd.read_csv(path, dtype=dtypes, keep_default_na=False, na_values={c: [""] for c in FLOAT_COLUMNS})
    for column in dtypes:
        if dtypes[column] == "string":
            frame[column] = frame[column].astype(object).astype(str)
    return frame


def validate_csv(path: Path, cfg: DictConfig, runs: dict[str, list[str]]) -> int:
    """Freezing definition (3) and T23's run-list test; returns the row count."""
    raw = path.read_bytes()
    problems = []
    if b"\r" in raw:
        problems.append("the CSV has CR characters (LF line endings required)")
    header = raw.split(b"\n", 1)[0].decode("utf-8")
    if header.split(",") != list(COLUMNS):
        problems.append("the CSV header is not the columns of 2.4.5 in order")
    frame = read_csv(path)
    try:
        validate_metrics_frame(frame, cfg)
    except SchemaError as error:
        problems += [f"schema: {message}" for message in error.messages]
    outside = set(frame["run_id"].unique()) - set(run_ids(runs))
    if outside:
        problems.append(f"run_ids outside canonical_runs.yaml: {sorted(outside)}")
    missing = set(run_ids(runs)) - set(frame["run_id"].unique())
    if missing:
        problems.append(f"listed runs with no row: {sorted(missing)}")
    if problems:
        raise SchemaError(problems)
    return int(len(frame))


def frozen_record(cfg: DictConfig, sha: str, n_rows: int, runs: dict[str, list[str]], git_commit: str,
                  gate_table_sha: str, gate_sources: dict) -> dict:
    """FROZEN.json (Section 2.4.7), plus the gate table's hash and sources."""
    return {
        "results_file": f"{cfg.freeze.output_dir}/{cfg.freeze.results_file}",
        "sha256": sha,
        "n_rows": n_rows,
        "git_tag": str(cfg.freeze.git_tag),
        "git_commit": git_commit,
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_by": str(cfg.freeze.frozen_by),
        "run_ids": run_ids(runs),
        "runs_by_experiment": runs,
        "gate_table_file": str(cfg.gate_table.table_path),
        "gate_table_sha256": gate_table_sha,
        "gate_table_sources": gate_sources,
    }


def write_frozen(record: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_frozen(root: Path, cfg: DictConfig) -> pd.DataFrame:
    """Freezing definition (6): the canonical results, read only after their SHA-256 matches FROZEN.json."""
    where = paths(root, cfg)
    record = json.loads(where["frozen"].read_text(encoding="utf-8"))
    actual = sha256(where["results"])
    if actual != record["sha256"]:
        raise FreezeError(f"{where['results']} has SHA-256 {actual}, FROZEN.json records {record['sha256']}")
    return read_csv(where["results"])
