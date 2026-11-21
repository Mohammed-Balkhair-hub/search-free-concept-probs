"""Run identifiers, file logs, and one MLflow run per entry point."""

from __future__ import annotations

import logging
import os
import platform
import socket
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import psutil
import xxhash
from omegaconf import DictConfig, OmegaConf

from probepipe.config.loader import load_config, repo_root, write_snapshot
from probepipe.config.process import configure_process

_LOG_FILENAME = "run.log"
RUN_LOG = _LOG_FILENAME
_CONFIG_FILENAME = "config.yaml"
_MISSING = "unavailable"
_CANONICAL_TRUE = "true"
_CANONICAL_FALSE = "false"


class DirtyTreeError(Exception):
    """Raised when a canonical run is started from a dirty working tree."""


@dataclass
class Run:
    """One entry-point execution."""

    run_id: str
    log_dir: Path
    mlflow_run_id: str
    outputs: list[Path] = field(default_factory=list)

    def record_output(self, path: Path) -> None:
        """Remember an output file so its xxhash is logged at the end."""
        self.outputs.append(Path(path))


class start_run:
    """Context manager that creates logs/<run_id>/ and an MLflow run."""

    def __init__(
        self,
        task_id: str,
        experiment: str | None = None,
        overrides: dict | None = None,
        owner: str | None = None,
        canonical: bool = False,
        root: Path | None = None,
        log_root: Path | None = None,
        tracking_uri: Path | str | None = None,
    ) -> None:
        self.task_id = task_id
        self.experiment = experiment
        self.overrides = overrides
        self.owner = owner
        self.canonical = canonical
        self.root = repo_root() if root is None else Path(root)
        self.log_root = log_root
        self.tracking_uri = tracking_uri
        self.cfg: DictConfig | None = None
        self.run: Run | None = None
        self._started = 0
        self._logger: logging.Logger | None = None
        self._handlers: list[logging.Handler] = []

    def __enter__(self) -> Run:
        configure_process()
        cfg = _with_task_id(load_config(self.experiment, self.overrides, root=self.root), self.task_id)
        self.cfg = cfg
        owner = cfg.project.owner if self.owner is None else self.owner
        dirty = working_tree_dirty(self.root)
        if self.canonical and dirty:
            raise DirtyTreeError("canonical runs require a clean git tree")
        run_id = make_run_id(cfg, self.task_id)
        log_root = self.root / str(cfg.logging.log_dirname) if self.log_root is None else Path(self.log_root)
        log_dir = log_root / run_id
        log_dir.mkdir(parents=True, exist_ok=True)
        full_commit = git_commit(self.root)
        short_len = int(cfg.logging.git_short_hash_hex_chars)
        provenance = {
            "git_commit": full_commit,
            "git_commit_short": full_commit[:short_len],
            "git_dirty": dirty,
            "lockfile_xxhash": content_xxhash(
                self.root / str(cfg.env.lockfile),
                int(cfg.hash_chunk_bytes),
            ),
            "python_version": platform.python_version(),
            "torch_version": _torch_version(),
            "cuda_version": _cuda_version(),
            "gpu_name": _gpu_name(),
            "hostname": socket.gethostname(),
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        snapshot = log_dir / _CONFIG_FILENAME
        write_snapshot(cfg, snapshot, provenance)
        logger = _build_logger(log_dir / _LOG_FILENAME)
        self._logger = logger
        self._handlers = list(logger.handlers)
        self._started = time.perf_counter()
        _log_start(logger, run_id, self.task_id, provenance, cfg)
        tracking = self.root / str(cfg.logging.mlflow_tracking_dir) if self.tracking_uri is None else self.tracking_uri
        mlflow_run_id = _open_mlflow(
            tracking_uri=Path(tracking),
            experiment_name=str(cfg.experiment_id),
            run_id=run_id,
            cfg=cfg,
            task_id=self.task_id,
            git_commit=full_commit,
            owner=str(owner),
            canonical=self.canonical,
            param_max_chars=int(cfg.logging.mlflow_param_value_max_chars),
        )
        self.run = Run(run_id=run_id, log_dir=log_dir, mlflow_run_id=mlflow_run_id)
        return self.run

    def __exit__(self, exc_type, exc, traceback) -> None:
        logger = self._logger
        run = self.run
        cfg = self.cfg
        if logger is None or run is None or cfg is None:
            return
        elapsed = time.perf_counter() - self._started
        hashes = _output_hashes(run, int(cfg.hash_chunk_bytes))
        logger.info("wall_seconds %s", elapsed)
        logger.info("peak_gpu_bytes %s", _peak_gpu_bytes())
        for path, digest in hashes:
            logger.info("output %s %s", path, digest)
        for handler in self._handlers:
            handler.flush()
        if mlflow.active_run() is not None:
            log_path = run.log_dir / _LOG_FILENAME
            snapshot = run.log_dir / _CONFIG_FILENAME
            if snapshot.is_file():
                mlflow.log_artifact(str(snapshot))
            if log_path.is_file():
                mlflow.log_artifact(str(log_path))
            mlflow.end_run()
        for handler in self._handlers:
            logger.removeHandler(handler)
            handler.close()


def _with_task_id(cfg: DictConfig, task_id: str) -> DictConfig:
    """The merged config with `task_id` set to this run's task.

    `base.yaml` holds a default `task_id`; without this, every snapshot and
    MLflow param set would name that default instead of the task that ran.
    """
    if cfg.task_id == task_id:
        return cfg
    editable = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    editable.task_id = task_id
    OmegaConf.set_readonly(editable, True)
    return editable


def make_run_id(cfg: DictConfig, task_id: str, when: datetime | None = None) -> str:
    """Build the run id, or return a whitelist override when one was set."""
    if cfg.run_id not in (None, ""):
        return str(cfg.run_id)
    moment = datetime.now() if when is None else when
    return str(cfg.logging.run_id_template).format(
        date=moment.strftime(str(cfg.logging.run_id_date_format)),
        time=moment.strftime(str(cfg.logging.run_id_time_format)),
        task_id=task_id,
        model=cfg.model,
        dataset=cfg.dataset,
        seed=cfg.seed,
    )


def working_tree_dirty(root: Path) -> bool:
    """Return whether git status --porcelain is non-empty. Missing git counts as dirty."""
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return True
    return proc.stdout.strip() != ""


def git_commit(root: Path) -> str:
    """Return the full HEAD hash, or the unavailable token when git cannot answer."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return _MISSING
    return proc.stdout.strip()


def content_xxhash(path: Path, chunk_size: int) -> str:
    """xxhash of a file. A missing file returns the unavailable token."""
    if not path.is_file():
        return _MISSING
    hasher = xxhash.xxh64()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if block == b"":
                break
            hasher.update(block)
    return hasher.hexdigest()


def _build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"probepipe.run.{log_path.parent.name}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console)
    return logger


def _log_start(logger: logging.Logger, run_id: str, task_id: str, provenance: dict, cfg: DictConfig) -> None:
    logger.info("run_id %s", run_id)
    logger.info("task_id %s", task_id)
    logger.info("git_commit %s", provenance["git_commit"])
    logger.info("git_commit_short %s", provenance["git_commit_short"])
    logger.info("git_dirty %s", provenance["git_dirty"])
    logger.info("python_version %s", provenance["python_version"])
    logger.info("lockfile_xxhash %s", provenance["lockfile_xxhash"])
    logger.info("gpu_name %s", provenance["gpu_name"])
    logger.info("cuda_version %s", provenance["cuda_version"])
    logger.info("free_ram_bytes %s", _free_ram_bytes())
    logger.info("free_disk_bytes %s", _free_disk_bytes(repo_root()))
    logger.info("config %s", OmegaConf.to_yaml(cfg))
    logger.debug("torch_version %s", provenance["torch_version"])


def _open_mlflow(
    tracking_uri: Path,
    experiment_name: str,
    run_id: str,
    cfg: DictConfig,
    task_id: str,
    git_commit: str,
    owner: str,
    canonical: bool,
    param_max_chars: int,
) -> str:
    tracking_uri.mkdir(parents=True, exist_ok=True)
    # MLflow 3.16 keeps the local file store only when this opt-in is set.
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    mlflow.start_run(run_name=run_id)
    active = mlflow.active_run()
    if active is None:
        raise RuntimeError("MLflow did not start a run")
    mlflow.set_tag("task_id", task_id)
    mlflow.set_tag("git_commit", git_commit)
    mlflow.set_tag("owner", owner)
    mlflow.set_tag("canonical", _CANONICAL_TRUE if canonical else _CANONICAL_FALSE)
    container = OmegaConf.to_container(cfg, resolve=True)
    if isinstance(container, dict):
        for key, value in _flatten(container):
            text = "" if value is None else str(value)
            mlflow.log_param(key, text[:param_max_chars])
    return active.info.run_id


def _flatten(mapping: dict, prefix: str = "") -> list[tuple[str, object]]:
    items: list[tuple[str, object]] = []
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            items.extend(_flatten(value, name))
        else:
            items.append((name, value))
    return items


def _output_hashes(run: Run, chunk_size: int) -> list[tuple[str, str]]:
    paths = list(run.outputs)
    paths.append(run.log_dir / _CONFIG_FILENAME)
    hashed: list[tuple[str, str]] = []
    for path in paths:
        hashed.append((str(path), content_xxhash(path, chunk_size)))
    return hashed


def _torch_version() -> str:
    try:
        import torch
    except ImportError:
        return _MISSING
    return str(torch.__version__)


def _cuda_version() -> str:
    try:
        import torch
    except ImportError:
        return _MISSING
    cuda = getattr(torch.version, "cuda", None)
    if cuda in (None, ""):
        return _MISSING
    return str(cuda)


def _gpu_name() -> str:
    try:
        import torch
    except ImportError:
        return _MISSING
    if not torch.cuda.is_available():
        return _MISSING
    return str(torch.cuda.get_device_name(0))


def _peak_gpu_bytes() -> str:
    try:
        import torch
    except ImportError:
        return _MISSING
    if not torch.cuda.is_available():
        return _MISSING
    return str(torch.cuda.max_memory_allocated())


def _free_ram_bytes() -> int:
    return int(psutil.virtual_memory().available)


def _free_disk_bytes(path: Path) -> int:
    return int(psutil.disk_usage(str(path)).free)
