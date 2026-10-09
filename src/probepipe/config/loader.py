"""Load base.yaml, merge an experiment file, and freeze the result."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

_BASE_NAME = "base.yaml"
_SHARED_FILES = ("models.yaml", "datasets.yaml", "concepts.yaml", "gates.yaml")
_EXPERIMENT_DIR = "experiments"
_YAML_SUFFIX = ".yaml"


class ConfigError(Exception):
    """Raised when configuration cannot be loaded or overridden."""


def repo_root() -> Path:
    """Return the repository root, the directory that contains configs/base.yaml."""
    start = Path(__file__).resolve()
    for parent in start.parents:
        if (parent / "configs" / _BASE_NAME).is_file():
            return parent
    raise ConfigError("configs/base.yaml not found")


def load_config(
    experiment: str | None = None,
    overrides: dict | None = None,
    root: Path | None = None,
) -> DictConfig:
    """Load base.yaml, merge shared files and one experiment, then set read-only.

    Command-line overrides are limited to the whitelist stored in the config.
    """
    root = repo_root() if root is None else Path(root)
    base_path = root / "configs" / _BASE_NAME
    if not base_path.is_file():
        raise ConfigError(f"missing config file: {base_path}")
    cfg = OmegaConf.load(base_path)
    for name in _SHARED_FILES:
        path = root / "configs" / name
        if path.is_file():
            cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if experiment is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(_experiment_path(root, experiment)))
    if overrides:
        cfg = _apply_overrides(cfg, overrides)
    OmegaConf.set_readonly(cfg, True)
    return cfg


def write_snapshot(cfg: DictConfig, path: Path, provenance: dict) -> None:
    """Write the merged config plus a top-level _provenance group."""
    container = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(container, dict):
        raise ConfigError("merged config is not a mapping")
    container["_provenance"] = provenance
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(OmegaConf.to_yaml(container), encoding="utf-8")


def _experiment_path(root: Path, experiment: str) -> Path:
    name = experiment if experiment.endswith(_YAML_SUFFIX) else experiment + _YAML_SUFFIX
    path = root / "configs" / _EXPERIMENT_DIR / name
    if not path.is_file():
        raise ConfigError(f"missing experiment file: {name}")
    return path


def _apply_overrides(cfg: DictConfig, overrides: dict) -> DictConfig:
    allowed = set(cfg.cli_override_whitelist)
    unknown = [key for key in overrides if key not in allowed]
    if unknown:
        joined = ", ".join(str(key) for key in unknown)
        raise ConfigError(f"overrides not allowed: {joined}")
    editable = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    for key, value in overrides.items():
        if key not in editable:
            raise ConfigError(f"unknown override key: {key}")
        editable[key] = value
    return editable
