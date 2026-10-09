"""Config loading, read-only freeze, and the constants list."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ReadonlyConfigError

from probepipe.config.loader import ConfigError, load_config, repo_root


def flatten(node, prefix: str = "") -> list[str]:
    """Leaf paths of a config. Lists count as one leaf."""
    if OmegaConf.is_dict(node):
        keys: list[str] = []
        for key in node:
            child = f"{prefix}.{key}" if prefix else str(key)
            keys.extend(flatten(node[key], child))
        return keys
    return [prefix]


def constants_in_schemas(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    marker = "## constants"
    start = text.index(marker)
    rest = text[start:]
    fence = rest.index("```")
    body = rest[fence + 3 :]
    if body.startswith("\n"):
        body = body[1:]
    closing = body.index("```")
    return {line.strip() for line in body[:closing].splitlines() if line.strip()}


def test_each_experiment_loads_readonly() -> None:
    root = repo_root()
    paths = sorted((root / "configs" / "experiments").glob("E*.yaml"))
    assert len(paths) == 6
    for path in paths:
        cfg = load_config(path.stem)
        assert OmegaConf.is_readonly(cfg)
        assert cfg.experiment_id == path.stem
        with pytest.raises(ReadonlyConfigError):
            cfg.seed = 1


def test_override_whitelist() -> None:
    cfg = load_config("E1", overrides={"seed": 22, "limit_rows": 2})
    assert cfg.seed == 22
    assert cfg.limit_rows == 2
    with pytest.raises(ConfigError):
        load_config("E1", overrides={"n_jobs": 1})


def test_dedicated_files_match_base() -> None:
    root = repo_root() / "configs"
    base = OmegaConf.load(root / "base.yaml")
    assert base.models == OmegaConf.load(root / "models.yaml").models
    assert base.datasets == OmegaConf.load(root / "datasets.yaml").datasets
    assert base.concepts == OmegaConf.load(root / "concepts.yaml").concepts
    assert base.gates == OmegaConf.load(root / "gates.yaml").gates


def test_constants_match_schemas() -> None:
    root = repo_root()
    listed = constants_in_schemas(root / "docs" / "SCHEMAS.md")
    present = set(flatten(OmegaConf.load(root / "configs" / "base.yaml")))
    assert present == listed


def test_concept_counts() -> None:
    cfg = load_config()
    assert cfg.concepts.n_concepts == 46
    assert cfg.concepts.n_results == 40
    assert cfg.concepts.n_held_out == 6
