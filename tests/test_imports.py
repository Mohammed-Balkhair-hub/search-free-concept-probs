"""Project code does not import the libraries the plan forbids."""

from __future__ import annotations

import ast
from pathlib import Path

from probepipe.config.loader import repo_root

_FORBIDDEN = {"bitsandbytes", "pyvene", "seaborn", "plotnine"}


def _imported(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else ""
            if name == "import_module" and isinstance(node.args[0], ast.Constant):
                value = node.args[0].value
                if isinstance(value, str):
                    found.add(value.split(".")[0])
    return found


def test_forbidden_libraries_are_not_imported() -> None:
    root = repo_root() / "src"
    found: list[str] = []
    for path in sorted(root.rglob("*.py")):
        overlap = _imported(path) & _FORBIDDEN
        for name in sorted(overlap):
            found.append(f"{path} imports {name}")
    assert found == []


def test_packages_import() -> None:
    import probepipe
    import probepipe.baselines
    import probepipe.config
    import probepipe.data
    import probepipe.directions
    import probepipe.experiments
    import probepipe.extract
    import probepipe.figures
    import probepipe.gates
    import probepipe.layers
    import probepipe.logging
    import probepipe.metrics
    import probepipe.pipeline
    import probepipe.results
    import probepipe.splits
    import probepipe.stats
    import probepipe.thresholds

    assert probepipe.__doc__
    import logging

    assert logging.getLogger("probepipe").name == "probepipe"
