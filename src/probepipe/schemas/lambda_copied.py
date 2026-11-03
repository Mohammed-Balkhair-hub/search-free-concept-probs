"""Validator for `results/derived/lambda_copied.json`, Section 2.4.8 (Task T17 step 1).

The copied constant of `copylr` (Section 3.5): the λ `cvlr` chooses with raw
scaling on the source setting of `directions.copylr` (`halud`, n = 1000,
`qwen1.5b`, seed 11, swept layer). The file also holds the CV AUROC of every λ
of the grid, so the choice can be audited from the file alone.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from omegaconf import DictConfig

from probepipe.config.loader import load_config
from probepipe.schemas.errors import SchemaError

KEYS = (
    "lambda",
    "scaling",
    "dataset",
    "model",
    "layer",
    "seed",
    "n_target",
    "n_train",
    "cv_auroc",
    "mean_auroc_by_lambda",
    "run_id",
)


def validate_lambda_copied(path: Path | str, cfg: DictConfig | None = None) -> None:
    """Raise SchemaError when the copied-constant file violates Section 2.4.8."""
    cfg = cfg or load_config()
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise SchemaError(["lambda_copied.json must be an object"])
    missing = [key for key in KEYS if key not in record]
    if missing:
        raise SchemaError([f"missing keys {missing}"])
    source = cfg.directions.copylr
    expected = {
        "scaling": str(source.scaling),
        "dataset": str(source.lambda_source_dataset),
        "model": str(source.lambda_source_model),
        "seed": int(source.lambda_source_seed),
        "n_target": int(source.lambda_source_n_train),
    }
    problems = [f"{key} is {record[key]!r}, not {value!r}" for key, value in expected.items() if record[key] != value]
    lambdas = [float(value) for value in cfg.directions.cvlr.lambdas]
    lam = record["lambda"]
    if not isinstance(lam, float) or lam not in lambdas:
        problems.append(f"lambda {lam!r} is not a value of the cvlr grid")
    if not isinstance(record["n_train"], int) or not 0 < record["n_train"] <= record["n_target"]:
        problems.append(f"n_train {record['n_train']!r} is not in 1 … n_target")
    if not isinstance(record["run_id"], str) or not record["run_id"]:
        problems.append("run_id must be a non-empty string")
    problems += _table_problems(record, lambdas)
    if problems:
        raise SchemaError(problems)


def _table_problems(record: dict, lambdas: list[float]) -> list[str]:
    """The grid table covers every λ, and its best value (ties to the larger λ) is the chosen one."""
    table = record["mean_auroc_by_lambda"]
    if not isinstance(table, dict) or sorted(float(key) for key in table) != sorted(lambdas):
        return ["mean_auroc_by_lambda must hold every lambda of the cvlr grid"]
    values = {float(key): value for key, value in table.items()}
    if not all(isinstance(value, float) and 0 <= value <= 1 for value in values.values()):
        return ["mean_auroc_by_lambda holds a value outside [0, 1]"]
    best = max(values, key=lambda lam: (values[lam], lam))
    problems = []
    if best != record["lambda"]:
        problems.append(f"the table's best lambda is {best}, not {record['lambda']}")
    if not math.isclose(values[best], record["cv_auroc"]):
        problems.append("cv_auroc is not the table value of the chosen lambda")
    return problems
