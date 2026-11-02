"""Task T17 step 1: the `lambda_copied.json` validator (Section 2.4.8)."""

from __future__ import annotations

import json

import pytest

from probepipe.config.loader import load_config
from probepipe.schemas import SchemaError, validate_lambda_copied

CFG = load_config()
LAMBDAS = [float(value) for value in CFG.directions.cvlr.lambdas]
CHOSEN = LAMBDAS[len(LAMBDAS) // 2]


def good_record() -> dict:
    table = {repr(lam): 0.9 - abs(LAMBDAS.index(lam) - LAMBDAS.index(CHOSEN)) / 100 for lam in LAMBDAS}
    source = CFG.directions.copylr
    return {
        "lambda": CHOSEN, "scaling": str(source.scaling), "dataset": str(source.lambda_source_dataset),
        "model": str(source.lambda_source_model), "layer": 18, "seed": int(source.lambda_source_seed),
        "n_target": int(source.lambda_source_n_train), "n_train": int(source.lambda_source_n_train),
        "cv_auroc": 0.9, "mean_auroc_by_lambda": table, "run_id": "20261103-000000-T17-qwen1.5b-halud-s11",
    }


def test_good_record_validates(tmp_path) -> None:
    path = tmp_path / "lambda_copied.json"
    path.write_text(json.dumps(good_record()), encoding="utf-8")
    validate_lambda_copied(path, CFG)


@pytest.mark.parametrize(
    "change",
    [
        {"scaling": "zscore"},
        {"dataset": "tqa"},
        {"seed": 22},
        {"n_target": 500},
        {"lambda": 0.5},
        {"lambda": LAMBDAS[0]},
        {"cv_auroc": 0.95},
        {"n_train": 0},
        {"run_id": ""},
    ],
)
def test_bad_records_are_refused(tmp_path, change) -> None:
    path = tmp_path / "lambda_copied.json"
    path.write_text(json.dumps({**good_record(), **change}), encoding="utf-8")
    with pytest.raises(SchemaError):
        validate_lambda_copied(path, CFG)


def test_ties_go_to_the_larger_lambda(tmp_path) -> None:
    record = good_record()
    larger = LAMBDAS[LAMBDAS.index(CHOSEN) + 1]
    record["mean_auroc_by_lambda"][repr(larger)] = record["cv_auroc"]
    path = tmp_path / "lambda_copied.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SchemaError, match="best lambda"):
        validate_lambda_copied(path, CFG)
    record["lambda"] = larger
    path.write_text(json.dumps(record), encoding="utf-8")
    validate_lambda_copied(path, CFG)
