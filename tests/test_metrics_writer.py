"""Long-format metrics writer of Section 2.4.5 (Task T07)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from probepipe.metrics import MetricsWriter, export_csv
from probepipe.schemas import SchemaError, validate_metrics


def _setting(**changes) -> dict:
    setting = {
        "experiment": "E1",
        "task_id": "T14",
        "run_id": "20261020-141502-T14-qwen1.5b-mwe-s11",
        "git_commit": "abc1234",
        "model": "qwen1.5b",
        "dataset": "mwe",
        "concept": "coordinate-itself",
        "layer": 16,
        "layer_rule": "swept",
        "estimator": "lw",
        "lambda": 0.25,
        "n_train": 1000,
        "n_target": 1000,
        "threshold_rule": "pct",
        "threshold_split": "thr",
        "objective": "target_fpr",
        "label_mode": "real",
        "repetition": -1,
        "fit_dataset": "mwe",
        "seed": 11,
        "eval_split": "test",
        "n_pos_eval": 300,
        "n_neg_eval": 300,
    }
    setting.update(changes)
    return setting


def test_writer_output_passes_validator(tmp_path) -> None:
    path = tmp_path / "metrics.parquet"
    with MetricsWriter(path) as writer:
        writer.add(_setting(), {"auroc": 0.91, "recall_at_target": 0.4, "achieved_fpr": 0.03})
        writer.add(_setting(estimator="mm", **{"lambda": float("nan")}), {"auroc": 0.88})
    validate_metrics(path)
    frame = pd.read_parquet(path)
    assert len(frame) == 4
    assert set(frame["metric"]) == {"auroc", "recall_at_target", "achieved_fpr"}
    assert str(frame["layer"].dtype) == "int16"


def test_unknown_metric_name_is_rejected(tmp_path) -> None:
    writer = MetricsWriter(tmp_path / "metrics.parquet")
    with pytest.raises(SchemaError):
        writer.add(_setting(), {"accuracy": 0.9})


def test_missing_or_extra_setting_column_is_rejected(tmp_path) -> None:
    writer = MetricsWriter(tmp_path / "metrics.parquet")
    incomplete = _setting()
    del incomplete["seed"]
    with pytest.raises(SchemaError):
        writer.add(incomplete, {"auroc": 0.9})
    with pytest.raises(SchemaError):
        writer.add(_setting(extra="x"), {"auroc": 0.9})


@pytest.mark.parametrize(
    "changes",
    [
        {"layer": 16.7},
        {"layer": 40000},
        {"seed": "11"},
        {"n_train": float("nan")},
        {"n_target": 1000.0},
        {"repetition": 200},
        {"seed": True},
        {"concept": None},
        {"lambda": "0.25"},
    ],
)
def test_setting_value_that_a_cast_would_change_is_rejected(tmp_path, changes) -> None:
    writer = MetricsWriter(tmp_path / "metrics.parquet")
    with pytest.raises(SchemaError):
        writer.add(_setting(**changes), {"auroc": 0.9})


@pytest.mark.parametrize("value", [None, "0.9", True])
def test_metric_value_must_be_a_real_number(tmp_path, value) -> None:
    writer = MetricsWriter(tmp_path / "metrics.parquet")
    with pytest.raises(SchemaError):
        writer.add(_setting(), {"auroc": value})


def test_numpy_scalars_are_accepted(tmp_path) -> None:
    path = tmp_path / "metrics.parquet"
    with MetricsWriter(path) as writer:
        writer.add(_setting(layer=np.int64(16), seed=np.int32(11)), {"auroc": np.float64(0.9)})
    validate_metrics(path)


def test_invalid_file_is_not_written(tmp_path) -> None:
    path = tmp_path / "metrics.parquet"
    writer = MetricsWriter(path)
    writer.add(_setting(estimator="not-an-estimator"), {"auroc": 0.9})
    with pytest.raises(SchemaError):
        writer.close()
    assert list(tmp_path.iterdir()) == []


def test_second_writer_appends(tmp_path) -> None:
    path = tmp_path / "metrics.parquet"
    with MetricsWriter(path) as writer:
        writer.add(_setting(seed=11), {"auroc": 0.9})
    with MetricsWriter(path) as writer:
        writer.add(_setting(seed=22), {"auroc": 0.8})
    validate_metrics(path)
    assert sorted(pd.read_parquet(path)["seed"]) == [11, 22]


def test_duplicate_setting_and_metric_is_rejected(tmp_path) -> None:
    path = tmp_path / "metrics.parquet"
    with MetricsWriter(path) as writer:
        writer.add(_setting(), {"auroc": 0.9})
    writer = MetricsWriter(path)
    writer.add(_setting(), {"auroc": 0.8})
    with pytest.raises(SchemaError):
        writer.close()
    assert pd.read_parquet(path)["value"].tolist() == [0.9]


def test_nothing_written_when_block_raises(tmp_path) -> None:
    path = tmp_path / "metrics.parquet"
    with pytest.raises(RuntimeError):
        with MetricsWriter(path) as writer:
            writer.add(_setting(), {"auroc": 0.9})
            raise RuntimeError("fit failed")
    assert not path.exists()
    with pytest.raises(RuntimeError):
        writer.close()


def test_export_csv_uses_six_significant_digits(tmp_path) -> None:
    path = tmp_path / "metrics.parquet"
    with MetricsWriter(path) as writer:
        writer.add(_setting(), {"auroc": 0.123456789})
    csv_path = tmp_path / "metrics.csv"
    export_csv(pd.read_parquet(path), csv_path)
    data = csv_path.read_bytes()
    assert b"\r\n" not in data
    assert b",0.123457," in data


@pytest.mark.parametrize(
    "changes",
    [
        {"n_train": 1001},
        {"n_target": 0},
        {"repetition": 0},
        {"label_mode": "shuffled"},
    ],
)
def test_counts_must_agree_with_n_target_and_label_mode(tmp_path, changes) -> None:
    """n_train <= n_target (or n_target = -1); repetition is -1 exactly for real labels."""
    path = tmp_path / "metrics.parquet"
    writer = MetricsWriter(path)
    writer.add(_setting(**changes), {"auroc": 0.9})
    with pytest.raises(SchemaError):
        writer.close()
    assert not path.exists()


def test_short_concept_rows_at_two_n_values_are_distinct(tmp_path) -> None:
    """A 468-row concept at n = 500 and n = 1000 trains on the same rows; n_target keeps them apart."""
    path = tmp_path / "metrics.parquet"
    with MetricsWriter(path) as writer:
        for n in (500, 1000):
            writer.add(_setting(n_train=468, n_target=n), {"auroc": 0.8})
        writer.add(_setting(n_train=468, n_target=-1), {"auroc": 0.8})
        for repetition in range(2):
            writer.add(_setting(label_mode="shuffled", repetition=repetition), {"auroc": 0.5})
    frame = pd.read_parquet(path)
    assert sorted(frame["n_target"].tolist()) == [-1, 500, 1000, 1000, 1000]
    assert str(frame["repetition"].dtype) == "int8"
