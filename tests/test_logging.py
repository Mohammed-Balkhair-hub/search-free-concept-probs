"""A dummy run writes the log, the config snapshot, and the MLflow tags."""

from __future__ import annotations

import mlflow
import pytest
from omegaconf import OmegaConf

from probepipe.logging.run import DirtyTreeError, start_run
from probepipe.schemas import validate_config_snapshot


def test_dummy_run_writes_log_config_and_tags(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("probepipe.logging.run.working_tree_dirty", lambda root: False)
    tracking = tmp_path / "mlruns"
    with start_run(
        task_id="T01",
        experiment="E1",
        overrides={"run_id": "t01-dummy"},
        canonical=True,
        log_root=tmp_path / "logs",
        tracking_uri=tracking,
    ) as run:
        assert run.run_id == "t01-dummy"
    log_path = run.log_dir / "run.log"
    snapshot = run.log_dir / "config.yaml"
    assert log_path.is_file()
    assert snapshot.is_file()
    assert "run_id t01-dummy" in log_path.read_text(encoding="utf-8")
    validate_config_snapshot(snapshot)
    mlflow.set_tracking_uri(tracking)
    tags = mlflow.get_run(run.mlflow_run_id).data.tags
    assert tags["task_id"] == "T01"
    assert tags["owner"] == "MB"
    assert tags["canonical"] == "true"
    assert tags["git_commit"]


def test_canonical_run_refuses_a_dirty_tree(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("probepipe.logging.run.working_tree_dirty", lambda root: True)
    with pytest.raises(DirtyTreeError):
        with start_run(
            task_id="T01",
            canonical=True,
            overrides={"run_id": "t01-dirty"},
            log_root=tmp_path / "logs",
            tracking_uri=tmp_path / "mlruns",
        ):
            pass


def test_snapshot_records_the_task_that_ran(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("probepipe.logging.run.working_tree_dirty", lambda root: False)
    tracking = tmp_path / "mlruns"
    with start_run(
        task_id="T04",
        overrides={"run_id": "t04-task-id"},
        log_root=tmp_path / "logs",
        tracking_uri=tracking,
    ) as run:
        pass
    snapshot = OmegaConf.load(run.log_dir / "config.yaml")
    assert snapshot.task_id == "T04"
    validate_config_snapshot(run.log_dir / "config.yaml")
    mlflow.set_tracking_uri(tracking)
    assert mlflow.get_run(run.mlflow_run_id).data.params["task_id"] == "T04"
