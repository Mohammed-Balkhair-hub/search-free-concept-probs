"""The S0–S5 pipeline runner, probe files and the restartable batch driver (Task T09).

    from probepipe.pipeline import Plan, PipelineInputs, run_plan

    plan = Plan.from_config(cfg, "T09_dev")
    inputs = PipelineInputs(cfg, root, plan.model, plan.dataset, plan.cache)
    run_plan(inputs, plan, plan.settings(cfg, inputs.n_blocks, swept_layer), cfg,
             run_id=run_id, git_commit=commit, root=root)

`run_setting` runs one setting; `load_probe` reloads a probe file. The entry
point is `scripts/run_pipeline.py`.
"""

from probepipe.pipeline.driver import DriverSummary, RunPaths, complete_keys, run_plan
from probepipe.pipeline.inputs import InputError, PipelineInputs
from probepipe.pipeline.layers import (
    LayerChoice,
    LayerError,
    read_swept_layer,
    resolve_layer,
    select_swept_layer,
    sweep_layers,
    write_layer_choice,
)
from probepipe.pipeline.probe import Probe, load_probe, probe_path, probe_stem, save_probe
from probepipe.pipeline.runner import LayoutEntry, SettingOutput, metric_layout, run_setting
from probepipe.pipeline.settings import GATE_KEY, SETTING_KEY, Plan, PlanError, Setting, ThresholdSpec

__all__ = [
    "GATE_KEY",
    "SETTING_KEY",
    "DriverSummary",
    "InputError",
    "LayerChoice",
    "LayerError",
    "LayoutEntry",
    "PipelineInputs",
    "Plan",
    "PlanError",
    "Probe",
    "RunPaths",
    "Setting",
    "SettingOutput",
    "ThresholdSpec",
    "complete_keys",
    "load_probe",
    "metric_layout",
    "probe_path",
    "probe_stem",
    "read_swept_layer",
    "resolve_layer",
    "run_plan",
    "run_setting",
    "save_probe",
    "select_swept_layer",
    "sweep_layers",
    "write_layer_choice",
]
