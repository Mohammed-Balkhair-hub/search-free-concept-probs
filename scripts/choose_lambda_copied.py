"""Task T17 step 1: choose the copied constant of `copylr` and write `results/derived/lambda_copied.json`.

    python scripts/choose_lambda_copied.py --canonical

Runs `cvlr` once on the source setting of `directions.copylr` (Section 3.5):
`halud`, n = 1000, `qwen1.5b`, seed 11, the swept layer of
`results/derived/layer_choice.json`, with the grid restricted to raw scaling
(the scaling `copylr` fits with). The chosen λ is written once; TA reviews the
PR, and the value is then fixed for the project. The command refuses to
overwrite an existing file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omegaconf import OmegaConf

from probepipe.baselines import CrossValidatedLogistic
from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.logging.run import start_run
from probepipe.pipeline import PipelineInputs, read_swept_layer
from probepipe.pipeline.layers import SWEPT
from probepipe.pipeline.runner import fit_direction, select_parts
from probepipe.pipeline.settings import Setting, concept_list
from probepipe.schemas.lambda_copied import validate_lambda_copied

OWNER = "MB"
TASK = "T17"
EXPERIMENT = "E3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--canonical", action="store_true", help="a run whose output is the project's constant")
    parser.add_argument("--out", default=None, help="output file (default: directions.copylr.lambda_file)")
    return parser.parse_args()


def raw_only(cfg):
    """The config with the `cvlr` grid restricted to `copylr`'s scaling."""
    scaling = str(cfg.directions.copylr.scaling)
    return OmegaConf.merge(cfg, {"directions": {"cvlr": {"scalings": [scaling]}}})


def main() -> None:
    configure_process()
    args = parse_args()
    root = repo_root()
    base = load_config(root=root)
    source = base.directions.copylr
    out = Path(args.out) if args.out else root / str(source.lambda_file)
    if out.exists():
        raise SystemExit(f"{out} exists; the copied constant is chosen once (Section 3.5)")
    model, dataset, seed = str(source.lambda_source_model), str(source.lambda_source_dataset), int(source.lambda_source_seed)
    overrides = {"model": model, "dataset": dataset, "seed": seed}
    with start_run(task_id=TASK, overrides=overrides, owner=OWNER, canonical=args.canonical, root=root) as run:
        cfg = raw_only(load_config(overrides=overrides, root=root))
        inputs = PipelineInputs(cfg, root, model, dataset, dataset)
        layer = read_swept_layer(root / str(cfg.pipeline.layer_choice_file), model)
        (concept,) = concept_list(cfg, None, dataset)
        setting = Setting(
            experiment=EXPERIMENT, task_id=TASK, model=model, dataset=dataset, concept=concept, layer=layer,
            layer_rule=SWEPT, estimator="cvlr", n_target=int(source.lambda_source_n_train), seed=seed,
        )
        fit = select_parts(inputs, setting, cfg, inputs.log, with_test=False)[str(cfg.splits.names.fit)]
        direction = fit_direction(CrossValidatedLogistic(cfg), fit, seed)
        grid = direction.details["cv_grid"]
        record = {
            "lambda": float(direction.lam),
            "scaling": str(direction.details["scaling"]),
            "dataset": dataset,
            "model": model,
            "layer": layer,
            "seed": seed,
            "n_target": setting.n_target,
            "n_train": len(fit.y),
            "cv_auroc": float(direction.details["cv_auroc"]),
            "mean_auroc_by_lambda": {repr(float(lam)): float(auroc) for lam, auroc in zip(grid["lambda"], grid["mean_auroc"])},
            "run_id": run.run_id,
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
        validate_lambda_copied(out, cfg)
        run.record_output(out)
        print(grid[["lambda", "scaling", "mean_auroc", "convergence_warnings", "chosen"]].to_string(index=False))
        print(f"lambda_copied = {record['lambda']} (raw scaling, CV AUROC {record['cv_auroc']:.4f}, "
              f"{record['n_train']} fit rows, layer {layer})")
        print(f"wrote {out.relative_to(root).as_posix() if out.is_relative_to(root) else out}")
        print(f"run_id {run.run_id}")


if __name__ == "__main__":
    main()
