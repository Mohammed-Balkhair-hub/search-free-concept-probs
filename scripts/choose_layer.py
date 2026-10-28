"""Task T11 step 3: apply Section 3.9 to layer-sweep runs and write `results/derived/layer_choice.json`.

    python scripts/run_pipeline.py --plan S1_qwen1.5b         # the sweep, prints its run ID
    python scripts/run_pipeline.py --plan S1_qwen0.5b
    python scripts/choose_layer.py --run <run_id> --run <run_id>
    python scripts/check_layer_choice.py                      # acceptance test (d)

Each run's `experiment = S1` rows give one model's entry: the swept layer, the
closed-form variant, the near-tie flag and the full per-layer table. Entries of
models not named here are kept, so T20 can add `qwen7b` and `llama8b` later.
The file is validated against Section 2.4.8 before the command returns.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.pipeline import RunPaths, select_swept_layer, write_layer_choice
from probepipe.pipeline.settings import S1
from probepipe.schemas import validate_layer_choice


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="run ID of a layer sweep (repeat per model)")
    parser.add_argument("--out", default=None, help="output file (default: pipeline.layer_choice_file)")
    return parser.parse_args()


def sweep_rows(root: Path, run_id: str, cfg) -> pd.DataFrame:
    """The S1 rows of one run; the run must cover exactly one model."""
    metrics = pd.read_parquet(RunPaths.of(root, run_id, cfg).metrics)
    rows = metrics[metrics["experiment"] == S1]
    models = sorted(rows["model"].unique())
    if len(models) != 1:
        raise SystemExit(f"run {run_id} holds S1 rows for {models}; one model per sweep run")
    return rows


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    out = Path(args.out) if args.out else root / str(cfg.pipeline.layer_choice_file)
    entries = {}
    for run_id in args.run:
        rows = sweep_rows(root, run_id, cfg)
        model = str(rows["model"].iloc[0])
        choice = select_swept_layer(rows, model, cfg)
        concepts = sorted(str(name) for name in rows["concept"].unique())
        seeds = sorted(int(seed) for seed in rows["seed"].unique())
        entries[model] = choice.to_json(concepts, run_id, seeds, int(cfg.models[model].blocks))
        print(f"{model} (run {run_id}): mean thr AUROC over {len(concepts)} concepts x {len(seeds)} seeds")
        print(choice.table.round(4).to_string())
        print(
            f"{model}: swept layer {choice.layer} of {cfg.models[model].blocks}; "
            f"closed-form variant {choice.closed_form_variant}; near tie {choice.near_tie}"
        )
    write_layer_choice(out, entries, merge=True)
    validate_layer_choice(out, cfg)
    print(f"wrote {out.relative_to(root).as_posix() if out.is_relative_to(root) else out}")


if __name__ == "__main__":
    main()
