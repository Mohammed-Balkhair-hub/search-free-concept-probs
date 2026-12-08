"""Compare a rerun with the frozen results file `results/canonical/results_v1.csv`.

    python scripts/run_pipeline.py --plan E3_tqa          # prints its run ID
    python scripts/compare_to_frozen.py --run <run_id>

Each row of `results/runs/<run_id>/metrics.parquet` is matched to the frozen row of the same
setting (experiment, model, dataset, concept, layer, estimator, n, seed, split, metric, ...).
The run ID and the git commit are not part of the match, so a rerun on another machine can be
compared. Timing rows (`fit_seconds`) depend on the machine and are not compared.

Prints the largest absolute difference per metric. Exit status 1 if a row of the run has no
frozen partner or a value differs by more than `--tolerance` (the frozen file keeps six decimals).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from probepipe.config.loader import load_config  # noqa: E402
from probepipe.pipeline import RunPaths  # noqa: E402

KEY = [
    "experiment", "model", "dataset", "concept", "layer", "layer_rule", "estimator", "n_target",
    "threshold_rule", "threshold_split", "objective", "label_mode", "repetition", "fit_dataset",
    "seed", "eval_split", "metric",
]
SCOPE = ["experiment", "model", "dataset"]
TIMING = {"fit_seconds"}
VALUE = "value"


def as_text(frame: pd.DataFrame) -> pd.DataFrame:
    """The key columns as text, so a missing value matches a missing value."""
    return frame.assign(**{column: frame[column].astype(str) for column in KEY})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run ID of the rerun (a folder of results/runs)")
    parser.add_argument("--tolerance", type=float, default=1e-5, help="largest allowed absolute difference")
    args = parser.parse_args()
    cfg = load_config(root=ROOT)
    frozen_meta = json.loads((ROOT / "results" / "canonical" / "FROZEN.json").read_text(encoding="utf-8"))
    run = as_text(pd.read_parquet(RunPaths.of(ROOT, args.run, cfg).metrics))
    run = run[~run["metric"].isin(TIMING)]
    frozen = as_text(pd.read_csv(ROOT / frozen_meta["results_file"], low_memory=False))
    scope = run[SCOPE].drop_duplicates()
    frozen = frozen.merge(scope, on=SCOPE)
    merged = run.merge(frozen, on=KEY, how="left", suffixes=("", "_frozen"), validate="one_to_one", indicator=True)
    missing = merged[merged["_merge"] != "both"]
    matched = merged[merged["_merge"] == "both"]
    difference = (matched[VALUE] - matched[f"{VALUE}_frozen"]).abs()
    both_missing = matched[VALUE].isna() & matched[f"{VALUE}_frozen"].isna()
    difference = difference.mask(both_missing, 0.0).fillna(float("inf"))
    print(f"run {args.run}: {len(run)} rows compared, {len(missing)} without a frozen partner")
    print("largest absolute difference per metric:")
    print(difference.groupby(matched["metric"]).max().sort_values(ascending=False).to_string())
    worst = float(difference.max()) if len(difference) else 0.0
    if len(missing) or worst > args.tolerance:
        raise SystemExit(f"FAIL: {len(missing)} unmatched rows, largest difference {worst:.3g} (tolerance {args.tolerance:g})")
    print(f"PASS: every value within {args.tolerance:g} of the frozen file")


if __name__ == "__main__":
    main()
