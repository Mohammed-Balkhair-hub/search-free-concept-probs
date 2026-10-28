"""Task T11 acceptance tests (a), (b) and (d): re-derive `layer_choice.json` from the metrics files.

    python scripts/check_layer_choice.py
    python scripts/check_layer_choice.py --file results/derived/layer_choice.json

For every model in the file, this reads the `experiment = S1` rows of the
entry's run and applies Section 3.9 again with its own code (plain
dictionaries; it does not call `probepipe.pipeline.layers`). It checks that
no S1 row was evaluated on `test` (a), that the file validates and every
layer lies in 1 … L (b), and that the same layer, variant, near-tie flag and
per-layer means come out (d). Exit status 1 on any difference.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.schemas import SchemaError, validate_layer_choice

TOLERANCE = 1e-9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=None, help="layer-choice file (default: pipeline.layer_choice_file)")
    return parser.parse_args()


def rederive(rows: pd.DataFrame, cfg) -> dict:
    """Section 3.9 from S1 AUROC rows, written independently of `select_swept_layer`."""
    sums: dict[tuple[int, str], float] = defaultdict(float)
    counts: dict[tuple[int, str], int] = defaultdict(int)
    for layer, estimator, value in zip(rows["layer"], rows["estimator"], rows["value"]):
        sums[(int(layer), str(estimator))] += float(value)
        counts[(int(layer), str(estimator))] += 1
    means = {key: sums[key] / counts[key] for key in sums}
    choice = [str(name) for name in cfg.layers.choice_estimators]
    layers = sorted({layer for layer, _ in means})
    combined = {layer: sum(means[(layer, name)] for name in choice) / len(choice) for layer in layers}
    best = max(combined.values())
    within = [layer for layer in layers if combined[layer] >= best - float(cfg.layers.near_tie_margin)]
    layer = min(within)
    scores = {name: means[(layer, name)] for name in choice}
    top = max(scores.values())
    favoured = str(cfg.layers.tie_favours)
    variant = favoured if scores[favoured] == top else max(scores, key=scores.get)
    return {
        "layer": layer,
        "variant": variant,
        "near_tie": len(within) > 1,
        "means": means,
        "combined": combined,
        "cell_rows": sorted(set(counts.values())),
    }


def check_model(model: str, entry: dict, root: Path, cfg) -> list[str]:
    path = root / str(cfg.pipeline.results_dir) / entry["run_id"] / str(cfg.pipeline.metrics_file)
    metrics = pd.read_parquet(path)
    s1 = metrics[(metrics["experiment"] == "S1") & (metrics["model"] == model)]
    problems = []
    if (s1["eval_split"] == str(cfg.splits.names.test)).any():
        problems.append("an S1 row was evaluated on the test split")
    rows = s1[
        (s1["metric"] == "auroc")
        & (s1["layer_rule"] == "sweep")
        & (s1["label_mode"] == str(cfg.pipeline.real_labels))
        & (s1["eval_split"] == str(cfg.layers.selection_split))
    ]
    if rows.empty:
        return problems + [f"run {entry['run_id']} has no S1 AUROC rows"]
    again = rederive(rows, cfg)
    expected_cell = len(entry["held_out_concepts"]) * len(entry["seeds"])
    if again["cell_rows"] != [expected_cell]:
        problems.append(f"cells hold {again['cell_rows']} rows, expected {expected_cell} (concepts x seeds)")
    if sorted(rows["concept"].unique()) != sorted(entry["held_out_concepts"]):
        problems.append("the run's concepts differ from held_out_concepts")
    if again["layer"] != entry["layer"]:
        problems.append(f"layer {entry['layer']} in the file, {again['layer']} re-derived")
    if again["variant"] != entry["closed_form_variant"]:
        problems.append(f"variant {entry['closed_form_variant']} in the file, {again['variant']} re-derived")
    if again["near_tie"] != entry["near_tie"]:
        problems.append(f"near_tie {entry['near_tie']} in the file, {again['near_tie']} re-derived")
    for (layer, estimator), value in again["means"].items():
        stored = entry["mean_auroc_by_layer"][str(layer)][estimator]
        if not math.isclose(stored, value, abs_tol=TOLERANCE):
            problems.append(f"layer {layer} {estimator}: {stored} in the file, {value} re-derived")
    for layer, value in again["combined"].items():
        if not math.isclose(entry["mean_auroc_by_layer"][str(layer)]["choice_mean"], value, abs_tol=TOLERANCE):
            problems.append(f"layer {layer} choice_mean differs")
    return problems


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    path = Path(args.file) if args.file else root / str(cfg.pipeline.layer_choice_file)
    failed = False
    try:
        validate_layer_choice(path, cfg)
        print(f"{path.name}: validates")
    except SchemaError as error:
        print(f"{path.name}: FAIL schema: {error}")
        failed = True
    record = json.loads(path.read_text(encoding="utf-8"))
    for model, entry in sorted(record.items()):
        problems = check_model(model, entry, root, cfg)
        if problems:
            failed = True
            for problem in problems:
                print(f"{model}: FAIL {problem}")
        else:
            print(f"{model}: PASS layer {entry['layer']} of {entry['n_blocks']}, variant {entry['closed_form_variant']}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
