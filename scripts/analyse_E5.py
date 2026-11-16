"""Task T20 analysis of E5: does the best layer move more with the dataset or with the model?

    python scripts/run_pipeline.py --plan S1_qwen7b --canonical     # step 1, model axis
    python scripts/run_pipeline.py --plan S1_llama8b --canonical
    python scripts/choose_layer.py --run <qwen7b S1 run> --run <llama8b S1 run>
    python scripts/run_pipeline.py --plan E5_mwe --canonical        # step 2, dataset axis
    python scripts/run_pipeline.py --plan E5_tqa --canonical
    python scripts/run_pipeline.py --plan E5_halud --canonical
    python scripts/analyse_E5.py --run <mwe run> --run <tqa run> --run <halud run>

Two axes, both scored on the `thr` split (the test split is never read):

- **Dataset axis** (`qwen1.5b`): the E5 sweeps of `mwe` (40 result concepts),
  `tqa` and `halud`, plus T11's held-out `mwe` sweep, read from its own run.
- **Model axis** (`mwe`, the 6 held-out concepts): the S1 sweep of every model
  in `results/derived/layer_choice.json`, read from the run the file names.

The score of a layer is the Section 3.9 value: the mean of the `choice_estimators`
(`lw`, `oas`) thr AUROC. The best layer of a curve is chosen by the Section 3.9
rule (lowest layer within `near_tie_margin` of the maximum); the plain argmax is
reported next to it. A loss is the score at the best layer minus the score at
another layer (middle = round(L/2); copied = round(0.57 L); and, for the dataset
axis, the model's swept layer from `layer_choice.json`). Its band is a 95%
bootstrap CI over concepts, or ± SD over seeds for a one-concept dataset. The
best layer is chosen on the same split it is scored on, so the losses are upper
bounds of what an oracle layer choice would gain.

Writes `results/derived/E5_tables.md` and `report/figures/draft/fig_E5_layers.pdf`
(and `.png`). Fails (exit 1) when acceptance test (a), (b) or (c) fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.pipeline import Plan, RunPaths
from probepipe.pipeline.layers import SWEEP, middle_layer, sweep_layers
from probepipe.splits import copied_layer
from probepipe.stats import bootstrap_mean_ci, seed_spread

DATASETS = ("mwe", "tqa", "halud")
EXPERIMENT = "E5"
HELD_OUT = "mwe (held-out 6)"
TABLES = "results/derived/E5_tables.md"
FIGURE = "report/figures/draft/fig_E5_layers.pdf"
PANEL_INCHES = (5.0, 3.6)
DATASET_COLORS = {"mwe": "#1f77b4", HELD_OUT: "#9ecae1", "tqa": "#d62728", "halud": "#2ca02c"}
MODEL_COLORS = {"qwen0.5b": "#c6dbef", "qwen1.5b": "#6baed6", "qwen7b": "#08519c", "llama8b": "#ff7f0e"}
MODEL_ORDER = ("qwen0.5b", "qwen1.5b", "qwen7b", "llama8b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="run ID of an E5 run (one per dataset)")
    return parser.parse_args()


def read_metrics(root: Path, run_id: str, cfg) -> pd.DataFrame:
    return pd.read_parquet(RunPaths.of(root, run_id, cfg).metrics).assign(run_id=run_id)


def load_dataset_runs(root: Path, run_ids: list[str], cfg) -> dict[str, pd.DataFrame]:
    """The E5 rows of each run, keyed by dataset; one run per dataset."""
    frames = {}
    for run_id in run_ids:
        metrics = read_metrics(root, run_id, cfg)
        metrics = metrics[metrics["experiment"] == EXPERIMENT]
        datasets = sorted(metrics["dataset"].unique())
        if len(datasets) != 1 or datasets[0] in frames:
            raise SystemExit(f"run {run_id} holds E5 rows for {datasets}; one run per dataset")
        frames[datasets[0]] = metrics
    if sorted(frames) != sorted(DATASETS):
        raise SystemExit(f"E5 needs one run for each of {DATASETS}, got {sorted(frames)}")
    return frames


def load_model_runs(root: Path, record: dict, cfg) -> dict[str, pd.DataFrame]:
    """The S1 rows of the run each `layer_choice.json` entry names (reused, not recomputed)."""
    frames = {}
    for model in MODEL_ORDER:
        if model not in record:
            raise SystemExit(f"layer_choice.json has no entry for {model}; run its S1 sweep first")
        metrics = read_metrics(root, record[model]["run_id"], cfg)
        frames[model] = metrics[(metrics["experiment"] == "S1") & (metrics["model"] == model)]
    return frames


def auroc_rows(frame: pd.DataFrame, cfg) -> pd.DataFrame:
    return frame[
        (frame["metric"] == "auroc")
        & (frame["label_mode"] == str(cfg.pipeline.real_labels))
        & (frame["layer_rule"] == SWEEP)
    ]


def check_split(frames: dict[str, pd.DataFrame], cfg) -> list[str]:
    """(a): no row of any run used was evaluated on the test split."""
    test = str(cfg.splits.names.test)
    return [f"(a) {name}: {int((frame['eval_split'] == test).sum())} rows on test"
            for name, frame in frames.items() if (frame["eval_split"] == test).any()]


def check_layers(name: str, frame: pd.DataFrame, n_blocks: int, cfg) -> list[str]:
    """(b): every layer of the sweep present, each (layer, estimator) cell with the same row count."""
    rows = auroc_rows(frame, cfg)
    expected = set(sweep_layers(n_blocks, cfg))
    present = set(int(layer) for layer in rows["layer"].unique())
    problems = []
    if present != expected:
        problems.append(f"(b) {name}: layers {sorted(expected - present)} missing, {sorted(present - expected)} unexpected")
    counts = rows.groupby(["layer", "estimator"]).size()
    if counts.nunique() != 1:
        problems.append(f"(b) {name}: cells hold {sorted(set(counts.tolist()))} rows")
    estimators = set(rows["estimator"].unique())
    if estimators != {str(item) for item in cfg.layers.selection_estimators}:
        problems.append(f"(b) {name}: estimators {sorted(estimators)}")
    return problems


def check_reuse(frame: pd.DataFrame, entry: dict, cfg) -> list[str]:
    """(c): the qwen1.5b held-out rows are T11's: same run, and they reproduce the file's per-layer means."""
    problems = []
    if not str(entry["run_id"]).split("-")[2] == "T11":
        problems.append(f"(c) qwen1.5b layer choice comes from {entry['run_id']}, not a T11 run")
    table = auroc_rows(frame, cfg).pivot_table(index="layer", columns="estimator", values="value", aggfunc="mean")
    for layer, means in entry["mean_auroc_by_layer"].items():
        for estimator in cfg.layers.selection_estimators:
            if abs(float(table.loc[int(layer), str(estimator)]) - float(means[str(estimator)])) > 1e-12:
                problems.append(f"(c) qwen1.5b layer {layer} {estimator}: rows differ from layer_choice.json")
    return problems


def choice_scores(frame: pd.DataFrame, cfg) -> pd.DataFrame:
    """Section 3.9 score per (concept, seed, layer): the mean of the choice estimators' thr AUROC."""
    rows = auroc_rows(frame, cfg)
    rows = rows[rows["estimator"].isin([str(name) for name in cfg.layers.choice_estimators])]
    return rows.groupby(["concept", "seed", "layer"], as_index=False)["value"].mean()


def unit_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Rows = units (concepts, or seeds for a one-concept dataset), columns = layers."""
    unit = "concept" if scores["concept"].nunique() > 1 else "seed"
    return scores.groupby([unit, "layer"])["value"].mean().unstack("layer").sort_index(axis=1)


def best_layer(curve: pd.Series, cfg) -> tuple[int, int]:
    """(Section 3.9 layer, plain argmax) of a curve indexed by layer."""
    best = float(curve.max())
    within = curve[curve >= best - float(cfg.layers.near_tie_margin)]
    return int(within.index.min()), int(curve.idxmax())


def loss(units: pd.DataFrame, best: int, other: int, cfg) -> dict:
    """Score at `best` minus score at `other`: mean with a 95% bootstrap CI over concepts, or ± SD over seeds."""
    diff = (units[best] - units[other]).to_numpy()
    if units.index.name == "concept":
        ci = bootstrap_mean_ci(diff, cfg)
        return {"mean": ci.mean, "low": ci.ci_low, "high": ci.ci_high, "band": f"95% CI, {ci.n} concepts"}
    spread = seed_spread(diff)
    return {"mean": spread.mean, "low": spread.mean - spread.sd, "high": spread.mean + spread.sd,
            "band": f"± SD, {spread.n_seeds} seeds"}


def summarise(name: str, model: str, scores: pd.DataFrame, n_blocks: int, swept: int | None, cfg) -> dict:
    """Best layer, relative depth and the losses of the fixed rules for one curve."""
    units = unit_scores(scores)
    curve = units.mean(axis=0)
    rule, argmax = best_layer(curve, cfg)
    middle, copied = middle_layer(n_blocks), copied_layer(cfg, n_blocks)
    record = {"curve": name, "model": model, "L": n_blocks, "best_layer": rule, "argmax_layer": argmax,
              "relative_depth": rule / n_blocks, "best_auroc": float(curve[rule]),
              "middle_layer": middle, "copied_layer": copied}
    others = {"middle": middle, "copied": copied}
    if swept is not None:
        others["model_swept"] = swept
        record["model_swept_layer"] = swept
    for label, layer in others.items():
        result = loss(units, rule, layer, cfg)
        record[f"{label}_loss"] = result["mean"]
        record[f"{label}_low"] = result["low"]
        record[f"{label}_high"] = result["high"]
        record["band"] = result["band"]
    return record


def spread(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    q1, q3 = np.percentile(v, [25, 75])
    return {"min": float(v.min()), "max": float(v.max()), "range": float(v.max() - v.min()), "iqr": float(q3 - q1)}


def concept_agreement(scores: pd.DataFrame, swept: int, cfg) -> tuple[pd.DataFrame, dict]:
    """Each MWE concept's own Section 3.9 layer against the model's swept layer, and what the swept layer costs."""
    units = unit_scores(scores)
    records = []
    for concept, row in units.iterrows():
        own, _ = best_layer(row, cfg)
        records.append({"concept": concept, "own_layer": own, "own_auroc": float(row[own]),
                        "swept_auroc": float(row[swept]), "loss": float(row[own] - row[swept])})
    table = pd.DataFrame.from_records(records)
    differ = table[table["own_layer"] != swept]
    margin = float(cfg.layers.near_tie_margin)
    ci = bootstrap_mean_ci(table["loss"].to_numpy(), cfg)
    summary = {
        "concepts": len(table),
        "equal": int((table["own_layer"] == swept).sum()),
        "within_margin": int((table["loss"] <= margin).sum()),
        "loss_all_mean": ci.mean, "loss_all_low": ci.ci_low, "loss_all_high": ci.ci_high,
        "loss_differ_mean": float(differ["loss"].mean()) if not differ.empty else 0.0,
        "loss_differ_max": float(differ["loss"].max()) if not differ.empty else 0.0,
        "own_layer_min": int(table["own_layer"].min()), "own_layer_max": int(table["own_layer"].max()),
    }
    return table, summary


def markdown(frame: pd.DataFrame, digits: int) -> str:
    def cell(value) -> str:
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)

    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def plot(path: Path, curves: dict[str, dict[str, tuple[pd.Series, int, int]]]) -> None:
    """Two panels: score vs relative depth per dataset (qwen1.5b) and per model (held-out mwe)."""
    width, height = PANEL_INCHES
    figure, axes = plt.subplots(1, 2, figsize=(2 * width, height), sharey=True)
    titles = {"dataset": "per dataset (qwen1.5b)", "model": "per model (mwe, 6 held-out concepts)"}
    colors = {"dataset": DATASET_COLORS, "model": MODEL_COLORS}
    for axis, (axis_name, by_curve) in zip(axes, curves.items()):
        for name, (curve, n_blocks, best) in by_curve.items():
            depth = curve.index.to_numpy() / n_blocks
            color = colors[axis_name][name]
            axis.plot(depth, curve.to_numpy(), color=color, label=f"{name} (L{best}/{n_blocks})")
            axis.plot(best / n_blocks, curve[best], marker="o", color=color)
        axis.axvline(0.5, color="#555555", linestyle=":", linewidth=1)
        axis.axvline(0.57, color="#555555", linestyle="--", linewidth=1)
        axis.set_xlabel("relative depth (layer / L); dotted = middle, dashed = copied 0.57")
        axis.set_title(titles[axis_name], fontsize="medium")
        axis.grid(alpha=0.3)
        axis.legend(fontsize="small", loc="lower right")
    axes[0].set_ylabel("thr AUROC, mean of lw and oas")
    figure.suptitle("E5: layer sweeps; dot = Section 3.9 best layer; 3 seeds")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    figure.savefig(path.with_suffix(".png"), dpi=150)


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    record = json.loads((root / str(cfg.pipeline.layer_choice_file)).read_text(encoding="utf-8"))
    datasets = load_dataset_runs(root, args.run, cfg)
    models = load_model_runs(root, record, cfg)
    main_model = Plan.from_config(cfg, "E5_mwe").model
    swept = int(record[main_model]["layer"])
    blocks = {model: int(cfg.models[model].blocks) for model in MODEL_ORDER}

    problems = check_split({**datasets, **{f"S1 {m}": f for m, f in models.items()}}, cfg)
    for name, frame in datasets.items():
        problems += check_layers(f"E5 {name}", frame, blocks[main_model], cfg)
    for model, frame in models.items():
        problems += check_layers(f"S1 {model}", frame, blocks[model], cfg)
    problems += check_reuse(models[main_model], record[main_model], cfg)
    for name, frame in datasets.items():
        if sorted(frame["concept"].unique()) != sorted(Plan.from_config(cfg, f"E5_{name}").concepts):
            problems.append(f"(b) E5 {name}: concepts differ from the plan")

    curves = {"dataset": {}, "model": {}}
    dataset_records = []
    for name in ("mwe", HELD_OUT, "tqa", "halud"):
        frame = models[main_model] if name == HELD_OUT else datasets[name]
        scores = choice_scores(frame, cfg)
        summary = summarise(name, main_model, scores, blocks[main_model], swept, cfg)
        dataset_records.append(summary)
        curves["dataset"][name] = (unit_scores(scores).mean(axis=0), blocks[main_model], summary["best_layer"])
    model_records = []
    for model in MODEL_ORDER:
        scores = choice_scores(models[model], cfg)
        summary = summarise(model, model, scores, blocks[model], None, cfg)
        if summary["best_layer"] != int(record[model]["layer"]):
            problems.append(f"{model}: best layer {summary['best_layer']} differs from layer_choice.json")
        model_records.append(summary)
        curves["model"][model] = (unit_scores(scores).mean(axis=0), blocks[model], summary["best_layer"])

    dataset_table = pd.DataFrame.from_records(dataset_records)
    model_table = pd.DataFrame.from_records(model_records)
    across_datasets = spread([r["relative_depth"] for r in dataset_records if r["curve"] in DATASETS])
    across_models = spread([r["relative_depth"] for r in model_records])
    concepts, agreement = concept_agreement(choice_scores(datasets["mwe"], cfg), swept, cfg)

    digits = int(cfg.statistics.table_significant_digits) + 1
    depth_columns = ["curve", "model", "L", "best_layer", "argmax_layer", "relative_depth", "best_auroc"]
    loss_columns = ["curve", "middle_layer", "middle_loss", "middle_low", "middle_high",
                    "copied_layer", "copied_loss", "copied_low", "copied_high"]
    swept_columns = ["curve", "model_swept_layer", "model_swept_loss", "model_swept_low", "model_swept_high", "band"]
    runs = ", ".join(f"`{datasets[d]['run_id'].iloc[0]}` ({d})" for d in DATASETS)
    model_runs = ", ".join(f"`{record[m]['run_id']}` ({m})" for m in MODEL_ORDER)
    lines = [
        "# E5 numbers", "",
        "Generated by `scripts/analyse_E5.py`; do not edit by hand.", "",
        f"Dataset-axis runs: {runs}; held-out `mwe` sweep from `{record[main_model]['run_id']}`.", "",
        f"Model-axis runs (from `layer_choice.json`): {model_runs}.", "",
        "Score = mean of `lw` and `oas` AUROC on `thr`, averaged over concepts and seeds 11, 22, 33. "
        "Best layer = Section 3.9 rule (lowest layer within 0.005 of the maximum).", "",
        "## Best layer per dataset (qwen1.5b)", "",
        markdown(dataset_table[depth_columns], digits), "",
        "## Best layer per model (mwe, 6 held-out concepts)", "",
        markdown(model_table[depth_columns], digits), "",
        "## Spread of the best relative depth", "",
        markdown(pd.DataFrame.from_records([
            {"axis": "across datasets (mwe, tqa, halud)", **across_datasets},
            {"axis": "across models (qwen0.5b, qwen1.5b, qwen7b, llama8b)", **across_models},
        ]), digits), "",
        "## AUROC lost by the middle and the copied layer (best − rule), per dataset", "",
        markdown(dataset_table[loss_columns + ["band"]], digits), "",
        "## AUROC lost by the middle and the copied layer, per model", "",
        markdown(model_table[loss_columns + ["band"]], digits), "",
        f"## AUROC lost by using the model's swept layer ({swept}, from the held-out mwe sweep) on each dataset", "",
        markdown(dataset_table[swept_columns], digits), "",
        f"## Per-concept layer agreement on mwe (40 result concepts, swept layer {swept})", "",
        markdown(pd.DataFrame.from_records([agreement]), digits), "",
        markdown(concepts.sort_values(["own_layer", "concept"]), digits), "",
    ]
    out = root / TABLES
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    plot(root / FIGURE, curves)
    sys.stdout.reconfigure(encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"wrote {TABLES}\nwrote {FIGURE}")
    if problems:
        print("ACCEPTANCE FAIL:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("acceptance tests (a), (b), (c): PASS")


if __name__ == "__main__":
    main()
