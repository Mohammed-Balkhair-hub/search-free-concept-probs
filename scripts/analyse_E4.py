"""Task T21 analysis of E4: does E1 hold across model size (`qwen0.5b`, `qwen1.5b`, `qwen7b`)?

    python scripts/run_pipeline.py --plan E4_qwen0.5b --canonical
    python scripts/run_pipeline.py --plan E4_qwen7b --canonical
    python scripts/analyse_E4.py --run <qwen0.5b run> --run <qwen7b run>

The `qwen1.5b` rows are E1's: the run named in `experiment_plans.E2.source_run`
(T14), referenced, not recomputed. Each model's numbers use T14's own functions
(`scripts/analyse_E1.py`): the per-cell table, η² with concept as a blocking
factor, the gap and the two Holm families. Across models:

- **Match rule (Section 3.8).** The model's closed-form variant
  (`layer_choice.json`) against `cvlr` at the swept layer, n = 1,000: Wilcoxon
  over the 40 concepts, one Holm family over the three models, `classify_match`.
- **Copied-layer loss.** Swept − copied AUROC per estimator and model (the
  layer family of each model).

Writes `results/derived/E4_tables.md` and `report/figures/draft/fig_E4_scale.pdf`
(and `.png`). Fails (exit 1) when acceptance test (a), (b) or (c) fails, or when
a model's run breaks one of T14's checks.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import analyse_E1 as e1
from probepipe.config.loader import load_config, repo_root
from probepipe.pipeline import Plan, RunPaths
from probepipe.stats import classify_match, compare, eta_squared, family

MODELS = ("qwen0.5b", "qwen1.5b", "qwen7b")
PLANS = {"qwen0.5b": "E4_qwen0.5b", "qwen1.5b": "E1", "qwen7b": "E4_qwen7b"}
BASELINE = "cvlr"
TABLES = "results/derived/E4_tables.md"
FIGURE = "report/figures/draft/fig_E4_scale.pdf"
PANEL_INCHES = (4.6, 3.6)
ETA_TERMS = ("layer_rule", "estimator", "layer_rule:estimator", "concept", "residual")
ETA_COLORS = {"layer_rule": "#9467bd", "estimator": "#d62728", "layer_rule:estimator": "#ff7f0e",
              "concept": "#7f7f7f", "residual": "#c7c7c7"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="run ID of an E4 run (one per model)")
    return parser.parse_args()


def load_runs(root: Path, run_ids: list[str], cfg) -> dict[str, tuple[str, pd.DataFrame]]:
    """{model: (run_id, rows)}: the two E4 runs plus E1's run for `qwen1.5b`."""
    runs = {}
    for run_id in run_ids:
        metrics = pd.read_parquet(RunPaths.of(root, run_id, cfg).metrics)
        metrics = metrics[metrics["experiment"] == "E4"]
        models = sorted(metrics["model"].unique())
        if len(models) != 1 or models[0] in runs:
            raise SystemExit(f"run {run_id} holds E4 rows for {models}; one run per model")
        runs[models[0]] = (run_id, metrics)
    source = str(cfg.experiment_plans.E2.source_run)
    metrics = pd.read_parquet(RunPaths.of(root, source, cfg).metrics)
    runs["qwen1.5b"] = (source, metrics[metrics["experiment"] == "E1"])
    if sorted(runs) != sorted(MODELS):
        raise SystemExit(f"E4 needs one run for each of {[m for m in MODELS if m != 'qwen1.5b']}, got {sorted(runs)}")
    return runs


def check_layers(model: str, metrics: pd.DataFrame, plan: Plan, record: dict, cfg) -> list[str]:
    """(c): the swept layer equals `layer_choice.json`, the copied one round(0.57 L)."""
    layers = metrics.groupby("layer_rule")["layer"].unique()
    copied, swept = plan.layer_rules
    n_blocks = int(cfg.models[model].blocks)
    expected = {swept: int(record[model]["layer"]), copied: int(math.floor(float(cfg.layers.copied_layer_fraction) * n_blocks + 0.5))}
    return [f"(c) {model}: {rule} layer {sorted(int(v) for v in layers[rule])}, expected {layer}"
            for rule, layer in expected.items() if [int(v) for v in layers[rule]] != [layer]]


def check_repetitions(model: str, metrics: pd.DataFrame, plan: Plan, cfg) -> list[str]:
    """Shuffled refits per real setting equal the plan's `shuffle_repetitions`."""
    shuffled = metrics[(metrics["label_mode"] == str(cfg.pipeline.shuffled_labels)) & (metrics["metric"] == "auroc")]
    counts = shuffled.groupby(["concept", "layer_rule", "estimator", "seed"])["repetition"].nunique()
    if len(counts) != 960 or set(counts) != {plan.repetitions}:
        return [f"(b) {model}: shuffled repetitions {sorted(set(counts))} over {len(counts)} settings, expected {plan.repetitions}"]
    return []


def match_family(runs, record, cfg) -> pd.DataFrame:
    """Closed-form variant − `cvlr` at the swept layer, per model; one Holm family; Section 3.8 class."""
    test, real = str(cfg.splits.names.test), str(cfg.pipeline.real_labels)
    results, variants = {}, {}
    for model in MODELS:
        variant = str(record[model]["closed_form_variant"])
        variants[model] = variant
        base = {"eval_split": test, "label_mode": real, "layer_rule": "swept"}
        results[f"{model}: {variant} - {BASELINE}"] = compare(
            runs[model][1], "auroc", {**base, "estimator": variant}, {**base, "estimator": BASELINE}, cfg,
        )
    table = family(results, cfg)
    table.insert(0, "model", list(MODELS))
    table["class"] = [classify_match(row.mean_diff, row.p_holm, cfg) for row in table.itertuples()]
    return table


def plot(path: Path, eta: pd.DataFrame, cells: pd.DataFrame) -> None:
    width, height = PANEL_INCHES
    figure, (left, right) = plt.subplots(1, 2, figsize=(2 * width, height))
    bottom = pd.Series(0.0, index=eta.index)
    for term in ETA_TERMS:
        left.bar(eta.index, eta[term], bottom=bottom, color=ETA_COLORS[term], label=term)
        bottom = bottom + eta[term]
    left.set_ylabel("η² of seed-averaged test AUROC")
    left.set_ylim(0, 1)
    left.legend(fontsize="small", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    left.set_title("variance share per model", fontsize="medium")
    swept = cells[cells["layer_rule"] == "swept"]
    positions = {model: index for index, model in enumerate(MODELS)}
    offset = 1 / (swept["estimator"].nunique() + 1)
    for index, (estimator, rows) in enumerate(swept.groupby("estimator", sort=False)):
        rows = rows.set_index("model").loc[list(MODELS)]
        x = [positions[model] + (index + 1) * offset - 0.5 for model in MODELS]
        errors = [rows["auroc"] - rows["auroc_low"], rows["auroc_high"] - rows["auroc"]]
        right.errorbar(x, rows["auroc"], yerr=errors, fmt="o", color=e1.COLORS[estimator], label=estimator, capsize=3)
    right.set_xticks(range(len(MODELS)), [f"{m} (L{int(swept[swept['model'] == m]['layer'].iloc[0])})" for m in MODELS])
    right.set_ylabel("concept-mean test AUROC, swept layer")
    right.grid(alpha=0.3, axis="y")
    right.legend(fontsize="small", loc="lower right")
    right.set_title("AUROC per estimator (95% CI over 40 concepts)", fontsize="medium")
    figure.suptitle("E4: E1 across Qwen2.5 sizes (mwe, n = 1,000, 3 seeds)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    figure.savefig(path.with_suffix(".png"), dpi=150)


def gate_table(rows: list[dict]) -> pd.DataFrame:
    """Rejected concepts per model and (layer rule, estimator), zeros filled, in a fixed column order."""
    frame = pd.DataFrame.from_records(rows)
    cells = [f"{rule}/{est}" for rule in ("copied", "swept") for est in ("mm", "lw", "oas", "cvlr")]
    frame = frame.reindex(columns=["model", "rejected_concepts", *cells])
    frame[cells] = frame[cells].fillna(0).astype(int)
    return frame


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    record = json.loads((root / str(cfg.pipeline.layer_choice_file)).read_text(encoding="utf-8"))
    runs = load_runs(root, args.run, cfg)
    test, real = str(cfg.splits.names.test), str(cfg.pipeline.real_labels)
    problems, cells, eta_rows, gaps, layer_rows, gate_rows, leak_rows = [], [], {}, [], [], [], []
    for model in MODELS:
        run_id, metrics = runs[model]
        plan = Plan.from_config(cfg, PLANS[model])
        problems += [f"{model}: {p}" for p in e1.check_settings(metrics, plan, cfg)]
        leak_problems, leak = e1.check_leaks(metrics, cfg)
        problems += [f"{model}: {p}" for p in leak_problems]
        problems += check_layers(model, metrics, plan, record, cfg) + check_repetitions(model, metrics, plan, cfg)
        eta = eta_squared(metrics, "auroc", where={"eval_split": test, "label_mode": real})
        if not math.isclose(sum(eta.values()), 1, abs_tol=e1.ETA_TOLERANCE):
            problems.append(f"{model}: eta^2 sums to {sum(eta.values())}")
        eta_rows[model] = eta
        table = e1.cell_table(metrics, plan, cfg)
        cells.append(table.assign(model=model))
        gaps.append({"model": model, **e1.gap(table, plan)})
        _, layer_family = e1.comparisons(metrics, plan, cfg)
        layer_rows.append(layer_family.assign(model=model))
        gates = e1.gate_summary(RunPaths.of(root, run_id, cfg).gate, cfg)
        rejected = gates["rejected_rows"]
        rule_of = dict(zip(table["layer"], table["layer_rule"]))
        by_estimator = rejected.groupby(["layer", "estimator"])["concept"].nunique() if not rejected.empty else pd.Series(dtype=int)
        gate_rows.append({"model": model, "rejected_concepts": len(gates["rejected_concepts"]),
                          **{f"{rule_of[layer]}/{est}": int(n) for (layer, est), n in by_estimator.items()}})
        leak_rows.append({"model": model, "repetitions": plan.repetitions, **leak.to_dict()})
    cells = pd.concat(cells, ignore_index=True)
    eta = pd.DataFrame.from_dict(eta_rows, orient="index").reindex(columns=list(ETA_TERMS))
    match = match_family(runs, record, cfg)
    layers = pd.concat(layer_rows, ignore_index=True)

    digits = int(cfg.statistics.table_significant_digits) + 1
    run_list = ", ".join(f"`{runs[m][0]}` ({m})" for m in MODELS)
    auroc = cells.pivot_table(index=["model", "layer_rule", "layer"], columns="estimator", values="auroc").reset_index()
    auroc = auroc.set_index("model").loc[list(MODELS)].reset_index()
    lines = [
        "# E4 numbers", "",
        "Generated by `scripts/analyse_E4.py`; do not edit by hand.", "",
        f"Runs: {run_list}. The `qwen1.5b` rows are E1's (T14), not recomputed.", "",
        "## Concept-mean test AUROC per cell", "",
        e1.markdown(auroc[["model", "layer_rule", "layer", "mm", "lw", "oas", "cvlr"]], digits), "",
        "## Cells with CIs, selectivity and shuffled AUROC", "",
        e1.markdown(cells[["model", "layer_rule", "layer", "estimator", "auroc", "auroc_low", "auroc_high",
                           "auroc_seed_sd", "auroc_shuffled", "selectivity"]], digits), "",
        "## eta^2 of seed-averaged test AUROC (concept as a blocking factor)", "",
        e1.markdown(eta.reset_index(names="model"), digits + 1), "",
        "## Gap `mm` (copied) → `cvlr` (swept) and the fraction closed by one factor alone", "",
        e1.markdown(pd.DataFrame.from_records(gaps)[["model", "gap", "estimator_only", "layer_only",
                                                     "estimator_fraction", "layer_fraction"]], digits), "",
        "## Closed-form variant − `cvlr` at the swept layer (Wilcoxon over concepts, one Holm family over models, Section 3.8)", "",
        e1.markdown(match[["model", "comparison", "n", "mean_diff", "median_diff", "ci_low", "ci_high",
                           "seed_sd_diff", "p_holm", "class"]], digits), "",
        "## Swept − copied layer, per estimator and model (one Holm family per model)", "",
        e1.markdown(layers[["model", "comparison", "n", "mean_diff", "median_diff", "ci_low", "ci_high",
                            "p_holm", "reject"]], digits), "",
        "## Gates at the canonical cut-offs: concepts rejected, per cell", "",
        e1.markdown(gate_table(gate_rows)), "",
        "## Shuffled-label AUROC (all repetitions)", "",
        e1.markdown(pd.DataFrame.from_records(leak_rows), digits + 1), "",
    ]
    out = root / TABLES
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    plot(root / FIGURE, eta, cells)
    sys.stdout.reconfigure(encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"wrote {TABLES}\nwrote {FIGURE}")
    if problems:
        print("ACCEPTANCE FAIL:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("acceptance tests (a), (b), (c): PASS")


if __name__ == "__main__":
    main()
