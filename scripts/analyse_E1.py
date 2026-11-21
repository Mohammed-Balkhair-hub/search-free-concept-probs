"""Task T14 analysis of E1: layer rule × estimator on the 40 result concepts of `qwen1.5b/mwe`.

    python scripts/run_pipeline.py --plan E1 --canonical     # the run, prints its run ID
    python scripts/analyse_E1.py --run <run_id>

Reads only the run's result files, never a cache or a probe. Every statistic
comes from `probepipe.stats` (Section 3.8) and is computed on the `metrics.parquet`
of the run. The gate file is read once, to count the concepts a gate rejects.

Writes:
- `results/derived/E1_tables.md`: the numbers `docs/analysis/E1.md` quotes;
- `report/tables/draft/tab_E1.tex`: draft of the E1 table (8 cells; the final one is T24's);
- `report/figures/draft/fig_E1_factorial.pdf` (and `.png`): concept-mean test
  AUROC per cell with bootstrap CIs, and selectivity per cell.

Fails (exit 1) when acceptance test (a), (b) or (c) of T14 fails.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.gates.decisions import REJECT, WARN
from probepipe.pipeline import Plan, RunPaths
from probepipe.stats import compare, concept_mean_ci, eta_squared, family, format_table

PLAN = "E1"
TABLES = "results/derived/E1_tables.md"
TEX = "report/tables/draft/tab_E1.tex"  # the final table is written by make_figures.py (T24)
FIGURE = "report/figures/draft/fig_E1_factorial.pdf"
PANEL_INCHES = (4.6, 3.4)
COLORS = {"mm": "#7f7f7f", "lw": "#1f77b4", "oas": "#d62728", "cvlr": "#2ca02c"}
ETA_TOLERANCE = 1e-6
CANONICAL_SWEEP_POINT = 0
# Metrics a real-label setting writes under the target-FPR objective. `balanced_acc`
# belongs to the `balanced` objective (E2), so E1 has the other 10 of the 11 names.
OBJECTIVE_ONLY = {"balanced_acc"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run ID of the canonical E1 run")
    return parser.parse_args()


def check_settings(metrics: pd.DataFrame, plan: Plan, cfg) -> list[str]:
    """Acceptance test (a): every real-label setting has every metric, and no unexpected NaN."""
    real = metrics[metrics["label_mode"] == str(cfg.pipeline.real_labels)]
    key = ["concept", "layer_rule", "estimator", "seed"]
    expected = len(plan.concepts) * len(plan.layer_rules) * len(plan.estimators) * len(plan.seeds)
    problems = []
    settings = real.groupby(key).ngroups
    if settings != expected:
        problems.append(f"(a) {settings} real-label settings, expected {expected}")
    names = {str(name) for name in cfg.metrics.names} - OBJECTIVE_ONLY
    if set(real["metric"]) != names:
        problems.append(f"(a) metrics {sorted(set(real['metric']))}, expected {sorted(names)}")
    # The shuffled and surface metrics exist on thr only, so the expected set is per evaluation split.
    per_setting = real.groupby([*key, "eval_split"])["metric"].agg(lambda column: frozenset(column))
    for split, present in per_setting.groupby(level="eval_split"):
        expected_split = frozenset().union(*present)
        short = present[present != expected_split]
        if len(present) != expected or not short.empty:
            problems.append(f"(a) on {split}: {len(present)} settings, {len(short)} lack metrics of {sorted(expected_split)}")
    # λ is undefined for `mm` (no regularisation): its `lambda_used` is NaN by design.
    nan = real[real["value"].isna() & ~((real["metric"] == "lambda_used") & (real["estimator"] == "mm"))]
    if not nan.empty:
        problems.append(f"(a) {len(nan)} NaN values, e.g. {nan.iloc[0][key + ['metric']].tolist()}")
    return problems


def check_leaks(metrics: pd.DataFrame, cfg) -> tuple[list[str], pd.Series]:
    """Acceptance test (b): every shuffled-label AUROC lies in [leak_low, leak_high] (Section 5.3)."""
    shuffled = metrics[(metrics["label_mode"] == str(cfg.pipeline.shuffled_labels)) & (metrics["metric"] == "auroc")]
    bounds = cfg.gates.random_label
    low, high = float(bounds.leak_low), float(bounds.leak_high)
    outside = shuffled[(shuffled["value"] < low) | (shuffled["value"] > high)]
    problems = [f"(b) {len(outside)} of {len(shuffled)} shuffled AUROCs outside [{low}, {high}]"] if len(outside) else []
    return problems, shuffled["value"].describe()


def cell_table(metrics: pd.DataFrame, plan: Plan, cfg) -> pd.DataFrame:
    """Concept-mean test AUROC and thr selectivity per (layer rule, estimator), with CIs and seed spread."""
    test, thr = str(cfg.splits.names.test), str(cfg.splits.names.thr)
    real = str(cfg.pipeline.real_labels)
    records = []
    for rule, estimator in itertools.product(plan.layer_rules, plan.estimators):
        where = {"layer_rule": rule, "estimator": estimator, "label_mode": real}
        auroc = concept_mean_ci(metrics, "auroc", {**where, "eval_split": test}, cfg)
        selectivity = concept_mean_ci(metrics, "selectivity", {**where, "eval_split": thr}, cfg)
        shuffled = concept_mean_ci(metrics, "auroc_shuffled", {**where, "eval_split": thr}, cfg)
        thr_auroc = concept_mean_ci(metrics, "auroc", {**where, "eval_split": thr}, cfg)
        layer = metrics.loc[(metrics["layer_rule"] == rule), "layer"].iloc[0]
        records.append(
            {
                "layer_rule": rule, "layer": int(layer), "estimator": estimator, "n": auroc.n,
                "auroc": auroc.mean, "auroc_low": auroc.ci_low, "auroc_high": auroc.ci_high,
                "auroc_seed_sd": auroc.seeds.sd, "thr_auroc": thr_auroc.mean,
                "auroc_shuffled": shuffled.mean, "selectivity": selectivity.mean,
                "selectivity_low": selectivity.ci_low, "selectivity_high": selectivity.ci_high,
                "selectivity_seed_sd": selectivity.seeds.sd,
            }
        )
    return pd.DataFrame.from_records(records)


def comparisons(metrics: pd.DataFrame, plan: Plan, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two Holm families: 6 estimator pairs at the swept layer; swept vs copied per estimator."""
    test, real = str(cfg.splits.names.test), str(cfg.pipeline.real_labels)
    base = {"eval_split": test, "label_mode": real}
    copied, swept = plan.layer_rules
    estimators = {
        f"{a} - {b} ({swept})": compare(
            metrics, "auroc", {**base, "layer_rule": swept, "estimator": a},
            {**base, "layer_rule": swept, "estimator": b}, cfg,
        )
        for a, b in itertools.combinations(plan.estimators, 2)
    }
    layers = {
        f"{swept} - {copied} ({estimator})": compare(
            metrics, "auroc", {**base, "layer_rule": swept, "estimator": estimator},
            {**base, "layer_rule": copied, "estimator": estimator}, cfg,
        )
        for estimator in plan.estimators
    }
    return family(estimators, cfg), family(layers, cfg)


def gap(cells: pd.DataFrame, plan: Plan) -> dict[str, float]:
    """The `mm`-copied → `cvlr`-swept gap and the fractions closed by one factor alone."""
    copied, swept = plan.layer_rules
    weak, strong = plan.estimators[0], plan.estimators[-1]
    value = cells.set_index(["layer_rule", "estimator"])["auroc"]
    total = value[(swept, strong)] - value[(copied, weak)]
    estimator_only = value[(copied, strong)] - value[(copied, weak)]
    layer_only = value[(swept, weak)] - value[(copied, weak)]
    return {
        "weak": f"{weak} at the {copied} layer", "strong": f"{strong} at the {swept} layer",
        "gap": total, "estimator_only": estimator_only, "layer_only": layer_only,
        "estimator_fraction": estimator_only / total, "layer_fraction": layer_only / total,
    }


def gate_summary(path: Path, cfg) -> dict:
    """Concepts rejected (or warned) by any gate at the canonical cut-offs (sweep point 0)."""
    gates = pd.read_parquet(path)
    canonical = gates[gates["sweep_point"] == CANONICAL_SWEEP_POINT]
    by_gate = canonical.groupby(["gate", "decision"]).size().unstack(fill_value=0)
    rejected = canonical[canonical["decision"] == REJECT]
    warned = canonical[canonical["decision"] == WARN]
    return {
        "table": by_gate,
        "rejected_concepts": sorted(rejected["concept"].unique()),
        "warned_concepts": sorted(warned["concept"].unique()),
        "rejected_rows": rejected,
    }


def markdown(frame: pd.DataFrame, digits: int | None = None) -> str:
    """A pipe table of `frame`, floats rounded to `digits` decimals."""

    def cell(value) -> str:
        if isinstance(value, float) and digits is not None:
            return f"{value:.{digits}f}"
        return str(value).replace("|", r"\|")

    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def write_tables(path: Path, run_id: str, cells, eta, gap_row, est_family, layer_family, gates, leak, cfg) -> None:
    digits = int(cfg.statistics.table_significant_digits) + 1
    lines = [
        f"# E1 numbers (run `{run_id}`)", "",
        "Generated by `scripts/analyse_E1.py`; do not edit by hand.", "",
        "## Cells: concept-mean AUROC on test (95% bootstrap CI over concepts, SD over seeds) and selectivity on thr", "",
        markdown(cells, digits), "",
        "## eta^2 of seed-averaged test AUROC (concept as a blocking factor)", "",
        markdown(pd.DataFrame([eta]), digits + 2), "",
        f"Sum: {sum(eta.values()):.9f}", "",
        "## Gap", "",
        markdown(pd.DataFrame([gap_row]), digits), "",
        "## Estimator comparisons at the swept layer (one Holm family)", "",
        format_table(est_family, cfg), "",
        "## Swept against copied layer, per estimator (one Holm family)", "",
        format_table(layer_family, cfg), "",
        "## Gates at the canonical cut-offs (rows per gate and decision)", "",
        markdown(gates["table"].reset_index()), "",
        f"Concepts rejected by any gate: {len(gates['rejected_concepts'])} {gates['rejected_concepts']}", "",
        f"Concepts warned by any gate: {len(gates['warned_concepts'])} {gates['warned_concepts']}", "",
        "## Shuffled-label AUROC (all repetitions)", "",
        markdown(leak.to_frame().T, digits + 1), "",
    ]
    if not gates["rejected_rows"].empty:
        columns = ["concept", "layer", "estimator", "seed", "gate", "statistic", "cutoff"]
        lines += ["## Rejected rows", "", markdown(gates["rejected_rows"][columns], digits), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_tex(path: Path, cells: pd.DataFrame, plan: Plan, cfg) -> None:
    """Draft table: one row per estimator, AUROC [CI] and selectivity at each layer rule."""
    digits = int(cfg.statistics.table_significant_digits)
    copied, swept = plan.layer_rules
    layer = cells.groupby("layer_rule")["layer"].first()
    rows = []
    for estimator in plan.estimators:
        cells_of = cells[cells["estimator"] == estimator].set_index("layer_rule")
        parts = [f"\\texttt{{{estimator}}}"]
        for rule in (copied, swept):
            c = cells_of.loc[rule]
            parts += [f"{c.auroc:.{digits}f} [{c.auroc_low:.{digits}f}, {c.auroc_high:.{digits}f}]", f"{c.selectivity:.{digits}f}"]
        rows.append(" & ".join(parts) + r" \\")
    text = "\n".join(
        [
            "% Draft, generated by scripts/analyse_E1.py (T14). Final table: T24.",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            f" & \\multicolumn{{2}}{{c}}{{{copied} (layer {layer[copied]})}} & \\multicolumn{{2}}{{c}}{{{swept} (layer {layer[swept]})}} \\\\",
            r"Estimator & AUROC [95\% CI] & Selectivity & AUROC [95\% CI] & Selectivity \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def plot(path: Path, cells: pd.DataFrame, plan: Plan, run_id: str) -> None:
    width, height = PANEL_INCHES
    figure, axes = plt.subplots(1, len(("auroc", "selectivity")), figsize=(width * len(("auroc", "selectivity")), height))
    positions = range(len(plan.layer_rules))
    offset = 1 / (len(plan.estimators) + 1)
    for axis, value, label in zip(axes, ("auroc", "selectivity"), ("concept-mean AUROC on test", "selectivity on thr")):
        for index, estimator in enumerate(plan.estimators):
            rows = cells[cells["estimator"] == estimator].set_index("layer_rule").loc[list(plan.layer_rules)]
            x = [position + (index + 1) * offset - 0.5 for position in positions]
            errors = [rows[value] - rows[f"{value}_low"], rows[f"{value}_high"] - rows[value]]
            axis.errorbar(x, rows[value], yerr=errors, fmt="o", color=COLORS[estimator], label=estimator, capsize=3)
        layer = cells.groupby("layer_rule")["layer"].first()
        axis.set_xticks(list(positions), [f"{rule} (layer {layer[rule]})" for rule in plan.layer_rules])
        axis.set_ylabel(label)
        axis.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize="small", loc="lower right")
    figure.suptitle(f"E1: {plan.model}/{plan.dataset}, {cells['n'].iloc[0]} concepts, 95% bootstrap CI over concepts")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    figure.savefig(path.with_suffix(".png"), dpi=150)


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    plan = Plan.from_config(cfg, PLAN)
    paths = RunPaths.of(root, args.run, cfg)
    metrics = pd.read_parquet(paths.metrics)
    metrics = metrics[metrics["experiment"] == plan.experiment]
    problems = check_settings(metrics, plan, cfg)
    leak_problems, leak = check_leaks(metrics, cfg)
    problems += leak_problems
    test, real = str(cfg.splits.names.test), str(cfg.pipeline.real_labels)
    eta = eta_squared(metrics, "auroc", where={"eval_split": test, "label_mode": real})
    if not math.isclose(sum(eta.values()), 1, abs_tol=ETA_TOLERANCE):
        problems.append(f"(c) eta^2 sums to {sum(eta.values())}")
    cells = cell_table(metrics, plan, cfg)
    est_family, layer_family = comparisons(metrics, plan, cfg)
    gap_row = gap(cells, plan)
    gates = gate_summary(paths.gate, cfg)
    write_tables(root / TABLES, args.run, cells, eta, gap_row, est_family, layer_family, gates, leak, cfg)
    write_tex(root / TEX, cells, plan, cfg)
    plot(root / FIGURE, cells, plan, args.run)
    print((root / TABLES).read_text(encoding="utf-8"))
    for name in (TABLES, TEX, FIGURE):
        print(f"wrote {name}")
    if problems:
        print("ACCEPTANCE FAIL:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("acceptance tests (a), (b), (c): PASS")


if __name__ == "__main__":
    main()
