"""Task T15 analysis of E2: threshold rules and the calibration trap on `qwen1.5b/mwe`.

    python scripts/run_e2.py                     # the E2 metrics, prints its run ID
    python scripts/analyse_E2.py --run <run_id>

Reads only the E2 run's metrics file, never a cache or a probe. Every test
comes from `probepipe.stats` (Section 3.8): paired Wilcoxon over concepts, each
concept averaged over seeds, Holm within each family. The analysis is at the
swept layer (`experiment_plans.E2.analysis_layer_rule`); the copied layer is
reported as a secondary table.

Writes:
- `results/derived/E2_tables.md`: the numbers `docs/analysis/E2.md` quotes;
- `report/figures/draft/fig_E2_trap.pdf` (and `.png`): achieved FPR on test per
  estimator, θ set on thr vs fit, target line at `target_fpr`.

Fails (exit 1) when acceptance test (a), (b) or (c) of T15 fails.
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
import numpy as np
import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.experiments.e2 import E2Plan
from probepipe.pipeline import RunPaths
from probepipe.stats import compare, concept_mean_ci, family, format_table
from probepipe.stats.select import concept_values
from probepipe.thresholds import BALANCED, TARGET_FPR

TABLES = "results/derived/E2_tables.md"
FIGURE = "report/figures/draft/fig_E2_trap.pdf"
PANEL_INCHES = (4.6, 3.6)
SPLIT_COLORS = {"thr": "#1f77b4", "fit": "#d62728"}
INFLATION = "fpr_inflation"
PROBE_KEY = ["concept", "layer", "estimator", "seed"]
NEEDS_THETA = {"recall_at_target", "achieved_fpr", "balanced_acc"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run ID of the E2 run (scripts/run_e2.py)")
    return parser.parse_args()


class Context:
    """Names shared by every table: splits, rules, estimators, the layer of the analysis."""

    def __init__(self, cfg, plan: E2Plan) -> None:
        spec = cfg.experiment_plans.E2
        self.cfg = cfg
        self.plan = plan
        self.thr = str(cfg.splits.names.thr)
        self.fit = str(cfg.splits.names.fit)
        self.test = str(cfg.splits.names.test)
        self.target = float(cfg.thresholds.target_fpr)
        self.tolerance = float(spec.fpr_tolerance)
        self.material = float(spec.material_difference)
        self.trap_rules = [str(rule) for rule in spec.trap_rules]
        self.primary = str(spec.primary_rule)
        self.layer_rule = str(spec.analysis_layer_rule)
        self.estimators = list(plan.source.estimators)
        self.rules = [str(rule) for rule in spec.rules]
        self.pairs = [tuple(str(name) for name in pair) for pair in spec.strength_pairs]

    def fpr_where(self, layer_rule: str, estimator: str, rule: str, split: str) -> dict:
        return {
            "layer_rule": layer_rule, "estimator": estimator, "threshold_rule": rule,
            "threshold_split": split, "objective": TARGET_FPR, "eval_split": self.test,
        }

    def balanced_where(self, estimator: str, rule: str) -> dict:
        return {
            "layer_rule": self.layer_rule, "estimator": estimator, "threshold_rule": rule,
            "threshold_split": self.thr, "objective": BALANCED, "eval_split": self.test,
        }


def check_probes(metrics: pd.DataFrame, plan: E2Plan) -> tuple[list[str], int]:
    """Acceptance test (b): one block of rows per E1 probe, `expected_probes` of them."""
    n = metrics.groupby(PROBE_KEY).ngroups
    sizes = metrics.groupby(PROBE_KEY).size().unique()
    problems = []
    if n != plan.expected_probes:
        problems.append(f"(b) {n} probes in the metrics, expected {plan.expected_probes}")
    if len(sizes) != 1:
        problems.append(f"(b) probes have different row counts: {sorted(sizes)}")
    return problems, n


def check_nan(metrics: pd.DataFrame, ctx: Context) -> tuple[list[str], pd.DataFrame]:
    """Acceptance test (c): NaN exactly where a rule has no θ (`platt`/`iso` under `target_fpr`)."""
    undefined = metrics["threshold_rule"].isin(["platt", "iso"]) & (metrics["objective"] == TARGET_FPR)
    expected = undefined & metrics["metric"].isin(NEEDS_THETA)
    observed = metrics["value"].isna()
    problems = []
    if (observed & ~expected).any():
        problems.append(f"(c) {int((observed & ~expected).sum())} NaN values where θ is defined")
    if (expected & ~observed).any():
        problems.append(f"(c) {int((expected & ~observed).sum())} values where θ is undefined")
    table = metrics[observed].groupby(["threshold_rule", "objective", "threshold_split", "metric"]).size()
    return problems, table.rename("nan_rows").reset_index()


def fpr_table(metrics: pd.DataFrame, ctx: Context, layer_rule: str) -> pd.DataFrame:
    """Per estimator and trap rule: achieved FPR on test with θ on thr and on fit, and the inflation."""
    records = []
    for estimator, rule in itertools.product(ctx.estimators, ctx.trap_rules):
        values = {}
        for split in (ctx.thr, ctx.fit):
            where = ctx.fpr_where(layer_rule, estimator, rule, split)
            values[split] = concept_values(metrics, "achieved_fpr", where)
            values[f"{split}_ci"] = concept_mean_ci(metrics, "achieved_fpr", where, ctx.cfg)
            values[f"{split}_recall"] = concept_values(metrics, "recall_at_target", where).mean()
        thr, fit = values[ctx.thr], values[ctx.fit]
        records.append(
            {
                "estimator": estimator, "rule": rule, "n": int(thr.size),
                "median_thr": float(thr.median()), "median_fit": float(fit.median()),
                "mean_thr": float(thr.mean()), "mean_thr_low": values[f"{ctx.thr}_ci"].ci_low,
                "mean_thr_high": values[f"{ctx.thr}_ci"].ci_high,
                "mean_fit": float(fit.mean()), "mean_fit_low": values[f"{ctx.fit}_ci"].ci_low,
                "mean_fit_high": values[f"{ctx.fit}_ci"].ci_high,
                "inflation_ratio": _ratio(float(fit.mean()), float(thr.mean())),
                "median_inflation": float((fit - thr).median()),
                "recall_thr": float(values[f"{ctx.thr}_recall"]),
                "recall_fit": float(values[f"{ctx.fit}_recall"]),
            }
        )
    return pd.DataFrame.from_records(records)


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else math.inf


def check_target(table: pd.DataFrame, ctx: Context) -> tuple[list[str], list[str]]:
    """Acceptance test (a): median achieved FPR (θ on thr) within target ± tolerance, every estimator.

    Returns (problems, misses): a miss of the primary rule (`pct`, the pipeline's
    rule) fails the run; a miss of another rule is reported. The plan asks for
    the threshold module to be checked before such a miss is interpreted
    (`scripts/check_e2_gauss.py` does that for `gauss`).
    """
    problems, misses = [], []
    for row in table.itertuples(index=False):
        if abs(row.median_thr - ctx.target) > ctx.tolerance:
            text = (
                f"(a) {row.estimator}/{row.rule}: median achieved FPR {row.median_thr:.4f} "
                f"outside {ctx.target} ± {ctx.tolerance}"
            )
            (problems if row.rule == ctx.primary else misses).append(text)
    return problems, misses


def trap_family(metrics: pd.DataFrame, ctx: Context, rule: str) -> pd.DataFrame:
    """Per estimator: Wilcoxon over concepts of achieved FPR with θ on fit − with θ on thr."""
    return family(
        {
            f"{estimator}: fit - thr": compare(
                metrics, "achieved_fpr",
                ctx.fpr_where(ctx.layer_rule, estimator, rule, ctx.fit),
                ctx.fpr_where(ctx.layer_rule, estimator, rule, ctx.thr), ctx.cfg,
            )
            for estimator in ctx.estimators
        },
        ctx.cfg,
    )


def inflation_frame(metrics: pd.DataFrame, ctx: Context, rule: str) -> pd.DataFrame:
    """Per (concept, seed, estimator): achieved FPR with θ on fit − with θ on thr, as a metrics table."""
    base = metrics[
        (metrics["layer_rule"] == ctx.layer_rule) & (metrics["threshold_rule"] == rule)
        & (metrics["objective"] == TARGET_FPR) & (metrics["eval_split"] == ctx.test)
        & (metrics["metric"] == "achieved_fpr")
    ]
    wide = base.pivot_table(
        index=["concept", "seed", "estimator"], columns="threshold_split", values="value", aggfunc="first"
    )
    out = (wide[ctx.fit] - wide[ctx.thr]).rename("value").reset_index()
    out["metric"] = INFLATION
    return out


def strength_family(metrics: pd.DataFrame, ctx: Context, rule: str) -> pd.DataFrame:
    """Does the inflation grow with estimator strength? Wilcoxon of the inflation, weak − cvlr."""
    frame = inflation_frame(metrics, ctx, rule)
    return family(
        {
            f"{weak} - {strong}": compare(frame, INFLATION, {"estimator": weak}, {"estimator": strong}, ctx.cfg)
            for weak, strong in ctx.pairs
        },
        ctx.cfg,
    )


def balanced_families(metrics: pd.DataFrame, ctx: Context) -> dict[str, pd.DataFrame]:
    """Per estimator: the 6 pairwise rule comparisons of test balanced accuracy (θ on thr), one Holm family each."""
    return {
        estimator: family(
            {
                f"{a} - {b}": compare(
                    metrics, "balanced_acc", ctx.balanced_where(estimator, a), ctx.balanced_where(estimator, b), ctx.cfg
                )
                for a, b in itertools.combinations(ctx.rules, 2)
            },
            ctx.cfg,
        )
        for estimator in ctx.estimators
    }


def balanced_table(metrics: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """Concept-mean test balanced accuracy per estimator and rule (θ on thr, balanced objective)."""
    return pd.DataFrame(
        {
            rule: [concept_values(metrics, "balanced_acc", ctx.balanced_where(e, rule)).mean() for e in ctx.estimators]
            for rule in ctx.rules
        },
        index=ctx.estimators,
    ).rename_axis("estimator").reset_index()


def certification(metrics: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """Concepts (seed-averaged) and settings whose θ-on-thr FPR misses the target by more than the tolerance."""
    records = []
    for estimator, rule in itertools.product(ctx.estimators, ctx.trap_rules):
        where = ctx.fpr_where(ctx.layer_rule, estimator, rule, ctx.thr)
        per_concept = concept_values(metrics, "achieved_fpr", where)
        miss = (per_concept - ctx.target).abs() > ctx.tolerance
        rows = metrics.loc[
            np.logical_and.reduce([metrics[key] == value for key, value in where.items()])
            & (metrics["metric"] == "achieved_fpr")
        ]
        setting_miss = (rows["value"] - ctx.target).abs() > ctx.tolerance
        records.append(
            {
                "estimator": estimator, "rule": rule,
                "concepts_missing": int(miss.sum()), "of_concepts": int(per_concept.size),
                "above": int((per_concept[miss] > ctx.target).sum()),
                "below": int((per_concept[miss] < ctx.target).sum()),
                "settings_missing": int(setting_miss.sum()), "of_settings": int(len(rows)),
                "concepts": ", ".join(sorted(per_concept[miss].index)),
            }
        )
    return pd.DataFrame.from_records(records)


def thr_negatives(metrics: pd.DataFrame, ctx: Context) -> pd.Series:
    """Negatives in the thr split per concept (one value per seed; equal across seeds)."""
    rows = metrics[
        (metrics["metric"] == "thr_negatives") & (metrics["threshold_split"] == ctx.thr)
        & (metrics["layer_rule"] == ctx.layer_rule)
    ]
    return rows.groupby("concept")["value"].min()


def markdown(frame: pd.DataFrame, digits: int | None = None) -> str:
    """A pipe table of `frame`, floats rounded to `digits` decimals."""

    def cell(value) -> str:
        if isinstance(value, float) and digits is not None:
            return "inf" if math.isinf(value) else f"{value:.{digits}f}"
        return str(value).replace("|", r"\|")

    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def plot(path: Path, table: pd.DataFrame, metrics: pd.DataFrame, ctx: Context) -> None:
    width, height = PANEL_INCHES
    figure, axes = plt.subplots(1, len(ctx.trap_rules), figsize=(width * len(ctx.trap_rules), height), sharey=True)
    offset = {ctx.thr: -0.18, ctx.fit: 0.18}
    for axis, rule in zip(np.atleast_1d(axes), ctx.trap_rules):
        for index, estimator in enumerate(ctx.estimators):
            for split in (ctx.thr, ctx.fit):
                values = concept_values(metrics, "achieved_fpr", ctx.fpr_where(ctx.layer_rule, estimator, rule, split))
                x = index + offset[split]
                axis.scatter(np.full(values.size, x), values, s=8, alpha=0.35, color=SPLIT_COLORS[split], linewidths=0)
                axis.plot([x - 0.12, x + 0.12], [values.median()] * 2, color=SPLIT_COLORS[split], linewidth=2.2,
                          label=f"θ set on {split}" if index == 0 else None)
        axis.axhline(ctx.target, color="black", linestyle="--", linewidth=1, label=f"target {ctx.target}")
        axis.set_xticks(range(len(ctx.estimators)), ctx.estimators)
        axis.set_title(f"rule {rule}, target-FPR objective")
        axis.grid(alpha=0.3, axis="y")
    np.atleast_1d(axes)[0].set_ylabel("achieved FPR on test")
    np.atleast_1d(axes)[0].legend(fontsize="small", loc="upper left")
    n = int(table["n"].iloc[0])
    figure.suptitle(f"E2 calibration trap: {ctx.plan.model}/{ctx.plan.dataset}, {ctx.layer_rule} layer, {n} concepts (bar = median)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    figure.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(figure)


def write_tables(path: Path, run_id: str, ctx: Context, parts: dict) -> None:
    digits = int(ctx.cfg.statistics.table_significant_digits) + 1
    cfg = ctx.cfg
    lines = [
        f"# E2 numbers (run `{run_id}`)", "",
        "Generated by `scripts/analyse_E2.py`; do not edit by hand.", "",
        f"Source probes: `{ctx.plan.source_run}` ({parts['n_probes']} files). Analysis layer: {ctx.layer_rule}. "
        f"Evaluation on test; target FPR {ctx.target}.", "",
        f"## Achieved FPR on test, θ on thr vs fit ({ctx.layer_rule} layer; per concept = mean over seeds)", "",
        markdown(parts["fpr"], digits), "",
        "## The trap: achieved FPR with θ on fit − with θ on thr, per estimator (one Holm family per rule)", "",
    ]
    for rule, table in parts["trap"].items():
        lines += [f"### Rule `{rule}`", "", format_table(table, cfg), ""]
    lines += ["## Does the inflation grow with estimator strength? (inflation weak − strong; one Holm family per rule)", ""]
    for rule, table in parts["strength"].items():
        lines += [f"### Rule `{rule}`", "", format_table(table, cfg), ""]
    lines += [
        f"## Balanced accuracy on test per rule (θ on thr, balanced objective; {ctx.layer_rule} layer)", "",
        markdown(parts["balanced"], digits), "",
        f"Largest |mean difference| between two rules: {parts['balanced_max']:.4f} "
        f"({parts['balanced_max_where']}); material threshold {ctx.material}.", "",
    ]
    for estimator, table in parts["balanced_families"].items():
        lines += [f"### Rule comparisons, `{estimator}` (one Holm family)", "", format_table(table, cfg), ""]
    lines += [
        f"## Certification quality: θ on thr missing {ctx.target} by more than {ctx.tolerance} ({ctx.layer_rule} layer)", "",
        markdown(parts["certification"], digits), "",
        "## Threshold-split negatives per concept (below 150 = not certifiable, Section 3.4)", "",
        markdown(parts["negatives"], 0), "",
        f"## Secondary: achieved FPR on test at the {parts['secondary_rule']} layer", "",
        markdown(parts["fpr_secondary"], digits), "",
        "## NaN values (acceptance test (c))", "",
        markdown(parts["nan"]), "",
        f"## Acceptance test (a): rules outside {ctx.target} ± {ctx.tolerance} (primary rule `{ctx.primary}` must pass)", "",
        *([f"- {text}" for text in parts["target_misses"]] or ["- none"]), "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def analyse(metrics: pd.DataFrame, ctx: Context) -> tuple[dict, list[str]]:
    """Every table of E2 and the acceptance problems."""
    problems, n_probes = check_probes(metrics, ctx.plan)
    nan_problems, nan_table = check_nan(metrics, ctx)
    problems += nan_problems
    fpr = fpr_table(metrics, ctx, ctx.layer_rule)
    target_problems, misses = check_target(fpr, ctx)
    problems += target_problems
    balanced = balanced_table(metrics, ctx)
    families = balanced_families(metrics, ctx)
    diffs = pd.concat([table.assign(estimator=e) for e, table in families.items()], ignore_index=True)
    largest = diffs.loc[diffs["mean_diff"].abs().idxmax()]
    secondary = [rule for rule in ctx.plan.source.layer_rules if rule != ctx.layer_rule]
    negatives = thr_negatives(metrics, ctx)
    parts = {
        "n_probes": n_probes,
        "fpr": fpr,
        "trap": {rule: trap_family(metrics, ctx, rule) for rule in ctx.trap_rules},
        "strength": {rule: strength_family(metrics, ctx, rule) for rule in ctx.trap_rules},
        "balanced": balanced,
        "balanced_families": families,
        "balanced_max": float(abs(largest["mean_diff"])),
        "balanced_max_where": f"{largest['estimator']}, {largest['comparison']}",
        "certification": certification(metrics, ctx),
        "negatives": negatives.sort_values().rename("thr_negatives").reset_index().head(len(negatives)),
        "secondary_rule": secondary[0] if secondary else ctx.layer_rule,
        "fpr_secondary": fpr_table(metrics, ctx, secondary[0]) if secondary else fpr,
        "nan": nan_table,
        "target_misses": misses,
    }
    return parts, problems


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    plan = E2Plan.from_config(cfg)
    ctx = Context(cfg, plan)
    metrics = pd.read_parquet(RunPaths.of(root, args.run, cfg).metrics)
    metrics = metrics[metrics["experiment"] == plan.experiment]
    parts, problems = analyse(metrics, ctx)
    write_tables(root / TABLES, args.run, ctx, parts)
    plot(root / FIGURE, parts["fpr"], metrics, ctx)
    print((root / TABLES).read_text(encoding="utf-8"))
    for name in (TABLES, FIGURE):
        print(f"wrote {name}")
    if problems:
        print("ACCEPTANCE FAIL:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    if parts["target_misses"]:
        print("acceptance (a) misses outside the primary rule (reported, see the tables):\n  " + "\n  ".join(parts["target_misses"]))
    print(f"acceptance tests (a) for {ctx.primary}, (b), (c): PASS")


if __name__ == "__main__":
    main()
