"""Task T22 analysis of E6: cross-dataset transfer of a probe and its threshold.

    python scripts/run_e6.py --canonical
    python scripts/analyse_E6.py --run <E6 run_id>

Reads only the E6 run's metrics file and, for acceptance test (c), the E3 runs
named in `experiment_plans.E6.reference_runs`. Per pair (source → target) and
estimator, over the 10 seeds:

- in-distribution and transferred test AUROC (mean ± SD over seeds);
- transfer loss = in-distribution − transferred AUROC, per seed, with a 95%
  bootstrap CI over seeds;
- achieved FPR on the target with the source θ (`pct`, target 0.02), and recall
  at that θ, next to the in-distribution values;
- Wilcoxon over seeds between every two estimators' losses, one Holm family per
  pair (T22 step 3).

Writes `results/derived/E6_tables.md` and `report/figures/draft/fig_E6_transfer.pdf`
(and `.png`). Fails (exit 1) when acceptance test (a) or (b) fails; (c) is
reported with the largest difference from E3 (run_e6.py enforces it).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.experiments.e6 import AUROC, E6Plan, check_reference
from probepipe.pipeline import RunPaths
from probepipe.stats import bootstrap_mean_ci, holm, paired_wilcoxon, seed_spread

TABLES = "results/derived/E6_tables.md"
FIGURE = "report/figures/draft/fig_E6_transfer.pdf"
FIGURE_INCHES = (7.0, 4.6)
COLORS = {"in": "#56B4E9", "out": "#E69F00"}
DIGITS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="the E6 run ID")
    return parser.parse_args()


def per_seed(metrics: pd.DataFrame, plan: E6Plan, threshold: bool, metric: str) -> pd.DataFrame:
    """One row per (source, target, estimator, seed): the in-distribution and transferred value."""
    rule = plan.spec.rule if threshold else "none"
    rows = metrics[(metrics["metric"] == metric) & (metrics["threshold_rule"] == rule)]
    out = []
    for pair in plan.pairs:
        src, tgt = pair.source.dataset, pair.target.dataset
        inside = rows[(rows["dataset"] == src) & (rows["fit_dataset"] == src)].set_index(["estimator", "seed"])["value"]
        moved = rows[(rows["dataset"] == tgt) & (rows["fit_dataset"] == src)].set_index(["estimator", "seed"])["value"]
        both = pd.concat({"in": inside, "out": moved}, axis=1).reset_index()
        both.insert(0, "target", tgt)
        both.insert(0, "source", src)
        out.append(both)
    return pd.concat(out, ignore_index=True)


def acceptance(metrics: pd.DataFrame, plan: E6Plan, cfg) -> list[str]:
    """T22 (a) and (b); returns the problems found."""
    problems = []
    pairs = {(p.source.dataset, p.target.dataset) for p in plan.pairs}
    transferred = metrics[metrics["dataset"] != metrics["fit_dataset"]]
    found = set(zip(transferred["fit_dataset"], transferred["dataset"]))
    if found != pairs:
        problems.append(f"(a) transferred pairs {sorted(found)} differ from the plan {sorted(pairs)}")
    negatives = metrics[metrics["metric"] == "thr_negatives"]["value"]
    if (negatives < int(cfg.splits.certifiable_thr_negatives)).any():
        problems.append("(a) a source thr split has fewer than the certifiable negatives")
    counts = metrics.groupby(["fit_dataset", "dataset", "estimator", "metric", "threshold_rule"])["seed"].nunique()
    if (counts != len(plan.seeds)).any() or len(counts) != len(pairs) * 2 * len(plan.estimators) * (1 + len(plan.target_metrics)):
        problems.append(f"(b) not every setting has {len(plan.seeds)} seeds: {counts[counts != len(plan.seeds)].to_dict()}")
    return problems


def spread_text(values: pd.Series) -> str:
    s = seed_spread(values.to_numpy())
    return f"{s.mean:.{DIGITS}f} ± {s.sd:.{DIGITS}f}"


def summary(auroc: pd.DataFrame, fpr: pd.DataFrame, recall: pd.DataFrame, plan: E6Plan) -> pd.DataFrame:
    records = []
    for pair in plan.pairs:
        src, tgt = pair.source.dataset, pair.target.dataset
        for estimator in plan.estimators:
            pick = lambda frame: frame[(frame["source"] == src) & (frame["estimator"] == estimator)]  # noqa: E731
            a, f, r = pick(auroc), pick(fpr), pick(recall)
            loss = bootstrap_mean_ci((a["in"] - a["out"]).to_numpy())
            records.append({
                "pair": f"{src} → {tgt}", "estimator": estimator,
                "auroc_in": spread_text(a["in"]), "auroc_transferred": spread_text(a["out"]),
                "loss": f"{loss.mean:.{DIGITS}f} [{loss.ci_low:.{DIGITS}f}, {loss.ci_high:.{DIGITS}f}]",
                "fpr_in": spread_text(f["in"]), "fpr_target": spread_text(f["out"]),
                "recall_in": spread_text(r["in"]), "recall_target": spread_text(r["out"]),
                "_loss": loss.mean, "_fpr_target": float(f["out"].mean()),
            })
    return pd.DataFrame.from_records(records)


def loss_tests(auroc: pd.DataFrame, plan: E6Plan, cfg) -> pd.DataFrame:
    """Wilcoxon over seeds between estimators' losses; one Holm family per pair."""
    out = []
    for pair in plan.pairs:
        src = pair.source.dataset
        rows = auroc[auroc["source"] == src].assign(loss=lambda f: f["in"] - f["out"])
        losses = {e: rows[rows["estimator"] == e].sort_values("seed")["loss"].to_numpy() for e in plan.estimators}
        results = {f"{a} − {b}": paired_wilcoxon(losses[a], losses[b], cfg) for a, b in itertools.combinations(plan.estimators, 2)}
        adjusted, reject = holm([r.p for r in results.values()], cfg)
        for (name, r), p_holm, rej in zip(results.items(), adjusted, reject):
            out.append({"pair": f"{src} → {pair.target.dataset}", "comparison (loss)": name, "n seeds": r.n,
                        "mean diff": round(r.mean_diff, DIGITS), "median diff [95% CI]":
                        f"{r.median_diff:.{DIGITS}f} [{r.ci_low:.{DIGITS}f}, {r.ci_high:.{DIGITS}f}]",
                        "p": f"{r.p:.3g}", "p (Holm)": f"{p_holm:.3g}", "significant": bool(rej)})
    return pd.DataFrame.from_records(out)


def markdown(frame: pd.DataFrame) -> str:
    frame = frame[[c for c in frame.columns if not c.startswith("_")]]
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def plot(path: Path, auroc: pd.DataFrame, fpr: pd.DataFrame, plan: E6Plan, target_fpr: float) -> None:
    figure, axes = plt.subplots(2, len(plan.pairs), figsize=FIGURE_INCHES, sharey="row")
    axes = np.atleast_2d(axes)
    width = 0.38
    x = np.arange(len(plan.estimators))
    for column, pair in enumerate(plan.pairs):
        src, tgt = pair.source.dataset, pair.target.dataset
        for row, (frame, label) in enumerate(((auroc, "test AUROC"), (fpr, "achieved FPR (θ from source thr)"))):
            ax = axes[row, column]
            for offset, (side, name, hatch) in enumerate((("in", f"in-distribution ({src} test)", ""),
                                                          ("out", f"transferred ({tgt} test)", "//"))):
                stats = frame[frame["source"] == src].groupby("estimator")[side].agg(["mean", "std"]).reindex(plan.estimators)
                ax.bar(x + (offset - 0.5) * width, stats["mean"], width, yerr=stats["std"], color=COLORS[side],
                       hatch=hatch, edgecolor="black", linewidth=0.5, capsize=2, label=name)
            if row == 1:
                ax.axhline(target_fpr, color="black", linestyle="--", linewidth=0.8, label="target FPR")
            else:
                ax.axhline(0.5, color="grey", linestyle=":", linewidth=0.8)
                ax.set_title(f"fit on {src}, applied to {tgt}", fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels(plan.estimators)
            ax.grid(axis="y", alpha=0.3)
            if column == 0:
                ax.set_ylabel(label, fontsize=8)
            ax.legend(fontsize=6, loc="upper right" if row else "lower right", frameon=False)
    figure.suptitle("E6: probe and threshold fitted on one dataset, applied to another (mean ± SD over 10 seeds)", fontsize=9)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    figure.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    plan = E6Plan.from_config(cfg)
    metrics = pd.read_parquet(RunPaths.of(root, args.run, cfg).metrics)
    if set(metrics["experiment"]) != {plan.experiment}:
        raise SystemExit(f"run {args.run} is not an {plan.experiment} run")
    problems = acceptance(metrics, plan, cfg)

    auroc = per_seed(metrics, plan, False, AUROC)
    fpr = per_seed(metrics, plan, True, "achieved_fpr")
    recall = per_seed(metrics, plan, True, "recall_at_target")
    table = summary(auroc, fpr, recall, plan)
    tests = loss_tests(auroc, plan, cfg)
    best = table.loc[table.groupby("pair")["_loss"].idxmin(), ["pair", "estimator", "loss"]]

    e3 = {name: pd.read_parquet(RunPaths.of(root, run_id, cfg).metrics) for name, run_id in plan.reference_runs.items()}
    reference = check_reference(metrics, e3, plan, cfg, strict=False)
    worst = float(reference["difference"].max())
    off = reference[reference["difference"] > plan.reference_tolerance]
    target_fpr = float(cfg.thresholds.target_fpr)

    lines = [
        f"# E6 numbers (run `{args.run}`)", "",
        "Generated by `scripts/analyse_E6.py`; do not edit by hand.", "",
        f"Pairs: {', '.join(f'`{p.source.dataset}` → `{p.target.dataset}`' for p in plan.pairs)} (MWE excluded: no concept name "
        "indicates truthfulness or honesty, issue 9.1.17). Model `qwen1.5b`, swept layer; n per source "
        f"{dict(plan.n_train)}; θ `{plan.spec.rule}` / `{plan.spec.objective}` on the source `{plan.spec.split}` split; "
        f"evaluation on `{plan.eval_split}`; seeds {list(plan.seeds)}.", "",
        "## Per pair and estimator (mean ± SD over seeds; loss = in-distribution − transferred AUROC, 95% bootstrap CI over seeds)", "",
        markdown(table), "",
        "## Smallest transfer loss per pair", "", markdown(best), "",
        "## Losses compared between estimators (Wilcoxon over seeds, one Holm family per pair)", "", markdown(tests), "",
        f"## Achieved FPR on the target minus the {target_fpr} target (mean over seeds)", "",
        markdown(table.assign(miss=(table["_fpr_target"] - target_fpr).round(DIGITS))[["pair", "estimator", "fpr_target", "miss"]]), "",
        "## Acceptance tests", "",
        f"- (a) and (b): {'pass' if not problems else '; '.join(problems)}",
        f"- (c) in-distribution rows against E3 ({', '.join(f'`{r}`' for r in plan.reference_runs.values())}), seeds "
        f"{list(plan.reference_seeds)}: {len(reference)} values compared, max |difference| {worst:.3g}; "
        f"{len(off)} above {plan.reference_tolerance} ({'pass' if off.empty else 'FAIL'})",
    ]
    if not off.empty:
        lines += ["", markdown(off[["dataset", "estimator", "seed", "metric", "value_e6", "value_e3", "difference"]])]
    out = root / TABLES
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(root / FIGURE, auroc, fpr, plan, target_fpr)
    sys.stdout.reconfigure(encoding="utf-8")  # the tables contain "→"; the Windows console default is cp1252
    print(f"wrote {TABLES} and {FIGURE}")
    print(table[["pair", "estimator", "auroc_in", "auroc_transferred", "loss", "fpr_target"]].to_string(index=False))
    print(f"acceptance (c): max |diff| {worst:.3g}, {len(off)} above tolerance")
    if problems:
        print("\n".join(problems))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
