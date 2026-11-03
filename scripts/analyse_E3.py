"""Task T17 analysis of E3: the sample-size sweep and the copied-constant baseline on `qwen1.5b`.

    python scripts/choose_lambda_copied.py --canonical             # step 1
    python scripts/run_pipeline.py --plan E3_mwe --canonical       # step 2, one run per dataset
    python scripts/run_pipeline.py --plan E3_tqa --canonical
    python scripts/run_pipeline.py --plan E3_halud --canonical
    python scripts/analyse_E3.py --run <mwe run> --run <tqa run> --run <halud run>

Every statistic comes from `probepipe.stats` (Section 3.8), computed on the
runs' metrics files. The split manifests are read only for acceptance test (b).

- **Match rule (Section 3.8).** On `mwe` (40 concepts), the chosen closed-form
  variant (`layer_choice.json`) is classified against `cvlr` at each n, by
  `classify_match` on the Wilcoxon over concepts, Holm over the five n. It is
  repeated without the concepts that train on fewer rows than asked
  (issue 9.1.13). `tqa` and `halud` are one concept each, so the Wilcoxon over
  concepts cannot run there: their difference is reported with its mean ± SD
  over seeds and no classification (T17 report).
- **Copied-constant cost.** `cvlr` − `copylr` per n: concept-mean with its
  bootstrap CI on `mwe`, mean ± SD over seeds on `tqa`. `copylr` is not run on
  `halud`, where its λ was chosen.

Writes `results/derived/E3_tables.md` and `report/figures/draft/fig_E3_nsweep.pdf`
(and `.png`). Fails (exit 1) when acceptance test (a), (b), (c) or (d) fails.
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
from matplotlib.ticker import NullFormatter
import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.pipeline import Plan, RunPaths
from probepipe.pipeline.settings import COPYLR
from probepipe.schemas import validate_lambda_copied
from probepipe.splits import read_splits, splits_path
from probepipe.stats import (
    bootstrap_mean_ci,
    classify_match,
    compare,
    concept_mean_ci,
    concept_values,
    family,
    format_table,
    seed_spread,
    seed_values,
)

DATASETS = ("mwe", "tqa", "halud")
BASELINE = "cvlr"
TABLES = "results/derived/E3_tables.md"
FIGURE = "report/figures/draft/fig_E3_nsweep.pdf"
PANEL_INCHES = (4.2, 3.4)
COLORS = {"mm": "#7f7f7f", "lw": "#1f77b4", "oas": "#d62728", "cvlr": "#2ca02c", "copylr": "#9467bd"}
NOT_TESTED = "not tested (one concept)"
CHECK_NS = (50, 100)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="run ID of an E3 run (one per dataset)")
    return parser.parse_args()


def load_runs(root: Path, run_ids: list[str], cfg) -> dict[str, pd.DataFrame]:
    """The E3 rows of each run, keyed by dataset; one run per dataset."""
    frames = {}
    for run_id in run_ids:
        metrics = pd.read_parquet(RunPaths.of(root, run_id, cfg).metrics)
        metrics = metrics[metrics["experiment"] == "E3"]
        datasets = sorted(metrics["dataset"].unique())
        if len(datasets) != 1 or datasets[0] in frames:
            raise SystemExit(f"run {run_id} holds E3 rows for {datasets}; one run per dataset")
        frames[datasets[0]] = metrics.assign(run_id=run_id)
    if sorted(frames) != sorted(DATASETS):
        raise SystemExit(f"E3 needs one run for each of {DATASETS}, got {sorted(frames)}")
    return frames


def real(frame: pd.DataFrame, cfg) -> pd.DataFrame:
    return frame[frame["label_mode"] == str(cfg.pipeline.real_labels)]


def check_counts(frames, plans, cfg) -> list[str]:
    """(c): every planned setting is present, once."""
    problems, total = [], 0
    for dataset, frame in frames.items():
        plan = plans[dataset]
        expected = {(s.concept, s.estimator, s.n_target, s.seed) for s in plan.settings(cfg, 1, swept_layer=1)}
        rows = real(frame, cfg)
        present = set(rows[["concept", "estimator", "n_target", "seed"]].itertuples(index=False, name=None))
        total += len(present)
        if present != expected:
            problems.append(f"(c) {dataset}: {len(expected - present)} settings missing, {len(present - expected)} unexpected")
    return problems + ([] if total == sum(len(p.settings(cfg, 1, swept_layer=1)) for p in plans.values()) else ["(c) total"])


def check_lambda(frames, root: Path, cfg) -> tuple[list[str], float]:
    """(a) the file exists, validates and every `copylr` row names its λ; (d) the λ is the file's value."""
    path = root / str(cfg.directions.copylr.lambda_file)
    if not path.is_file():
        return [f"(a) {path} is missing"], float("nan")
    validate_lambda_copied(path, cfg)
    lam = float(json.loads(path.read_text(encoding="utf-8"))["lambda"])
    problems = []
    for dataset, frame in frames.items():
        rows = frame[frame["estimator"] == COPYLR]
        skipped = dataset in {str(name) for name in cfg.directions.copylr.not_run_on}
        if skipped != rows.empty:
            problems.append(f"(a) {dataset}: copylr rows {'present' if skipped else 'missing'}")
        if rows["lambda"].isna().any():
            problems.append(f"(a) {dataset}: copylr rows without a lambda")
        if not np.isclose(rows["lambda"], lam, rtol=0, atol=0).all():
            problems.append(f"(d) {dataset}: copylr lambda differs from the file's {lam}")
        used = rows.loc[rows["metric"] == "lambda_used", "value"]
        if not np.isclose(used, lam, rtol=0, atol=0).all():
            problems.append(f"(d) {dataset}: copylr lambda_used differs from the file's {lam}")
    return problems, lam


def check_nested(frames, root: Path, cfg) -> list[str]:
    """(b): each setting trains on the first n/2 fit items by `fit_rank` (all of them when fewer).

    Taking the first n/2 by rank makes the n = 50 set a subset of the n = 100
    set and so on (tested in `tests/pipeline/test_e3_plans.py`); here the
    `n_train` of every setting must equal that count.
    """
    fit_name = str(cfg.splits.names.fit)
    problems = []
    for dataset, frame in frames.items():
        rows = real(frame, cfg)
        rows = rows[rows["metric"] == "n_train_rows"]
        for seed, by_seed in rows.groupby("seed"):
            splits = read_splits(splits_path(cfg, root, dataset, int(seed)))
            available = splits[splits["split"] == fit_name].groupby("concept")["item_id"].nunique()
            items = np.minimum(by_seed["n_target"] // len(("pos", "neg")), by_seed["concept"].map(available))
            wrong = by_seed[by_seed["n_train"] != items * len(("pos", "neg"))]
            if not wrong.empty:
                problems.append(f"(b) {dataset} seed {seed}: {len(wrong)} settings train on other rows than the first n/2 fit items")
    return problems


def where(estimator: str, n: int, cfg) -> dict:
    return {"eval_split": str(cfg.splits.names.test), "label_mode": str(cfg.pipeline.real_labels),
            "estimator": estimator, "n_target": n}


def curves(frames, plans, cfg) -> pd.DataFrame:
    """Test AUROC per (dataset, n, estimator): mean, CI over concepts (`mwe`) or SD over seeds."""
    records = []
    for dataset, frame in frames.items():
        many = frame["concept"].nunique() > 1
        for n in plans[dataset].n_grid:
            for estimator in sorted(frame["estimator"].unique()):
                w = where(estimator, n, cfg)
                spread = seed_spread(seed_values(frame, "auroc", w))
                if many:
                    ci = concept_mean_ci(frame, "auroc", w, cfg)
                    low, high = ci.ci_low, ci.ci_high
                else:
                    low, high = spread.mean - spread.sd, spread.mean + spread.sd
                records.append({"dataset": dataset, "n": n, "estimator": estimator, "auroc": spread.mean,
                                "low": low, "high": high, "seed_sd": spread.sd,
                                "band": "95% CI over concepts" if many else "± SD over seeds"})
    return pd.DataFrame.from_records(records)


def match_table(frame: pd.DataFrame, plan: Plan, variant: str, cfg, concepts=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Variant − `cvlr` at each n on a many-concept dataset: one Holm family, then `classify_match`."""
    if concepts is not None:
        frame = frame[frame["concept"].isin(concepts)]
    results = {
        f"{variant} - {BASELINE} (n {n})": compare(frame, "auroc", where(variant, n, cfg), where(BASELINE, n, cfg), cfg)
        for n in plan.n_grid
    }
    tests = family(results, cfg)
    table = tests.assign(n_target=list(plan.n_grid), concepts=frame["concept"].nunique())
    table["class"] = [classify_match(row.mean_diff, row.p_holm, cfg) for row in table.itertuples()]
    return table, tests


def single_concept_table(frame: pd.DataFrame, plan: Plan, a: str, b: str, cfg) -> pd.DataFrame:
    """a − b at each n for a one-concept dataset: the difference per seed, mean ± SD over seeds."""
    records = []
    for n in plan.n_grid:
        per_seed = seed_values(frame, "auroc", where(a, n, cfg)) - seed_values(frame, "auroc", where(b, n, cfg))
        spread = seed_spread(per_seed)
        records.append({"n": n, "mean_diff": spread.mean, "seed_sd": spread.sd, "n_seeds": spread.n_seeds,
                        "per_seed": ", ".join(f"{value:+.4f}" for value in per_seed), "class": NOT_TESTED})
    return pd.DataFrame.from_records(records)


def copied_cost(frame: pd.DataFrame, plan: Plan, cfg) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """`cvlr` − `copylr` per n: concept-mean with bootstrap CI (and the Holm family) on `mwe`."""
    if frame["concept"].nunique() == 1:
        return single_concept_table(frame, plan, BASELINE, COPYLR, cfg).drop(columns="class"), None
    records, results = [], {}
    for n in plan.n_grid:
        diff = concept_values(frame, "auroc", where(BASELINE, n, cfg)) - concept_values(frame, "auroc", where(COPYLR, n, cfg))
        ci = bootstrap_mean_ci(diff.to_numpy(), cfg)
        spread = seed_spread(seed_values(frame, "auroc", where(BASELINE, n, cfg)) - seed_values(frame, "auroc", where(COPYLR, n, cfg)))
        records.append({"n": n, "mean_cost": ci.mean, "ci_low": ci.ci_low, "ci_high": ci.ci_high, "seed_sd": spread.sd})
        results[f"{BASELINE} - {COPYLR} (n {n})"] = compare(frame, "auroc", where(BASELINE, n, cfg), where(COPYLR, n, cfg), cfg)
    return pd.DataFrame.from_records(records), family(results, cfg)


def operating_point(frames, cfg) -> pd.DataFrame:
    """Recall at the 2% target and achieved FPR on test, and median fit seconds, per (dataset, n, estimator)."""
    test, thr = str(cfg.splits.names.test), str(cfg.splits.names.thr)
    rows = []
    for dataset, frame in frames.items():
        r = real(frame, cfg)
        evals = r[r["eval_split"] == test].pivot_table(index=["n_target", "estimator"], columns="metric", values="value")
        seconds = r[(r["metric"] == "fit_seconds") & (r["eval_split"] == thr)].groupby(["n_target", "estimator"])["value"].median()
        table = evals[["recall_at_target", "achieved_fpr"]].join(seconds.rename("fit_seconds_median"))
        rows.append(table.reset_index().assign(dataset=dataset))
    return pd.concat(rows, ignore_index=True)[["dataset", "n_target", "estimator", "recall_at_target", "achieved_fpr", "fit_seconds_median"]]


def short_concepts(frame: pd.DataFrame, cfg) -> list[str]:
    """Concepts that train on fewer rows than asked at some n (issue 9.1.13)."""
    rows = real(frame, cfg)
    return sorted(rows.loc[rows["n_train"] < rows["n_target"], "concept"].unique())


def markdown(frame: pd.DataFrame, digits: int) -> str:
    def cell(value) -> str:
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)

    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def plot(path: Path, table: pd.DataFrame, plans) -> None:
    width, height = PANEL_INCHES
    figure, axes = plt.subplots(1, len(DATASETS), figsize=(width * len(DATASETS), height))
    for axis, dataset in zip(axes, DATASETS):
        rows = table[table["dataset"] == dataset]
        for estimator, by_estimator in rows.groupby("estimator"):
            by_estimator = by_estimator.sort_values("n")
            color = COLORS[estimator]
            axis.plot(by_estimator["n"], by_estimator["auroc"], marker="o", color=color, label=estimator)
            axis.fill_between(by_estimator["n"], by_estimator["low"], by_estimator["high"], color=color, alpha=0.15)
        axis.set_xscale("log")
        axis.set_xticks(list(plans[dataset].n_grid), [str(n) for n in plans[dataset].n_grid])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel("n training rows")
        axis.set_title(f"{dataset} ({rows['band'].iloc[0]})", fontsize="medium")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("AUROC on test")
    axes[0].legend(fontsize="small", loc="lower right")
    figure.suptitle("E3: qwen1.5b, swept layer, 3 seeds")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    figure.savefig(path.with_suffix(".png"), dpi=150)


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    frames = load_runs(root, args.run, cfg)
    plans = {dataset: Plan.from_config(cfg, f"E3_{dataset}") for dataset in DATASETS}
    model = plans["mwe"].model
    variant = json.loads((root / str(cfg.pipeline.layer_choice_file)).read_text(encoding="utf-8"))[model]["closed_form_variant"]
    lambda_problems, lam = check_lambda(frames, root, cfg)
    problems = check_counts(frames, plans, cfg) + lambda_problems + check_nested(frames, root, cfg)
    digits = int(cfg.statistics.table_significant_digits) + 1
    curve = curves(frames, plans, cfg)
    match, match_family = match_table(frames["mwe"], plans["mwe"], variant, cfg)
    short = short_concepts(frames["mwe"], cfg)
    kept = sorted(set(frames["mwe"]["concept"]) - set(short))
    match_kept, match_kept_family = match_table(frames["mwe"], plans["mwe"], variant, cfg, kept)
    singles = {d: single_concept_table(frames[d], plans[d], variant, BASELINE, cfg) for d in ("tqa", "halud")}
    cost_mwe, cost_family = copied_cost(frames["mwe"], plans["mwe"], cfg)
    cost_tqa, _ = copied_cost(frames["tqa"], plans["tqa"], cfg)
    point = operating_point(frames, cfg)
    ratio = point.pivot_table(index=["dataset", "n_target"], columns="estimator", values="fit_seconds_median")
    ratio = (ratio[BASELINE] / ratio[variant]).rename(f"{BASELINE} / {variant}").reset_index()
    smallest = match.loc[match["class"] == "match", "n_target"]
    wide = curve.pivot_table(index=["dataset", "n"], columns="estimator", values="auroc").reset_index()
    run_ids = ", ".join(f"`{frames[d]['run_id'].iloc[0]}` ({d})" for d in DATASETS)
    lines = [
        f"# E3 numbers (runs {run_ids})", "",
        "Generated by `scripts/analyse_E3.py`; do not edit by hand.", "",
        f"Closed-form variant: `{variant}` (`layer_choice.json`). Copied λ: {lam} (`lambda_copied.json`).", "",
        "## Test AUROC per n (mean over concepts and seeds)", "",
        markdown(wide, digits), "",
        "## Bands of the figure", "",
        markdown(curve, digits), "",
        f"## `{variant}` − `cvlr` on mwe (Wilcoxon over concepts, one Holm family over n, Section 3.8)", "",
        format_table(match_family, cfg), "",
        markdown(match[["n_target", "concepts", "mean_diff", "p_holm", "class"]], digits), "",
        f"Smallest n with a match on mwe: {int(smallest.min()) if not smallest.empty else 'none'}", "",
        f"## Same, without the {len(short)} concepts that train on fewer rows than asked (issue 9.1.13): {short}", "",
        format_table(match_kept_family, cfg), "",
        markdown(match_kept[["n_target", "concepts", "mean_diff", "p_holm", "class"]], digits), "",
    ]
    for dataset, table in singles.items():
        lines += [f"## `{variant}` − `cvlr` on {dataset} (one concept: mean ± SD over seeds, no test)", "",
                  markdown(table, digits), ""]
    lines += [
        "## Copied-constant cost `cvlr` − `copylr` on mwe (concept mean, 95% bootstrap CI over concepts)", "",
        markdown(cost_mwe, digits), "",
        format_table(cost_family, cfg), "",
        "## Copied-constant cost `cvlr` − `copylr` on tqa (one concept: mean ± SD over seeds)", "",
        markdown(cost_tqa, digits), "",
        "`copylr` is not run on halud, where its λ was chosen (Section 3.5).", "",
        "## Operating point on test (mean over concepts and seeds) and median fit seconds", "",
        markdown(point, digits), "",
        f"## Fit-time ratio `cvlr` / `{variant}` (median fit seconds)", "",
        markdown(ratio, digits - 1), "",
    ]
    for n in CHECK_NS:
        gaps = wide[wide["n"] == n][["dataset", "n", BASELINE, variant]].assign(gap=lambda t: t[BASELINE] - t[variant])
        lines += [f"## Gap `cvlr` − `{variant}` at n = {n}", "", markdown(gaps, digits), ""]
    out = root / TABLES
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    plot(root / FIGURE, curve, plans)
    sys.stdout.reconfigure(encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"wrote {TABLES}\nwrote {FIGURE}")
    if problems:
        print("ACCEPTANCE FAIL:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("acceptance tests (a), (b), (c), (d): PASS")


if __name__ == "__main__":
    main()
