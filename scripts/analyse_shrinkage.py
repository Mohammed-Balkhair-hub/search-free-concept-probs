"""E8 analysis: does a fixed shrinkage λ close the gap between the closed-form probe and the tuned one?

    python scripts/analyse_shrinkage.py

Reads the files of scripts/shrinkage_sweep.py and, for `cvlr` and `copylr`, the frozen results
file. Writes `shrinkage.analysis_file` (markdown), and `summary.csv` and `paired.csv` in
`shrinkage.out_dir` (read by report/final/build_numbers.py).

The rule was written before the confirmation cells were run. In a cell and concept family, the
fixed λ (`shrinkage.primary_lambda`, chosen on the pilot cell only) is
- *better than the formula* if the paired difference to `oas` in recall at the target has a
  95% bootstrap CI over concepts above 0 (one-concept datasets: positive on every seed);
- *a match for the tuned probe* if its mean test AUROC is within `match_margin` of `cvlr`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from probepipe.config.loader import load_config  # noqa: E402
from probepipe.stats.inference import bootstrap_mean_ci  # noqa: E402

FIXED, PRIMARY, SINGLE = "fixed", "fixed λ", "one concept"
CELL = ["model", "dataset", "layer"]
FIT_KEY = [*CELL, "concept", "n_target", "seed"]
METRICS = ["auroc", "recall", "fpr_thr", "fpr_fit"]
FAMILY_LABELS = {"persona": "persona", "advanced-ai-risk": "AI-risk", SINGLE: SINGLE}
MATCH_MARGIN = 0.02


def read_frozen() -> pd.DataFrame:
    meta = json.loads((ROOT / "results" / "canonical" / "FROZEN.json").read_text(encoding="utf-8"))
    path = ROOT / meta["results_file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise SystemExit(f"{path} does not match the SHA-256 in FROZEN.json")
    frame = pd.read_csv(path, low_memory=False)
    return frame[(frame["label_mode"] == "real") & (frame["eval_split"] == "test")]


def frozen_wide(frozen: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """One row per frozen fit of the cells: AUROC, recall and FPR (rule pct, target FPR; θ on thr and on fit)."""
    pct = (frozen["threshold_rule"] == "pct") & (frozen["objective"] == "target_fpr")
    parts = {
        "auroc": frozen[(frozen["metric"] == "auroc") & frozen["experiment"].isin(["E1", "E3", "E4"])],
        "recall": frozen[(frozen["metric"] == "recall_at_target") & frozen["experiment"].isin(["E1", "E3", "E4"])],
        "fpr_thr": frozen[(frozen["metric"] == "achieved_fpr") & frozen["experiment"].isin(["E1", "E3", "E4"])],
        "fpr_fit": frozen[(frozen["metric"] == "achieved_fpr") & (frozen["experiment"] == "E2") & pct
                          & (frozen["threshold_split"] == "fit")],
    }
    key = [*FIT_KEY, "estimator"]
    wide = None
    for name, rows in parts.items():
        # E1 and E3 both hold qwen1.5b / mwe / layer 18 / n = 1,000: identical fits, so the mean is that value
        column = rows.groupby(key)["value"].mean().rename(name)
        wide = column.to_frame() if wide is None else wide.join(column, how="left")
    wide = wide.reset_index().merge(cells, on=CELL)
    return wide


def summarise(rows: pd.DataFrame, label: str) -> dict:
    """Means over concepts of the mean over seeds, with the seed SD of the concept mean for one-concept cells."""
    per_concept = rows.groupby("concept")[METRICS].mean()
    out = {"estimator": label, "concepts": len(per_concept), **per_concept.mean().to_dict()}
    by_seed = rows.groupby("seed")[["auroc", "recall"]].mean()
    out["auroc_seed_sd"], out["recall_seed_sd"] = by_seed["auroc"].std(), by_seed["recall"].std()
    return out


def paired(a: pd.DataFrame, b: pd.DataFrame, metric: str, cfg) -> dict:
    """a − b per concept (seeds averaged): mean, 95% bootstrap CI over concepts, wins; per-seed signs for one concept."""
    da, db = a.groupby("concept")[metric].mean(), b.groupby("concept")[metric].mean()
    diff = (da - db.reindex(da.index)).dropna()
    by_seed = (a.groupby("seed")[metric].mean() - b.groupby("seed")[metric].mean()).dropna()
    out = {"metric": metric, "mean": float(diff.mean()), "concepts": len(diff), "wins": int((diff > 0).sum()),
           "seeds_positive": int((by_seed > 0).sum()), "seeds": len(by_seed), "low": np.nan, "high": np.nan}
    if len(diff) > 1:
        ci = bootstrap_mean_ci(diff.to_numpy(), cfg)
        out["low"], out["high"] = ci.ci_low, ci.ci_high
    return out


def fmt(value: float, digits: int = 3) -> str:
    return "–" if pd.isna(value) else f"{value:.{digits}f}"


def signed(value: float) -> str:
    return "–" if pd.isna(value) else f"{value:+.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="analyse <out_dir>/quick and print the report (a smoke test)")
    args = parser.parse_args()
    cfg = load_config(root=ROOT)
    style = OmegaConf.load(ROOT / "configs" / "shrinkage.yaml").shrinkage
    out_dir = ROOT / str(style.out_dir) / ("quick" if args.quick else "")
    primary = float(style.primary_lambda)
    groups = {str(e.name): str(e.group) for e in cfg.concepts.entries}
    files = sorted(out_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no result files in {out_dir}")
    data = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    data["family"] = [groups.get(c, SINGLE) if d == "mwe" else SINGLE for c, d in zip(data["concept"], data["dataset"])]
    cells = data[[*CELL, "role"]].drop_duplicates()
    frozen = frozen_wide(read_frozen(), cells)
    frozen["family"] = [groups.get(c, SINGLE) if d == "mwe" else SINGLE for c, d in zip(frozen["concept"], frozen["dataset"])]

    # check: the refitted lw and oas reproduce the frozen file
    refit = data[data["estimator"] != FIXED].merge(frozen, on=[*FIT_KEY, "estimator"], suffixes=("", "_frozen"))
    worst = float((refit["auroc"] - refit["auroc_frozen"]).abs().max())
    if refit.empty or worst > float(style.check_tolerance):
        raise SystemExit(f"refitted lw/oas differ from the frozen file by {worst} AUROC ({len(refit)} fits compared)")

    fixed = data[(data["estimator"] == FIXED) & np.isclose(data["lam"], primary)]
    summary, pairs, curves = [], [], []
    for (model, dataset, layer, role), cell in data.groupby([*CELL, "role"], sort=False):
        frozen_cell = frozen[(frozen["model"] == model) & (frozen["dataset"] == dataset) & (frozen["layer"] == layer)]
        for fam in [f for f in FAMILY_LABELS if f in set(cell["family"])]:
            for n in sorted(cell["n_target"].unique()):
                here = {"model": model, "dataset": dataset, "layer": int(layer), "role": role, "family": fam, "n": int(n)}
                sel = lambda frame: frame[(frame["family"] == fam) & (frame["n_target"] == n)]  # noqa: E731
                mine, theirs = sel(cell), sel(frozen_cell)
                fixed_rows = sel(fixed[(fixed["model"] == model) & (fixed["dataset"] == dataset) & (fixed["layer"] == layer)])
                table = {"lw": mine[mine["estimator"] == "lw"], "oas": mine[mine["estimator"] == "oas"], PRIMARY: fixed_rows}
                for name in ("cvlr", "copylr"):
                    rows = theirs[theirs["estimator"] == name]
                    if not rows.empty:
                        table[name] = rows
                for name, rows in table.items():
                    summary.append({**here, **summarise(rows, name)})
                for other in ("oas", "cvlr", "copylr"):
                    if other in table:
                        for metric in ("auroc", "recall"):
                            pairs.append({**here, "comparison": f"{PRIMARY} − {other}",
                                          **paired(fixed_rows, table[other], metric, cfg)})
                grid = mine[mine["estimator"] == FIXED].groupby(["lam", "concept"])[METRICS].mean().groupby("lam").mean()
                for lam, row in grid.iterrows():
                    curves.append({**here, "lam": float(lam), **row.to_dict()})
    summary, pairs, curves = pd.DataFrame(summary), pd.DataFrame(pairs), pd.DataFrame(curves)
    summary.to_csv(out_dir / "summary.csv", index=False, lineterminator="\n")
    pairs.to_csv(out_dir / "paired.csv", index=False, lineterminator="\n")
    curves.to_csv(out_dir / "lambda_curves.csv", index=False, lineterminator="\n")

    # ---- markdown
    top = summary.groupby([*CELL, "family"])["n"].transform("max") == summary["n"]
    lines = [
        "# E8 analysis: shrinkage LDA with a fixed λ",
        "",
        f"**Question.** `lw` and `oas` pick λ by a formula that falls as 1/n. Does one fixed λ = {primary:g} close the gap to "
        "the tuned probe `cvlr`?",
        "",
        f"**Design.** Σ̂ = (1 − λ) S + λ (tr S / D) I, β = Σ̂⁻¹(μ₊ − μ₋), threshold rule `pct` at target FPR "
        f"{float(cfg.thresholds.target_fpr):g}, 3 seeds. λ = {primary:g} was chosen on the **pilot** cell (`qwen1.5b`, `mwe`, "
        "layer 18) after looking at test results there. The **confirm** cells were fixed in `configs/shrinkage.yaml` before "
        "they were run. `cvlr` and `copylr` come from the frozen file; `lw` and `oas` were refitted with this script's "
        f"solver and reproduce the frozen AUROC to within {worst:.1e} over {len(refit):,} fits.",
        "",
        "**Rule (written before the confirm cells were run).** The fixed λ is *better than the formula* if the paired "
        "difference to `oas` in recall has a 95% bootstrap CI over concepts above 0 (one-concept datasets: positive on "
        f"every seed), and *a match for the tuned probe* if its mean AUROC is within {MATCH_MARGIN} of `cvlr`.",
        "",
        "## 1. Verdict per cell (largest n)",
        "",
        "| Cell | Role | Family | Concepts | recall: fixed − oas [95% CI] | wins | AUROC: fixed − cvlr | Better than formula | Matches tuned |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    verdicts = []
    for _, row in summary[top & (summary["estimator"] == PRIMARY)].iterrows():
        where = (pairs["model"] == row["model"]) & (pairs["dataset"] == row["dataset"]) & (pairs["layer"] == row["layer"]) \
            & (pairs["family"] == row["family"]) & (pairs["n"] == row["n"])
        rec = pairs[where & (pairs["comparison"] == f"{PRIMARY} − oas") & (pairs["metric"] == "recall")].iloc[0]
        auc = pairs[where & (pairs["comparison"] == f"{PRIMARY} − cvlr") & (pairs["metric"] == "auroc")].iloc[0]
        better = bool(rec["low"] > 0) if rec["concepts"] > 1 else bool(rec["seeds_positive"] == rec["seeds"])
        match = bool(abs(auc["mean"]) <= MATCH_MARGIN)
        verdicts.append({**row[[*CELL, "role", "family", "n"]].to_dict(), "better_than_formula": better, "matches_tuned": match})
        interval = f" [{signed(rec['low'])}, {signed(rec['high'])}]" if rec["concepts"] > 1 else \
            f" ({rec['seeds_positive']} of {rec['seeds']} seeds positive)"
        wins = f"{rec['wins']} of {rec['concepts']}" if rec["concepts"] > 1 else "–"
        lines.append(f"| `{row['model']}` `{row['dataset']}` L{row['layer']}, n = {row['n']:,} | {row['role']} | "
                     f"{FAMILY_LABELS[row['family']]} | {row['concepts']} | {signed(rec['mean'])}{interval} | {wins} | "
                     f"{signed(auc['mean'])} | {'**yes**' if better else 'no'} | {'**yes**' if match else 'no'} |")
    verdicts = pd.DataFrame(verdicts)
    verdicts.to_csv(out_dir / "verdicts.csv", index=False, lineterminator="\n")
    confirm = verdicts[verdicts["role"] == "confirm"]
    lines += ["", f"**Confirm cells:** better than the formula in {int(confirm['better_than_formula'].sum())} of {len(confirm)}; "
              f"a match for the tuned probe in {int(confirm['matches_tuned'].sum())} of {len(confirm)}.", "",
              "## 2. Means per cell (largest n)", "",
              "| Cell | Family | Estimator | AUROC | Recall at 2% FPR | FPR, θ on thr | FPR, θ on fit |", "|---|---|---|---|---|---|---|"]
    for _, row in summary[top].iterrows():
        lines.append(f"| `{row['model']}` `{row['dataset']}` L{row['layer']} | {FAMILY_LABELS[row['family']]} | "
                     f"`{row['estimator']}` | {fmt(row['auroc'])} | {fmt(row['recall'])} | {fmt(row['fpr_thr'])} | "
                     f"{fmt(row['fpr_fit'])} |")
    lines += ["", "`cvlr` has an FPR with θ on fit only where E2 measured it (`qwen1.5b`, `mwe`).", "",
              "## 3. Learning curves (cells with an n grid): recall at 2% FPR", ""]
    for (model, dataset, layer, fam), block in summary.groupby([*CELL, "family"], sort=False):
        if block["n"].nunique() < 2:
            continue
        ns = sorted(block["n"].unique())
        lines += [f"**`{model}` `{dataset}` L{layer}, {FAMILY_LABELS[fam]}**", "",
                  "| Estimator | " + " | ".join(f"n = {n:,}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
        for name in ("lw", "oas", PRIMARY, "copylr", "cvlr"):
            rows = block[block["estimator"] == name].set_index("n")
            if not rows.empty:
                lines.append(f"| `{name}` | " + " | ".join(fmt(rows["recall"].get(n, np.nan)) for n in ns) + " |")
        lines.append("")
    lines += ["## 4. The whole λ grid (largest n): test AUROC / recall / FPR with θ on fit", ""]
    top_curves = curves[curves.groupby([*CELL, "family"])["n"].transform("max") == curves["n"]]
    lams = sorted(top_curves["lam"].unique())
    lines += ["| Cell | Family | " + " | ".join(f"{lam:g}" for lam in lams) + " | best λ (AUROC) |", "|---|---|" + "---|" * (len(lams) + 1)]
    for (model, dataset, layer, fam), block in top_curves.groupby([*CELL, "family"], sort=False):
        block = block.set_index("lam")
        cells_text = " | ".join(f"{block.loc[lam, 'auroc']:.3f} / {block.loc[lam, 'recall']:.2f} / {block.loc[lam, 'fpr_fit']:.2f}"
                                for lam in lams)
        lines.append(f"| `{model}` `{dataset}` L{layer} | {FAMILY_LABELS[fam]} | {cells_text} | {block['auroc'].idxmax():g} |")
    lines += ["", "λ = 1 is the mass-mean direction. The best λ is read off test data and is descriptive only.", ""]
    target = out_dir / "E8.md" if args.quick else ROOT / str(style.analysis_file)
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {target.relative_to(ROOT).as_posix()} and summary.csv, paired.csv, lambda_curves.csv, verdicts.csv")


if __name__ == "__main__":
    main()
