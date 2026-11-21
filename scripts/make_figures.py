"""Task T24: every report figure and table, from the frozen results file only.

    python scripts/make_figures.py            # all figures (PDF + PNG preview), tables and captions
    python scripts/make_figures.py --only E1  # one experiment (S1, E1 ... E6, GATE, COST)

Reads `results/canonical/results_v1.csv` through `read_frozen`, which asserts the
SHA-256 recorded in `FROZEN.json` (acceptance test (a)); the gate table's hash is
asserted the same way. The gate sweep figure and `tab_gates.tex` also need the
per-seed gate decisions at every cut-off, which the frozen gate table does not
hold; they read the gate files listed in `configs/figures.yaml`, whose SHA-256 is
asserted first.

Every number is computed by the analysis functions of `scripts/analyse_E*.py`
applied to the frozen rows (the analysis documents are not sources, acceptance
test (c)). PDFs carry no creation date, so two runs give byte-identical files
(acceptance test (b)).

Outputs: `report/figures/fig_*.pdf`, `report/figures/preview/fig_*.png`,
`report/figures/captions.tex`, `report/tables/tab_*.tex`.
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

import matplotlib  # noqa: E402
import matplotlib.patches  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import analyse_E1 as e1  # noqa: E402
import analyse_E2 as e2  # noqa: E402
import analyse_E3 as e3  # noqa: E402
import analyse_E4 as e4  # noqa: E402
import analyse_E5 as e5  # noqa: E402
import analyse_E6 as e6  # noqa: E402
import gate_table_build as gtb  # noqa: E402
from probepipe.config.loader import load_config  # noqa: E402
from probepipe.experiments.e6 import AUROC, E6Plan  # noqa: E402
from probepipe.gates.decisions import RANDOM_LABEL, SIGNAL, SURFACE  # noqa: E402
from probepipe.gates.table import FALSE, MIXED, TRUE, classify, study_rates, sweep_counts  # noqa: E402
from probepipe.pipeline import Plan  # noqa: E402
from probepipe.pipeline.layers import SWEEP  # noqa: E402
from probepipe.results.canonical import FreezeError, paths, read_frozen, sha256  # noqa: E402
from probepipe.splits import copied_layer  # noqa: E402
from probepipe.stats import bootstrap_mean_ci, eta_squared, format_table  # noqa: E402
from probepipe.stats.select import concept_values  # noqa: E402

MAIN_MODEL = "qwen1.5b"
E4_MODELS = ("qwen0.5b", "qwen1.5b", "qwen7b")
S1_MODELS = ("qwen0.5b", "qwen1.5b", "qwen7b", "llama8b")
E3_DATASETS = ("mwe", "tqa", "halud")
EXPERIMENTS = ("HEAD", "S1", "E1", "E2", "E3", "E4", "E5", "E6", "GATE", "COST")
DATASET_NAMES = {"mwe": "MWE persona", "tqa": "TruthfulQA", "halud": "HaluEval-Dialogue", "haluqa": "HaluEval-QA"}
MODEL_NAMES = {"qwen0.5b": "Qwen2.5-0.5B", "qwen1.5b": "Qwen2.5-1.5B", "qwen7b": "Qwen2.5-7B", "llama8b": "Llama-3.1-8B"}
CAPTION_NAMES = {"HEAD": "Headline", "S1": "SOne", "E1": "EOne", "E2": "ETwo", "E3": "EThree", "E4": "EFour", "E5": "EFive",
                 "E6": "ESix", "GATE": "Gate"}


# --------------------------------------------------------------------------------------------- inputs
class Inputs:
    """The frozen rows (hash-checked), the gate table, and the experiment plans."""

    def __init__(self, cfg, style) -> None:
        self.cfg = cfg
        self.style = style
        where = paths(ROOT, cfg)
        self.record = json.loads(where["frozen"].read_text(encoding="utf-8"))
        self.frame = read_frozen(ROOT, cfg)  # acceptance test (a): raises on a hash mismatch
        if sha256(where["gate_table"]) != self.record["gate_table_sha256"]:
            raise FreezeError(f"{where['gate_table']} does not match the SHA-256 in FROZEN.json")
        self.gate_table = pd.read_csv(where["gate_table"], keep_default_na=False, na_values={"pipeline_test_auroc": [""]})
        self.runs = self.record["runs_by_experiment"]
        self.test = str(cfg.splits.names.test)
        self.thr = str(cfg.splits.names.thr)
        self.real = str(cfg.pipeline.real_labels)
        self.variant = str(cfg.pipeline.estimator)

    def experiment(self, name: str) -> pd.DataFrame:
        return self.frame[self.frame["experiment"] == name]

    def run(self, run_id: str) -> pd.DataFrame:
        return self.frame[self.frame["run_id"] == run_id]

    def gate_file(self, relative: str) -> pd.DataFrame:
        expected = str(self.style.gate_inputs.sha256[relative])
        if sha256(ROOT / relative) != expected:
            raise FreezeError(f"{relative} does not match the SHA-256 in configs/figures.yaml")
        return pd.read_parquet(ROOT / relative)


# --------------------------------------------------------------------------------------------- style
def apply_style(style) -> None:
    plt.rcParams.update({
        "font.family": str(style.font_family), "font.size": float(style.font_size),
        "axes.titlesize": float(style.font_size) + 0.5, "axes.labelsize": float(style.font_size),
        "xtick.labelsize": float(style.font_size) - 0.5, "ytick.labelsize": float(style.font_size) - 0.5,
        "legend.fontsize": float(style.font_size) - 0.5, "legend.frameon": False, "legend.handlelength": 1.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.3, "lines.markersize": 4, "errorbar.capsize": 2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "probepipe",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "figure.dpi": 100,
    })


def est_style(style, name: str) -> dict:
    spec = style.estimators[name]
    face = "white" if str(spec.fill) == "none" else str(spec.color)
    return {"color": str(spec.color), "marker": str(spec.marker), "linestyle": str(spec.line),
            "markerfacecolor": face, "markeredgecolor": str(spec.color)}


def save(figure, name: str, style) -> None:
    out = ROOT / str(style.out_dir) / f"{name}.pdf"
    preview = ROOT / str(style.preview_dir) / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, metadata={"CreationDate": None, "ModDate": None})  # (b): no date, byte-identical
    figure.savefig(preview, dpi=int(style.preview_dpi), metadata={"Software": None})
    plt.close(figure)
    print(f"wrote {out.relative_to(ROOT).as_posix()}")


def log_fpr_axis(axis, ticks: list[float], floor: float, top: float) -> None:
    """A log FPR axis whose lowest tick is the floor values are clipped to, labelled '≤ floor'."""
    axis.set_yscale("log")
    axis.yaxis.set_major_locator(FixedLocator([floor, *ticks]))
    axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"≤{floor:g}" if v <= floor else f"{v:g}"))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_ylim(floor / 1.25, top)


def panel_label(axis, letter: str) -> None:
    axis.text(-0.09, 1.02, f"({letter})", transform=axis.transAxes, ha="right", va="bottom", fontweight="bold")


# --------------------------------------------------------------------------------------------- LaTeX helpers
def num(value: float, digits: int = 3, sign: bool = False) -> str:
    """A number for a LaTeX cell, with a real minus sign."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    if round(value, digits) == 0:
        return f"{0:.{digits}f}"  # no sign on a rounded zero
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace("-", "$-$").replace("+", "$+$") if sign else text.replace("-", "$-$")


def ci(mean: float, low: float, high: float, digits: int = 3, sign: bool = False) -> str:
    return f"{num(mean, digits, sign)} [{num(low, digits, sign)}, {num(high, digits, sign)}]"


def pval(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def tt(name: str) -> str:
    return f"\\texttt{{{name}}}"


def write_tex(name: str, source: str, colspec: str, header: list[str], body: list[str], style, notes: str = "") -> None:
    lines = [f"% Generated by scripts/make_figures.py (T24) from results/canonical/results_v1.csv. {source}",
             "% Do not edit by hand.", f"\\begin{{tabular}}{{{colspec}}}", r"\toprule",
             *([*header, r"\midrule"] if header else []), *body,
             r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines.append(f"% Notes: {notes}")
    path = ROOT / str(style.tables_dir) / f"{name}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(ROOT).as_posix()}")


def checked(family: pd.DataFrame, cfg) -> pd.DataFrame:
    """The T13 formatter refuses a test row without its effect size, CI, n and seed spread."""
    format_table(family, cfg)
    return family


# --------------------------------------------------------------------------------------------- S1
def s1_curves(inp: Inputs) -> dict[str, dict]:
    """Per model: mean thr AUROC per (layer, estimator) over held-out concepts and seeds, and the chosen layers."""
    cfg, out = inp.cfg, {}
    s1 = inp.experiment("S1")
    for model in S1_MODELS:
        rows = s1[(s1["model"] == model) & (s1["metric"] == "auroc") & (s1["label_mode"] == inp.real)
                  & (s1["layer_rule"] == SWEEP)]
        table = rows.pivot_table(index="layer", columns="estimator", values="value", aggfunc="mean")
        n_blocks = int(cfg.models[model].blocks)
        summary = e5.summarise(model, model, e5.choice_scores(rows, cfg), n_blocks, None, cfg)
        out[model] = {"table": table, "blocks": n_blocks, "swept": summary["best_layer"],
                      "copied": copied_layer(cfg, n_blocks), "concepts": rows["concept"].nunique(),
                      "seeds": sorted(rows["seed"].unique())}
    return out


def fig_s1(inp: Inputs, style) -> str:
    curves = s1_curves(inp)
    width = float(style.text_width_in)
    figure, axes = plt.subplots(2, 2, figsize=(width, 4.3), sharey=True)
    estimators = [str(e) for e in inp.cfg.layers.selection_estimators]
    for index, (axis, model) in enumerate(zip(axes.flat, S1_MODELS)):
        c = curves[model]
        for estimator in estimators:
            s = est_style(style, estimator)
            axis.plot(c["table"].index, c["table"][estimator], linestyle=s["linestyle"], color=s["color"], marker=s["marker"],
                      markersize=2.6, markerfacecolor=s["markerfacecolor"], markeredgecolor=s["markeredgecolor"],
                      markeredgewidth=0.6)
        axis.axvline(c["swept"], color=str(style.reference_line), linewidth=0.9)
        axis.axvline(c["copied"], color=str(style.reference_line), linewidth=0.9, linestyle="--")
        axis.set_title(f"{MODEL_NAMES[model]} ({c['blocks']} layers)")
        axis.set_xlim(0, c["blocks"] + 1)
        axis.set_xlabel("layer")
        panel_label(axis, "abcd"[index])
    for axis in axes[:, 0]:
        axis.set_ylabel("AUROC on thr")
    handles = [Line2D([], [], **{k: v for k, v in est_style(style, e).items()}, markersize=4,
                      label=str(style.estimators[e].label)) for e in estimators]
    handles += [Line2D([], [], color=str(style.reference_line), linewidth=0.9, label="swept layer (Section 3.9)"),
                Line2D([], [], color=str(style.reference_line), linewidth=0.9, linestyle="--", label="copied layer (0.57 L)")]
    figure.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.035), columnspacing=1.2)
    figure.tight_layout(h_pad=1.2)
    save(figure, "fig_S1_sweep", style)
    c = curves[MAIN_MODEL]
    swept = ", ".join(f"{MODEL_NAMES[m]} {curves[m]['swept']}/{curves[m]['blocks']}" for m in S1_MODELS)
    return (f"Layer sweep (S1). Mean AUROC on the thr split over the {c['concepts']} held-out MWE concepts and "
            f"{len(c['seeds'])} seeds, for every layer of each model. Solid line: the swept layer chosen by the "
            f"Section 3.9 rule ({swept}); dashed line: the layer copied at 0.57 of depth. The test split is not used.")


# --------------------------------------------------------------------------------------------- E1
def e1_results(inp: Inputs) -> dict:
    cfg = inp.cfg
    plan = Plan.from_config(cfg, "E1")
    metrics = inp.experiment("E1")
    cells = e1.cell_table(metrics, plan, cfg)
    estimators, layers = e1.comparisons(metrics, plan, cfg)
    eta = eta_squared(metrics, "auroc", where={"eval_split": inp.test, "label_mode": inp.real})
    return {"plan": plan, "cells": cells, "est_family": checked(estimators, cfg), "layer_family": checked(layers, cfg),
            "gap": e1.gap(cells, plan), "eta": eta, "seeds": sorted(metrics["seed"].unique())}


def fig_e1(inp: Inputs, style, r: dict) -> str:
    plan, cells = r["plan"], r["cells"]
    figure, axes = plt.subplots(1, 2, figsize=(float(style.text_width_in), 2.55))
    layer = cells.groupby("layer_rule")["layer"].first()
    rules = list(plan.layer_rules)
    for index, (axis, value, label) in enumerate(zip(axes, ("auroc", "selectivity"),
                                                     ("AUROC on test", "selectivity on thr"))):
        for k, estimator in enumerate(plan.estimators):
            rows = cells[cells["estimator"] == estimator].set_index("layer_rule").loc[rules]
            s = est_style(style, estimator)
            x = np.arange(len(rules)) + (k - (len(plan.estimators) - 1) / 2) * 0.16
            axis.errorbar(x, rows[value], yerr=[rows[value] - rows[f"{value}_low"], rows[f"{value}_high"] - rows[value]],
                          fmt=s["marker"], color=s["color"], markerfacecolor=s["markerfacecolor"],
                          markeredgecolor=s["markeredgecolor"], elinewidth=0.9, markersize=4.5,
                          label=str(style.estimators[estimator].label))
        axis.set_xticks(range(len(rules)), [f"{rule} layer ({layer[rule]})" for rule in rules])
        axis.set_xlim(-0.5, len(rules) - 0.5)
        axis.set_ylabel(label)
        axis.grid(axis="x", visible=False)
        panel_label(axis, "ab"[index])
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    figure.tight_layout()
    save(figure, "fig_E1_factorial", style)
    g = r["gap"]
    return (f"E1: estimator $\\times$ layer rule on {MODEL_NAMES[plan.model]}, {int(cells['n'].iloc[0])} MWE concepts, "
            f"n = 1,000, {len(r['seeds'])} seeds. (a) concept-mean AUROC on the test split; (b) selectivity (AUROC minus "
            f"median shuffled-label AUROC) on the thr split. Bars: 95\\% bootstrap CI over concepts. The estimator alone "
            f"closes {g['estimator_fraction']:.0%} of the gap from \\texttt{{mm}} at the copied layer to \\texttt{{cvlr}} "
            f"at the swept layer; the layer alone closes {g['layer_fraction']:.0%}.").replace("%", "\\%").replace("\\\\%", "\\%")


def tab_e1(inp: Inputs, style, r: dict) -> None:
    plan, cells = r["plan"], r["cells"]
    copied, swept = plan.layer_rules
    layer = cells.groupby("layer_rule")["layer"].first()
    layers = r["layer_family"].set_index("comparison")
    body = []
    for estimator in plan.estimators:
        rows = cells[cells["estimator"] == estimator].set_index("layer_rule")
        test = layers.loc[f"{swept} - {copied} ({estimator})"]
        body.append(" & ".join([tt(estimator), ci(rows.loc[copied, "auroc"], rows.loc[copied, "auroc_low"], rows.loc[copied, "auroc_high"]),
                                ci(rows.loc[swept, "auroc"], rows.loc[swept, "auroc_low"], rows.loc[swept, "auroc_high"]),
                                num(rows.loc[swept, "selectivity"]),
                                ci(test.median_diff, test.ci_low, test.ci_high, sign=True), pval(test.p_holm)]) + r" \\")
    eta, g = r["eta"], r["gap"]
    body += [r"\midrule",
             f"\\multicolumn{{6}}{{l}}{{$\\eta^2$: estimator {eta['estimator']:.3f}, layer rule {eta['layer_rule']:.3f}, "
             f"interaction {eta['layer_rule:estimator']:.3f}, concept {eta['concept']:.3f}.}} \\\\",
             f"\\multicolumn{{6}}{{l}}{{Gap \\texttt{{mm}} (copied) $\\rightarrow$ \\texttt{{cvlr}} (swept) {num(g['gap'])}: "
             f"closed by the estimator alone {g['estimator_fraction']:.0%}, by the layer alone "
             f"{g['layer_fraction']:.0%}.}} \\\\".replace("%", "\\%")]
    write_tex("tab_E1", "E1: concept-mean test AUROC [95% CI over concepts]; swept - copied = median paired difference [95% CI], "
              "Wilcoxon over concepts, Holm over the 4 estimators.", "lccccc",
              [" & \\multicolumn{2}{c}{AUROC on test [95\\% CI]} & Selectivity & \\multicolumn{2}{c}{swept $-$ copied} \\\\",
               r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
               f"Estimator & copied (L{layer[copied]}) & swept (L{layer[swept]}) & swept & median diff [95\\% CI] & $p_\\mathrm{{Holm}}$ \\\\"],
              body, style)


# --------------------------------------------------------------------------------------------- E2
def e2_results(inp: Inputs) -> dict:
    cfg = inp.cfg
    ctx = e2.Context(cfg, e2.E2Plan.from_config(cfg))
    metrics = inp.experiment("E2")
    parts, problems = e2.analyse(metrics, ctx)
    for family in (*parts["trap"].values(), *parts["strength"].values()):
        checked(family, cfg)
    return {"ctx": ctx, "parts": parts, "metrics": metrics, "problems": problems,
            "seeds": sorted(metrics["seed"].unique())}


def fig_e2(inp: Inputs, style, r: dict) -> str:
    ctx, metrics, fpr = r["ctx"], r["metrics"], r["parts"]["fpr"]
    rules = ctx.trap_rules
    figure, axes = plt.subplots(1, len(rules), figsize=(float(style.text_width_in), 2.7), sharey=True)
    rng = np.random.default_rng(0)
    for index, (axis, rule) in enumerate(zip(np.atleast_1d(axes), rules)):
        for k, estimator in enumerate(ctx.estimators):
            for split, offset in ((ctx.thr, -0.19), (ctx.fit, 0.19)):
                values = e2.concept_values(metrics, "achieved_fpr", ctx.fpr_where(ctx.layer_rule, estimator, rule, split))
                values = values.clip(lower=1e-3)
                x = k + offset + rng.uniform(-0.07, 0.07, values.size)
                color = str(style.splits[split])
                axis.scatter(x, values, s=6, alpha=0.45, color=color, linewidths=0, zorder=2)
                axis.plot([k + offset - 0.13, k + offset + 0.13], [values.median()] * 2, color=color, linewidth=2.2,
                          solid_capstyle="butt", zorder=3)
        axis.axhline(ctx.target, color=str(style.reference_line), linestyle="--", linewidth=0.9, zorder=1)
        log_fpr_axis(axis, [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5], 1e-3, 0.65)
        axis.set_xticks(range(len(ctx.estimators)), ctx.estimators)
        axis.grid(axis="x", visible=False)
        axis.set_title(f"threshold rule {rule}")
        panel_label(axis, "ab"[index])
    np.atleast_1d(axes)[0].set_ylabel("achieved FPR on test (log)")
    handles = [Line2D([], [], color=str(style.splits[ctx.thr]), linewidth=2.2, label="θ set on the separate thr split"),
               Line2D([], [], color=str(style.splits[ctx.fit]), linewidth=2.2, label="θ set on the fitting data (fit split)"),
               Line2D([], [], color=str(style.reference_line), linestyle="--", linewidth=0.9, label=f"target FPR {ctx.target:g}")]
    figure.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    figure.tight_layout()
    save(figure, "fig_E2_trap", style)
    pct = fpr[fpr["rule"] == ctx.primary].set_index("estimator")
    ratios = ", ".join(f"\\texttt{{{e}}} {pct.loc[e, 'inflation_ratio']:.1f}$\\times$" for e in ctx.estimators)
    return (f"E2: the calibration trap on {MODEL_NAMES[MAIN_MODEL]}, swept layer, {int(fpr['n'].iloc[0])} MWE concepts, "
            f"{len(r['seeds'])} seeds, target FPR {ctx.target:g} (dashed). Each dot is one concept (mean over seeds) on the "
            f"test split; bars are medians. Blue: threshold set on the separate thr split; red: set on the data the probe "
            f"was fitted on. Mean achieved FPR, fit relative to thr, rule \\texttt{{{ctx.primary}}}: {ratios}. "
            f"Values below 0.001 (no false positive among the test negatives) are drawn at 0.001.")


def tab_e2(inp: Inputs, style, r: dict) -> None:
    ctx, parts = r["ctx"], r["parts"]
    fpr = parts["fpr"]
    body = []
    for rule in ctx.trap_rules:
        trap = parts["trap"][rule].set_index("comparison")
        body.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{threshold rule {tt(rule)}}}}} \\\\")
        for estimator in ctx.estimators:
            row = fpr[(fpr["rule"] == rule) & (fpr["estimator"] == estimator)].iloc[0]
            test = trap.loc[f"{estimator}: fit - thr"]
            body.append(" & ".join([tt(estimator), num(row.mean_thr), num(row.mean_fit), f"{row.inflation_ratio:.1f}$\\times$",
                                    ci(test.median_diff, test.ci_low, test.ci_high, sign=True), pval(test.p_holm)]) + r" \\")
    write_tex("tab_E2", "E2: mean achieved FPR on test over concepts; fit - thr = median paired difference [95% CI], Wilcoxon "
              "over concepts, Holm over the 4 estimators per rule.", "lccccc",
              [r" & \multicolumn{2}{c}{achieved FPR on test} & & \multicolumn{2}{c}{$\theta$ on fit $-$ on thr} \\",
               r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
               r"Estimator & $\theta$ on thr & $\theta$ on fit & ratio & median diff [95\% CI] & $p_\mathrm{Holm}$ \\"],
              body, style)


# --------------------------------------------------------------------------------------------- E3
def e3_results(inp: Inputs) -> dict:
    cfg = inp.cfg
    metrics = inp.experiment("E3")
    frames = {d: metrics[metrics["dataset"] == d] for d in E3_DATASETS}
    plans = {d: Plan.from_config(cfg, f"E3_{d}") for d in E3_DATASETS}
    curve = e3.curves(frames, plans, cfg)
    match, match_family = e3.match_table(frames["mwe"], plans["mwe"], inp.variant, cfg)
    singles = {d: e3.single_concept_table(frames[d], plans[d], inp.variant, e3.BASELINE, cfg) for d in ("tqa", "halud")}
    cost, cost_family = e3.copied_cost(frames["mwe"], plans["mwe"], cfg)
    cost_tqa, _ = e3.copied_cost(frames["tqa"], plans["tqa"], cfg)
    return {"frames": frames, "plans": plans, "curve": curve, "match": match, "match_family": checked(match_family, cfg),
            "singles": singles, "cost": cost, "cost_family": checked(cost_family, cfg), "cost_tqa": cost_tqa,
            "point": e3.operating_point(frames, cfg), "seeds": sorted(metrics["seed"].unique())}


def fig_e3(inp: Inputs, style, r: dict) -> str:
    curve, plans = r["curve"], r["plans"]
    figure, axes = plt.subplots(1, len(E3_DATASETS), figsize=(float(style.text_width_in), 2.6))
    order = ["mm", "lw", "oas", "cvlr", "copylr"]
    for index, (axis, dataset) in enumerate(zip(axes, E3_DATASETS)):
        rows = curve[curve["dataset"] == dataset]
        for estimator in [e for e in order if e in set(rows["estimator"])]:
            sub = rows[rows["estimator"] == estimator].sort_values("n")
            s = est_style(style, estimator)
            axis.plot(sub["n"], sub["auroc"], linestyle=s["linestyle"], color=s["color"], marker=s["marker"], markersize=3.2,
                      markerfacecolor=s["markerfacecolor"], markeredgecolor=s["markeredgecolor"], markeredgewidth=0.7)
            axis.fill_between(sub["n"], sub["low"], sub["high"], color=s["color"], alpha=0.12, linewidth=0)
        grid = list(plans[dataset].n_grid)
        axis.set_xscale("log")
        axis.set_xticks(grid, [str(n) for n in grid])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_xlabel("n training rows")
        n_concepts = r["frames"][dataset]["concept"].nunique()
        band = "95% CI over concepts" if n_concepts > 1 else "± SD over seeds"
        axis.set_title(f"{DATASET_NAMES[dataset]} ({n_concepts} concept{'s' if n_concepts > 1 else ''})")
        axis.text(0.98, 0.03, f"band: {band}", transform=axis.transAxes, ha="right", va="bottom", fontsize=6.5, color="#555555")
        wide = rows.pivot_table(index="n", columns="estimator", values="auroc")
        gap = wide["cvlr"] - wide[inp.variant]
        if dataset == "mwe":  # finding: the closed form matches the tuned baseline on persona concepts
            axis.text(0.97, 0.6, f"{inp.variant} within {gap.abs().max():.3f}\nof cvlr at every n", transform=axis.transAxes,
                      ha="right", va="center", fontsize=6.8, color=est_style(style, inp.variant)["color"])
        if dataset == "halud":  # finding: on HaluEval the gap grows with n
            for n in (grid[0], grid[-1]):
                x_at = n * 1.12
                axis.annotate("", xy=(x_at, wide.loc[n, "cvlr"]), xytext=(x_at, wide.loc[n, inp.variant]),
                              arrowprops={"arrowstyle": "<->", "color": "#333333", "linewidth": 0.8,
                                          "shrinkA": 0, "shrinkB": 0})
                if n == grid[-1]:
                    axis.text(x_at * 1.06, (wide.loc[n, "cvlr"] + wide.loc[n, inp.variant]) / 2, f"{gap[n]:.2f}",
                              fontsize=6.8, va="center", ha="left", color="#333333")
                else:  # below the bracket, clear of the lw line
                    axis.text(x_at, wide.loc[n, inp.variant] - 0.004, f"{gap[n]:.2f}", fontsize=6.8, va="top", ha="center",
                              color="#333333")
            axis.text(0.03, 0.97, f"gap {inp.variant} → cvlr grows with n", transform=axis.transAxes, ha="left", va="top",
                      fontsize=6.8, color="#333333")
        panel_label(axis, "abc"[index])
    axes[0].set_ylabel("AUROC on test")
    handles = [Line2D([], [], markersize=4, label=str(style.estimators[e].label), **est_style(style, e)) for e in order]
    figure.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
    figure.tight_layout()
    save(figure, "fig_E3_nsweep", style)
    m = r["match"].set_index("n_target")
    return (f"E3: test AUROC against the number of training rows on {MODEL_NAMES[MAIN_MODEL]}, swept layer, "
            f"{len(r['seeds'])} seeds. Bands: 95\\% bootstrap CI over the {r['frames']['mwe']['concept'].nunique()} MWE "
            f"concepts, or $\\pm$ SD over seeds for the single-concept TruthfulQA (n up to 818) and HaluEval-Dialogue. "
            f"\\texttt{{copylr}} uses the regularisation constant copied from HaluEval-Dialogue, so it is not run there. "
            f"On MWE, \\texttt{{{inp.variant}}} $-$ \\texttt{{cvlr}} is {num(m.loc[50, 'mean_diff'], 3)} at n = 50 and "
            f"{num(m.loc[1000, 'mean_diff'], 3)} at n = 1,000. On HaluEval-Dialogue the arrows mark the gap from "
            f"\\texttt{{{inp.variant}}} to \\texttt{{cvlr}}, which grows with n (one concept, so this is an observation, "
            f"not a test).")


def tab_e3(inp: Inputs, style, r: dict) -> None:
    match, singles = r["match"].set_index("n_target"), r["singles"]
    cost = r["cost"].set_index("n")
    tqa_cost = r["cost_tqa"].set_index("n")
    t, h = singles["tqa"].set_index("n"), singles["halud"].set_index("n")
    grid = list(r["plans"]["mwe"].n_grid)
    v = tt(inp.variant)
    body = [f"\\multicolumn{{5}}{{l}}{{\\textit{{(A) {v} $-$ {tt('cvlr')} on MWE: Wilcoxon over concepts, Holm over n}}}} \\\\",
            r"n & median diff [95\% CI] & mean diff & $p_\mathrm{Holm}$ & class (Section 3.8) \\", r"\midrule"]
    for n in grid:
        row = match.loc[n]
        body.append(" & ".join([f"{n:,}", ci(row.median_diff, row.ci_low, row.ci_high, sign=True), num(row.mean_diff, 3, True),
                                pval(row.p_holm), str(row["class"])]) + r" \\")
    body += [r"\midrule",
             f"\\multicolumn{{5}}{{l}}{{\\textit{{(B) {v} $-$ {tt('cvlr')} on the one-concept datasets (mean $\\pm$ SD over "
             f"seeds, no test), and the cost}}}} \\\\",
             f"\\multicolumn{{5}}{{l}}{{\\textit{{of the copied $\\lambda$, {tt('cvlr')} $-$ {tt('copylr')}}}}} \\\\",
             r" & \multicolumn{2}{c}{" + f"{v} $-$ {tt('cvlr')}" + r"} & \multicolumn{2}{c}{cost of the copied $\lambda$} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"n & TruthfulQA & HaluEval-D & MWE [95\% CI] & TruthfulQA \\", r"\midrule"]
    footnote = False
    for n in grid:
        tqa_n = n if n in t.index else max(t.index)
        footnote = footnote or tqa_n != n
        label = f"{n:,}" if tqa_n == n else f"{n:,}$^\\dagger$"
        body.append(" & ".join([
            label, f"{num(t.loc[tqa_n, 'mean_diff'], 3, True)} $\\pm$ {num(t.loc[tqa_n, 'seed_sd'])}",
            f"{num(h.loc[n, 'mean_diff'], 3, True)} $\\pm$ {num(h.loc[n, 'seed_sd'])}",
            ci(cost.loc[n, "mean_cost"], cost.loc[n, "ci_low"], cost.loc[n, "ci_high"], sign=True),
            f"{num(tqa_cost.loc[tqa_n, 'mean_diff'], 3, True)} $\\pm$ {num(tqa_cost.loc[tqa_n, 'seed_sd'])}",
        ]) + r" \\")
    if footnote:
        body += [r"\midrule", f"\\multicolumn{{5}}{{l}}{{$^\\dagger$ TruthfulQA: n = {max(t.index)}, all its fit rows.}} \\\\"]
    write_tex("tab_E3", f"E3: (A) {inp.variant} - cvlr per n on MWE, median paired diff [95% CI], Wilcoxon over concepts, Holm over "
              "n, Section 3.8 class; (B) one-concept datasets, mean +- SD over seeds; copied-lambda cost = cvlr - copylr "
              "(MWE: mean, 95% bootstrap CI over concepts). TruthfulQA's largest n is 818.", "rcccc", [], body, style)


# --------------------------------------------------------------------------------------------- E4
def e4_results(inp: Inputs) -> dict:
    cfg = inp.cfg
    runs, cells, eta_rows, gaps, layers = {}, [], {}, [], []
    for model in E4_MODELS:
        metrics = inp.experiment("E1") if model == MAIN_MODEL else inp.experiment("E4")
        metrics = metrics[metrics["model"] == model]
        plan = Plan.from_config(cfg, e4.PLANS[model])
        runs[model] = (str(metrics["run_id"].iloc[0]), metrics)
        eta_rows[model] = eta_squared(metrics, "auroc", where={"eval_split": inp.test, "label_mode": inp.real})
        table = e1.cell_table(metrics, plan, cfg)
        cells.append(table.assign(model=model))
        gaps.append({"model": model, **e1.gap(table, plan)})
        _, layer_family = e1.comparisons(metrics, plan, cfg)
        layers.append(checked(layer_family, cfg).assign(model=model))
    record = {model: {"closed_form_variant": inp.variant} for model in E4_MODELS}
    match = e4.match_family(runs, record, cfg)
    checked(match.drop(columns=["model", "class"]), cfg)
    return {"cells": pd.concat(cells, ignore_index=True), "eta": pd.DataFrame.from_dict(eta_rows, orient="index"),
            "gaps": pd.DataFrame.from_records(gaps).set_index("model"), "layers": pd.concat(layers, ignore_index=True),
            "match": match.set_index("model"), "metrics": {model: runs[model][1] for model in E4_MODELS}}


def fig_e4(inp: Inputs, style, r: dict) -> str:
    eta, cells = r["eta"], r["cells"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(float(style.text_width_in), 2.7), gridspec_kw={"width_ratios": [1, 1.2]})
    terms = ["estimator", "layer_rule", "layer_rule:estimator", "concept", "residual"]
    labels = {"estimator": "estimator", "layer_rule": "layer rule", "layer_rule:estimator": "interaction",
              "concept": "concept", "residual": "residual"}
    x = np.arange(len(E4_MODELS))
    bottom = np.zeros(len(E4_MODELS))
    for term in terms:
        values = eta.loc[list(E4_MODELS), term].to_numpy()
        left.bar(x, values, bottom=bottom, width=0.6, color=str(style.eta_terms[term]), edgecolor="white", linewidth=0.5,
                 label=labels[term])
        for xi, (b, v) in enumerate(zip(bottom, values)):
            if term in ("estimator", "concept") and v > 0.08:
                left.text(xi, b + v / 2, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                          color="white" if term == "estimator" else "black")
        bottom += values
    left.set_xticks(x, [MODEL_NAMES[m].replace("Qwen2.5-", "") for m in E4_MODELS])
    left.set_ylim(0, 1)
    left.set_ylabel("share of variance (η²)")
    left.grid(axis="x", visible=False)
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, columnspacing=0.9, handlelength=1.0)
    panel_label(left, "a")
    # (b) the gap to the tuned baseline at each model's swept layer: mm closes it with size, the closed form never had it
    for k, other in enumerate(("mm", inp.variant)):
        values, lows, highs = [], [], []
        for model in E4_MODELS:
            metrics = r["metrics"][model]
            w = {"eval_split": inp.test, "label_mode": inp.real, "layer_rule": "swept"}
            diff = (concept_values(metrics, "auroc", {**w, "estimator": "cvlr"})
                    - concept_values(metrics, "auroc", {**w, "estimator": other}))
            interval = bootstrap_mean_ci(diff.to_numpy(), inp.cfg)
            values.append(interval.mean)
            lows.append(interval.ci_low)
            highs.append(interval.ci_high)
        s = est_style(style, other)
        values, lows, highs = map(np.asarray, (values, lows, highs))
        right.errorbar(x, values, yerr=[values - lows, highs - values], fmt=s["marker"], linestyle="-", color=s["color"],
                       markerfacecolor=s["markerfacecolor"], markeredgecolor=s["markeredgecolor"], markersize=4.5,
                       elinewidth=0.9, label=f"cvlr $-$ {other}")
        for xi, value in zip(x, values):
            right.text(xi + 0.08, value + 0.006, f"{value:.3f}", fontsize=6.5, color=s["color"],
                       va="bottom")
    right.axhline(0, color=str(style.reference_line), linewidth=0.8)
    right.set_ylim(-0.03, None)
    right.set_xticks(x, [MODEL_NAMES[m].replace("Qwen2.5-", "") for m in E4_MODELS])
    right.set_xlim(-0.4, len(E4_MODELS) - 0.4)
    right.set_xlabel("model size (Qwen2.5)")
    right.set_ylabel("AUROC gap to tuned LR (cvlr)")
    right.set_title("gap to the tuned baseline, swept layer")
    right.grid(axis="x", visible=False)
    right.legend(loc="upper right")
    panel_label(right, "b")
    figure.tight_layout(w_pad=2.0)
    save(figure, "fig_E4_scale", style)
    g = r["gaps"]
    fractions = ", ".join(f"{g.loc[m, 'estimator_fraction']:.0%}" for m in E4_MODELS).replace("%", "\\%")
    return (f"E4: E1 repeated on three Qwen2.5 sizes (0.5B, 1.5B, 7B), {int(cells['n'].iloc[0])} MWE concepts, n = 1,000, "
            f"3 seeds, AUROC on the test split. (a) share of the variance of seed-averaged test AUROC ($\\eta^2$, concept as "
            f"a blocking factor); the estimator alone closes {fractions} of the \\texttt{{mm}}-at-the-copied-layer to "
            f"\\texttt{{cvlr}}-at-the-swept-layer gap at the three sizes. (b) AUROC gap to the tuned baseline at each "
            f"model's swept layer, mean over concepts with a 95\\% bootstrap CI: difference-in-means (\\texttt{{mm}}) closes "
            f"much of its gap as the model grows, while the closed form (\\texttt{{{inp.variant}}}) stays about 0.01 behind "
            f"at every size.")


def tab_e4(inp: Inputs, style, r: dict) -> None:
    eta, g, match, layers = r["eta"], r["gaps"], r["match"], r["layers"]
    v = tt(inp.variant)
    body = [r"\multicolumn{6}{l}{\textit{(A) H1: how much of the gap the estimator explains}} \\",
            r" & $\eta^2$ estimator & $\eta^2$ layer & gap & closed by est. & copied-layer loss [95\% CI] \\",
            r"\midrule"]
    for model in E4_MODELS:
        loss = layers[(layers["model"] == model)].set_index("comparison").loc[f"swept - copied ({inp.variant})"]
        body.append(" & ".join([MODEL_NAMES[model], num(eta.loc[model, "estimator"]), num(eta.loc[model, "layer_rule"]),
                                num(g.loc[model, "gap"]), f"{g.loc[model, 'estimator_fraction']:.0%}".replace("%", "\\%"),
                                ci(loss.median_diff, loss.ci_low, loss.ci_high, sign=True)]) + r" \\")
    body += [r"\midrule",
             f"\\multicolumn{{6}}{{l}}{{\\textit{{(B) H2: {v} $-$ {tt('cvlr')} at the swept layer; Wilcoxon over concepts, "
             "Holm over models}} \\\\",
             r" & median diff [95\% CI] & mean diff & $p_\mathrm{Holm}$ & class (Section 3.8) & \\", r"\midrule"]
    for model in E4_MODELS:
        m = match.loc[model]
        body.append(" & ".join([MODEL_NAMES[model], ci(m.median_diff, m.ci_low, m.ci_high, sign=True), num(m.mean_diff, 3, True),
                                pval(m.p_holm), str(m["class"]), ""]) + r" \\")
    write_tex("tab_E4", "E4: (A) eta^2 of seed-averaged test AUROC; gap = cvlr (swept) - mm (copied); copied-layer loss = swept - "
              f"copied for {inp.variant}, median paired diff [95% CI]; (B) Section 3.8 class with margin 0.02.", "lccccc",
              [], body, style)



# --------------------------------------------------------------------------------------------- E5
def e5_results(inp: Inputs, s1: dict) -> dict:
    cfg = inp.cfg
    e5_rows = inp.experiment("E5")
    datasets = {d: e5_rows[e5_rows["dataset"] == d] for d in E3_DATASETS}
    s1_rows = inp.experiment("S1")
    models = {m: s1_rows[s1_rows["model"] == m] for m in S1_MODELS}
    swept = s1[MAIN_MODEL]["swept"]
    blocks = {m: int(cfg.models[m].blocks) for m in S1_MODELS}
    curves = {"dataset": {}, "model": {}}
    dataset_records, model_records = [], []
    for name in ("mwe", e5.HELD_OUT, "tqa", "halud"):
        frame = models[MAIN_MODEL] if name == e5.HELD_OUT else datasets[name]
        scores = e5.choice_scores(frame, cfg)
        summary = e5.summarise(name, MAIN_MODEL, scores, blocks[MAIN_MODEL], swept, cfg)
        dataset_records.append(summary)
        curves["dataset"][name] = (e5.unit_scores(scores).mean(axis=0), blocks[MAIN_MODEL], summary["best_layer"])
    for model in S1_MODELS:
        scores = e5.choice_scores(models[model], cfg)
        summary = e5.summarise(model, model, scores, blocks[model], None, cfg)
        model_records.append(summary)
        curves["model"][model] = (e5.unit_scores(scores).mean(axis=0), blocks[model], summary["best_layer"])
    _, agreement = e5.concept_agreement(e5.choice_scores(datasets["mwe"], cfg), swept, cfg)
    return {"curves": curves, "datasets": pd.DataFrame.from_records(dataset_records),
            "models": pd.DataFrame.from_records(model_records), "agreement": agreement, "swept": swept,
            "seeds": sorted(e5_rows["seed"].unique()), "concepts": datasets["mwe"]["concept"].nunique()}


def fig_e5(inp: Inputs, style, r: dict) -> str:
    figure, axes = plt.subplots(1, 2, figsize=(float(style.text_width_in), 3.2), sharey=True)
    names = {"mwe": f"MWE ({r['concepts']} concepts)", e5.HELD_OUT: "MWE (6 held-out)", "tqa": "TruthfulQA",
             "halud": "HaluEval-D"}
    colors = {"mwe": str(style.datasets.mwe), e5.HELD_OUT: str(style.datasets.mwe_held_out), "tqa": str(style.datasets.tqa),
              "halud": str(style.datasets.halud)}
    for index, (axis, axis_name) in enumerate(zip(axes, ("dataset", "model"))):
        for name, (curve, n_blocks, best) in r["curves"][axis_name].items():
            depth = curve.index.to_numpy() / n_blocks
            color = colors[name] if axis_name == "dataset" else str(style.models[name])
            label = (names[name] if axis_name == "dataset" else MODEL_NAMES[name].replace("Qwen2.5-", "Qwen "))                 + f": {best}/{n_blocks}"
            axis.plot(depth, curve.to_numpy(), color=color, linewidth=1.2, label=label)
            axis.plot(best / n_blocks, curve[best], marker="o", markersize=4, color=color, markeredgecolor="white",
                      markeredgewidth=0.6, zorder=4)
        axis.axvline(0.5, color=str(style.reference_line), linestyle=":", linewidth=0.9)
        axis.axvline(float(inp.cfg.layers.copied_layer_fraction), color=str(style.reference_line), linestyle="--", linewidth=0.9)
        axis.set_xlim(0, 1.02)
        axis.set_xlabel("relative depth (layer / number of layers)")
        axis.set_title(f"{MODEL_NAMES[MAIN_MODEL]}, three datasets" if axis_name == "dataset"
                       else "four models, 6 held-out MWE concepts")
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.4, columnspacing=1.0)
        panel_label(axis, "ab"[index])
    key = [Line2D([], [], marker="o", color="#555555", markeredgecolor="white", linestyle="none",
                  label="best layer (Section 3.9), given as layer/L"),
           Line2D([], [], color=str(style.reference_line), linestyle=":", linewidth=0.9, label="middle layer (0.5)"),
           Line2D([], [], color=str(style.reference_line), linestyle="--", linewidth=0.9, label="copied layer (0.57)")]
    figure.legend(handles=key, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    axes[0].set_ylabel("AUROC on thr (mean of lw, oas)")
    axes[0].set_ylim(0.7, 1.0)
    figure.tight_layout()
    save(figure, "fig_E5_layers", style)
    a = r["agreement"]
    return (f"E5: where the best layer sits. Score = mean of \\texttt{{lw}} and \\texttt{{oas}} AUROC on the thr split over "
            f"concepts and {len(r['seeds'])} seeds; the test split is not used. Dots: the Section 3.9 best layer (the lowest "
            f"layer within 0.005 of the maximum). Dotted line: middle layer; dashed: the copied 0.57 of depth. (a) "
            f"{MODEL_NAMES[MAIN_MODEL]} on three datasets; (b) four models on the 6 held-out MWE concepts. A per-concept "
            f"layer instead of the model's swept layer gains {num(a['loss_all_mean'], 4)} AUROC on average over "
            f"{a['concepts']} concepts.")


def tab_e5(inp: Inputs, style, r: dict) -> None:
    names = {"mwe": f"MWE ({r['concepts']} concepts)", e5.HELD_OUT: "MWE (6 held-out)", "tqa": "TruthfulQA",
             "halud": "HaluEval-Dialogue"}

    def loss(row, kind: str) -> str:
        mean, low, high = getattr(row, f"{kind}_loss"), getattr(row, f"{kind}_low"), getattr(row, f"{kind}_high")
        if "SD" in row.band:
            return f"{num(mean, 3, True)} $\\pm$ {num(high - mean)}"
        return ci(mean, low, high, sign=True)

    def line(label: str, row) -> str:
        return " & ".join([label, f"{row.best_layer}/{row.L}", num(row.relative_depth, 2), f"{row.middle_layer}",
                           loss(row, "middle"), f"{row.copied_layer}", loss(row, "copied")]) + r" \\"

    body = [f"\\multicolumn{{7}}{{l}}{{\\textit{{{MODEL_NAMES[MAIN_MODEL]}, per dataset}}}} \\\\"]
    body += [line(f"\\quad {names[row.curve]}", row) for row in r["datasets"].itertuples(index=False)]
    body.append(r"\multicolumn{7}{l}{\textit{per model, 6 held-out MWE concepts}} \\")
    body += [line(f"\\quad {MODEL_NAMES[row.curve]}", row) for row in r["models"].itertuples(index=False)]
    write_tex("tab_E5", "E5: best layer = Section 3.9 rule on thr (the plain argmax is in results/derived/E5_tables.md); loss = "
              "score at the best layer - score at the rule's layer, 95% bootstrap CI over concepts, or +- SD over seeds for "
              "one-concept datasets.", "lcccccc",
              [r" & \multicolumn{2}{c}{best layer} & \multicolumn{2}{c}{middle layer} & \multicolumn{2}{c}{copied layer (0.57 L)} \\",
               r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
               r"Curve & layer/L & depth & layer & loss & layer & loss \\"],
              body, style)


# --------------------------------------------------------------------------------------------- E6
def e6_results(inp: Inputs) -> dict:
    cfg = inp.cfg
    plan = E6Plan.from_config(cfg)
    metrics = inp.experiment("E6")
    auroc = e6.per_seed(metrics, plan, False, AUROC)
    fpr = e6.per_seed(metrics, plan, True, "achieved_fpr")
    recall = e6.per_seed(metrics, plan, True, "recall_at_target")
    return {"plan": plan, "auroc": auroc, "fpr": fpr, "recall": recall, "table": e6.summary(auroc, fpr, recall, plan),
            "tests": e6.loss_tests(auroc, plan, cfg), "problems": e6.acceptance(metrics, plan, cfg)}


def fig_e6(inp: Inputs, style, r: dict) -> str:
    plan, target = r["plan"], float(inp.cfg.thresholds.target_fpr)
    pairs = list(plan.pairs)
    figure, axes = plt.subplots(2, len(pairs), figsize=(float(style.text_width_in), 4.0), sharex=True)
    estimators = list(plan.estimators)
    for column, pair in enumerate(pairs):
        src, tgt = pair.source.dataset, pair.target.dataset
        for row, (frame, label) in enumerate(((r["auroc"], "AUROC on test"), (r["fpr"], "achieved FPR on test (log)"))):
            axis = axes[row, column]
            for k, estimator in enumerate(estimators):
                sub = frame[(frame["source"] == src) & (frame["estimator"] == estimator)]
                s = est_style(style, estimator)
                values = {side: sub[side].clip(lower=1e-3) if row else sub[side] for side in ("in", "out")}
                means = {side: values[side].mean() for side in values}
                sds = {side: values[side].std() for side in values}
                axis.plot([k - 0.15, k + 0.15], [means["in"], means["out"]], color=s["color"], linewidth=1.0, zorder=2)
                axis.errorbar(k - 0.15, means["in"], yerr=sds["in"], fmt=s["marker"], color=s["color"], markerfacecolor="white",
                              markeredgecolor=s["color"], markersize=5, elinewidth=0.8, zorder=3)
                axis.errorbar(k + 0.15, means["out"], yerr=sds["out"], fmt=s["marker"], color=s["color"],
                              markerfacecolor=s["color"], markeredgecolor=s["color"], markersize=5, elinewidth=0.8, zorder=3)
            moved = frame[frame["source"] == src].groupby("estimator")["out"].mean().reindex(estimators)
            best = moved.idxmax()
            k_best = estimators.index(best)
            if row == 1 and moved[best] >= 4 * target:  # the worst transferred false-alarm rate
                axis.annotate(f"{moved[best]:.2f} = {moved[best] / target:.0f}× the target", xy=(k_best + 0.15, moved[best]),
                              xytext=(k_best - 0.6, 0.55), fontsize=6.8, ha="right", va="center",
                              color=est_style(style, best)["color"],
                              arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.6})
            if row == 0 and moved[best] >= 0.6:  # the most accurate probe after transfer
                lowest = frame[(frame["source"] == src) & (frame["estimator"] == best)]["out"]
                axis.annotate("highest AUROC\nafter transfer", xy=(k_best + 0.15, lowest.mean() - lowest.std() - 0.005),
                              xytext=(k_best + 0.15, 0.515), fontsize=6.8, ha="center", va="bottom",
                              color=est_style(style, best)["color"],
                              arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.6})
            if row == 0:
                axis.axhline(0.5, color=str(style.reference_line), linestyle=":", linewidth=0.9)
                axis.set_ylim(0.45, 1.0)
                axis.set_title(f"{DATASET_NAMES[src]} → {DATASET_NAMES[tgt]}")
            else:
                axis.axhline(target, color=str(style.reference_line), linestyle="--", linewidth=0.9)
                log_fpr_axis(axis, [0.003, 0.01, 0.02, 0.05, 0.1, 0.3, 0.6], 1e-3, 0.75)
            axis.set_xticks(range(len(estimators)), estimators)
            axis.set_xlim(-0.5, len(estimators) - 0.5)
            axis.grid(axis="x", visible=False)
            if column == 0:
                axis.set_ylabel(label)
            panel_label(axis, "abcd"[row * len(pairs) + column])
    handles = [Line2D([], [], marker="o", color="#555555", markerfacecolor="white", linestyle="none", label="in distribution (source test split)"),
               Line2D([], [], marker="o", color="#555555", linestyle="none", label="transferred (target test split)"),
               Line2D([], [], color=str(style.reference_line), linestyle=":", linewidth=0.9, label="chance AUROC"),
               Line2D([], [], color=str(style.reference_line), linestyle="--", linewidth=0.9, label=f"target FPR {target:g}")]
    figure.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    figure.tight_layout(h_pad=1.0)
    save(figure, "fig_E6_transfer", style)
    t = r["table"]
    worst = t.loc[t["_fpr_target"].idxmax()]
    arrow = worst["pair"].replace("→", r"$\rightarrow$")
    return (f"E6: a probe and its threshold fitted on one dataset (left of the arrow) and applied to another, "
            f"{MODEL_NAMES[MAIN_MODEL]}, swept "
            f"layer, {len(plan.seeds)} seeds (mean $\\pm$ SD over seeds), test splits. Hollow markers: in distribution; "
            f"filled: transferred. Top: AUROC (dotted: chance). Bottom: achieved FPR with the threshold set for "
            f"{target:g} on the source thr split (dashed); values below 0.001 are drawn at 0.001. The worst transferred FPR is "
            f"{worst['_fpr_target']:.2f} (\\texttt{{{worst['estimator']}}}, {arrow}): the probe that keeps the most AUROC "
            f"after transfer is the one whose threshold fails most.")


def tab_e6(inp: Inputs, style, r: dict) -> None:
    auroc, fpr, plan = r["auroc"], r["fpr"], r["plan"]
    body = []
    for pair in plan.pairs:
        src, tgt = pair.source.dataset, pair.target.dataset
        body.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{DATASET_NAMES[src]} $\\rightarrow$ {DATASET_NAMES[tgt]}}}}} \\\\")
        for estimator in plan.estimators:
            a = auroc[(auroc["source"] == src) & (auroc["estimator"] == estimator)]
            f = fpr[(fpr["source"] == src) & (fpr["estimator"] == estimator)]
            loss = e6.bootstrap_mean_ci((a["in"] - a["out"]).to_numpy(), inp.cfg)
            body.append(" & ".join([tt(estimator), f"{num(a['in'].mean())} $\\pm$ {num(a['in'].std())}",
                                    f"{num(a['out'].mean())} $\\pm$ {num(a['out'].std())}", ci(loss.mean, loss.ci_low, loss.ci_high),
                                    f"{num(f['out'].mean())} $\\pm$ {num(f['out'].std())}"]) + r" \\")
    write_tex("tab_E6", "E6: mean +- SD over 10 seeds; loss = in-distribution - transferred AUROC, 95% bootstrap CI over seeds; "
              "achieved FPR on the target test split with theta set for 0.02 on the source thr split.", "lcccc",
              [r"Estimator & AUROC in distribution & AUROC transferred & loss [95\% CI] & FPR on target \\"], body, style)


# --------------------------------------------------------------------------------------------- GATE
def gate_results(inp: Inputs, e1r: dict) -> dict:
    cfg, spec = inp.cfg, inp.style.gate_inputs
    gates = inp.gate_file(str(spec.build))
    study = inp.gate_file(str(spec.study))
    n_axis = pd.concat([inp.gate_file(str(p)) for p in spec.n_axis], ignore_index=True)
    swept = int(e1r["cells"].set_index("layer_rule").loc["swept", "layer"].iloc[0])
    study_run = str(inp.record["gate_table_sources"]["study"])
    units = gates[gates["run_id"] != study_run]
    at_swept = units[(units["gate"] == SURFACE) | (units["layer"] == swept)]
    n_axis = n_axis[(n_axis["gate"] != SURFACE) & (n_axis["layer"] == swept)]
    classes = classify(gtb.with_n_axis(at_swept, n_axis), cfg)
    counts = sweep_counts(classes)
    # the canonical classes must agree with the frozen gate table
    frozen = inp.gate_table.drop_duplicates(["dataset", "concept", "gate"]).set_index(["dataset", "concept", "gate"])["unit_class"]
    mine = classes[classes["sweep_point"] == 0].set_index(["dataset", "concept", "gate"])["class"]
    if not frozen.sort_index().equals(mine.reindex(frozen.index).sort_index()):
        raise SystemExit("gate classes recomputed from the gate files differ from gate_table_v1.csv")
    return {"classes": classes, "counts": counts, "rates": study_rates(study, cfg), "study": study}


def fig_gate(inp: Inputs, style, r: dict) -> str:
    counts = r["counts"]
    cfg = inp.cfg
    order = [SIGNAL, RANDOM_LABEL, SURFACE]
    titles = {SIGNAL: "signal gate", RANDOM_LABEL: "random-label gate", SURFACE: "surface-feature gate"}
    n_reject = len(cfg.gates.surface.sweep_reject)
    xlabels = {SIGNAL: "cut-off: reject if AUROC below", RANDOM_LABEL: "δ: reject if shuffled AUROC > 0.5 + δ",
               SURFACE: "cut-off: reject if AUROC at least"}
    figure, axes = plt.subplots(1, 3, figsize=(float(style.text_width_in), 2.5), sharey=True)
    for index, (axis, gate) in enumerate(zip(axes, order)):
        rows = counts[counts["gate"] == gate]
        if gate == SURFACE:
            rows = rows[rows["sweep_point"] <= n_reject]
        x = rows["cutoff"] - 0.5 if gate == RANDOM_LABEL else rows["cutoff"]
        rows = rows.assign(x=x.round(4)).drop_duplicates("x").sort_values("x").reset_index(drop=True)
        positions = np.arange(len(rows))
        bottom = np.zeros(len(rows))
        for name in (TRUE, FALSE, MIXED):
            values = rows[name].to_numpy(dtype=float)
            axis.bar(positions, values, bottom=bottom, width=0.62, color=str(style.gate_classes[name]), edgecolor="white",
                     linewidth=0.5, label=f"{name} rejections")
            bottom += values
        for position, total in zip(positions, bottom):
            axis.text(position, total + 0.4, f"{int(total)}", ha="center", va="bottom", fontsize=6.5)
        canonical = int(rows.index[rows["sweep_point"] == 0][0])
        axis.get_xticklabels()
        axis.set_xticks(positions, [f"{v:g}" for v in rows["x"]])
        axis.get_xticklabels()[canonical].set_fontweight("bold")
        axis.axvspan(canonical - 0.42, canonical + 0.42, color="#f0f0f0", zorder=0, linewidth=0)
        axis.set_xlabel(xlabels[gate])
        axis.set_title(titles[gate])
        axis.grid(axis="x", visible=False)
        panel_label(axis, "abc"[index])
    axes[0].set_ylabel(f"units rejected (of {int(counts['units'].max())})")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(matplotlib.patches.Patch(color="#f0f0f0"))
    labels.append("canonical cut-off (bold)")
    figure.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    figure.tight_layout()
    save(figure, "fig_GATE_sweep", style)
    rate = r["rates"][r["rates"]["sweep_point"] == 0].iloc[0]
    return ("Gate validation in both directions (Section 5.4), Qwen2.5-1.5B, swept layer, 3 seeds, thr split. A unit is an MWE "
            "concept or a dataset. A rejection is true when every estimator at every n of E3 rejects in at least 2 of 3 "
            "seeds, false when one estimator or one seed alone rejects, mixed otherwise. Shaded, bold: the canonical "
            "cut-off, fixed before the sweep. The only true rejection is HaluEval-QA, by the surface-feature gate. On 10 known-good "
            f"concepts the random-label gate rejects {int(rate.rejections)} of {int(rate.evaluations)} repeated evaluations "
            f"(Wilson 95\\% upper bound {rate.wilson_high:.3f}).")


def tab_gates(inp: Inputs, style, r: dict) -> None:
    counts = r["counts"][r["counts"]["sweep_point"] == 0].set_index("gate")
    rate = r["rates"][r["rates"]["sweep_point"] == 0].iloc[0]
    body = []
    names = {SIGNAL: "signal (AUROC $<$ 0.65)", RANDOM_LABEL: r"random-label ($\delta$ = 0.05)",
             SURFACE: "surface (AUROC $\\geq$ 0.90)"}
    for gate in (SIGNAL, RANDOM_LABEL, SURFACE):
        c = counts.loc[gate]
        share = "--" if np.isnan(c.false_share_of_rejections) else f"{c.false_share_of_rejections:.2f}"
        body.append(" & ".join([names[gate], f"{int(c.units)}", f"{int(c.rejected_units)}", f"{int(c.true)}", f"{int(c.false)}",
                                f"{int(c.mixed)}", share, f"{c.false_rate_per_unit:.3f}"]) + r" \\")
    body += [r"\midrule",
             f"\\multicolumn{{8}}{{l}}{{Random-label gate on 10 known-good concepts (20 evaluations each): "
             f"{int(rate.rejections)} of {int(rate.evaluations)} rejected;}} \\\\",
             f"\\multicolumn{{8}}{{l}}{{false-rejection rate {rate.rate:.3f} [Wilson 95\\% CI {rate.wilson_low:.3f}, "
             f"{rate.wilson_high:.3f}].}} \\\\"]
    write_tex("tab_gates", "Gates at the canonical cut-offs, swept layer; true = every estimator at every n of E3 rejects in "
              ">= 2 of 3 seeds; false = one estimator or one seed only (Section 5.4).", "lccccccc",
              [r"Gate & units & rejected & true & false & mixed & false / rejected & false / unit \\"], body, style)


# --------------------------------------------------------------------------------------------- cost
def tab_cost(inp: Inputs, style) -> None:
    e3_rows = inp.experiment("E3")
    rows = e3_rows[(e3_rows["metric"] == "fit_seconds") & (e3_rows["label_mode"] == inp.real) & (e3_rows["dataset"] == "mwe")]
    table = rows.groupby(["estimator", "n_target"])["value"].median().unstack("n_target")
    e4_rows = inp.experiment("E4")
    big = e4_rows[(e4_rows["metric"] == "fit_seconds") & (e4_rows["label_mode"] == inp.real) & (e4_rows["model"] == "qwen7b")
                  & (e4_rows["layer_rule"] == "swept")]
    seven = big.groupby("estimator")["value"].median()
    order = ["mm", "lw", "oas", "cvlr", "copylr"]
    grid = list(table.columns)
    def seconds(value: float) -> str:
        return "$<$0.01" if value < 0.01 else f"{value:.2f}"

    body = [" & ".join([tt(e), *[seconds(table.loc[e, n]) for n in grid], seconds(seven[e]) if e in seven else "--"]) + r" \\"
            for e in order if e in table.index]
    ratio = [table.loc["cvlr", n] / table.loc[inp.variant, n] for n in grid]
    body += [r"\midrule", " & ".join([f"{tt('cvlr')} / {tt(inp.variant)}", *[f"{v:.1f}" for v in ratio],
                                      f"{seven['cvlr'] / seven[inp.variant]:.1f}"]) + r" \\"]
    write_tex("tab_cost", "Median fit seconds per probe (real labels, one CPU process with 2 BLAS threads); cvlr includes its "
              "cross-validation grid. Qwen2.5-1.5B: E3 on MWE (D = 1,536); Qwen2.5-7B: E4 at the swept layer, n = 1,000 (D = 3,584).",
              "l" + "c" * (len(grid) + 1),
              [f" & \\multicolumn{{{len(grid)}}}{{c}}{{Qwen2.5-1.5B, n training rows}} & Qwen2.5-7B \\\\",
               f"\\cmidrule(lr){{2-{len(grid) + 1}}}\\cmidrule(lr){{{len(grid) + 2}-{len(grid) + 2}}}",
               "Estimator & " + " & ".join(f"{n:,}" for n in grid) + r" & 1,000 \\"], body, style)


# --------------------------------------------------------------------------------------------- headline
def fig_headline(inp: Inputs, style, e1r: dict, e2r: dict, e6r: dict) -> str:
    """Findings 1 and 2 in one picture: AUROC barely separates the estimators, the achieved FPR does."""
    colors = {key: str(value) for key, value in style.conditions.items()}
    estimators = list(e1r["plan"].estimators)
    target = float(inp.cfg.thresholds.target_fpr)
    cells = e1r["cells"][e1r["cells"]["layer_rule"] == "swept"].set_index("estimator")
    ctx = e2r["ctx"]
    fpr = e2r["parts"]["fpr"]
    fpr = fpr[fpr["rule"] == ctx.primary].set_index("estimator")
    source = "halud"
    auroc6 = e6r["auroc"][e6r["auroc"]["source"] == source].groupby("estimator")["out"].agg(["mean", "std"])
    fpr6 = e6r["fpr"][e6r["fpr"]["source"] == source].groupby("estimator")["out"].agg(["mean", "std"])
    target_name = DATASET_NAMES[[p.target.dataset for p in e6r["plan"].pairs if p.source.dataset == source][0]]
    figure, (left, right) = plt.subplots(1, 2, figsize=(float(style.text_width_in), 2.9),
                                         gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(len(estimators))
    offsets = {"thr": -0.2, "fit": 0.0, "transfer": 0.2}

    # (a) AUROC: what papers report. It does not depend on the threshold, so one value serves both MWE rows of (b).
    a = cells.loc[estimators]
    left.errorbar(x - 0.1, a["auroc"], yerr=[a["auroc"] - a["auroc_low"], a["auroc_high"] - a["auroc"]], fmt="o",
                  color=colors["thr"], markersize=5, elinewidth=0.9, label="in distribution (MWE)")
    t = auroc6.loc[estimators]
    left.errorbar(x + 0.1, t["mean"], yerr=t["std"], fmt="s", color=colors["transfer"], markersize=4.5, elinewidth=0.9,
                  label="transferred")
    strong = a.loc[[e for e in estimators if e != "mm"], "auroc"]
    left.annotate(f"within {strong.max() - strong.min():.2f}", xy=(2, strong.max() + 0.012), ha="center", va="bottom",
                  fontsize=7, color=colors["thr"])
    left.plot([0.9, 3.1], [strong.max() + 0.01] * 2, color=colors["thr"], linewidth=0.8)
    left.axhline(0.5, color=str(style.reference_line), linestyle=":", linewidth=0.9)
    left.set_ylim(0.44, 1.04)
    left.set_xticks(x, estimators)
    left.set_xlim(-0.5, len(estimators) - 0.5)
    left.grid(axis="x", visible=False)
    left.set_ylabel("AUROC on test")
    left.set_title("what is usually reported: ranking (AUROC)")
    panel_label(left, "a")

    # (b) the achieved FPR when the threshold promises 2%.
    rows = [
        ("thr", fpr["mean_thr"], fpr["mean_thr_low"], fpr["mean_thr_high"], "o", "θ on a separate split (MWE)"),
        ("fit", fpr["mean_fit"], fpr["mean_fit_low"], fpr["mean_fit_high"], "^", "θ on the fitting data (MWE)"),
        ("transfer", fpr6["mean"], fpr6["mean"] - fpr6["std"], fpr6["mean"] + fpr6["std"], "s",
         f"fitted on {DATASET_NAMES[source]}, applied to {target_name}"),
    ]
    for key, mean, low, high, marker, label in rows:
        mean, low, high = (series.loc[estimators].clip(lower=1e-3) for series in (mean, low, high))
        xs = x + offsets[key]
        right.errorbar(xs, mean, yerr=[mean - low, high - mean], fmt=marker, color=colors[key], markersize=5,
                       elinewidth=0.9, label=label)
        if key != "thr":
            for xi, value in zip(xs, mean):
                if value >= 4 * target:
                    left_side = key == "fit"
                    right.text(xi + (-0.07 if left_side else 0.07), value, f"{value / target:.0f}×", fontsize=6.5,
                               color=colors[key], va="center", ha="right" if left_side else "left")
    right.axhline(target, color=str(style.reference_line), linestyle="--", linewidth=0.9)
    right.text(len(estimators) - 0.45, target * 0.83, f"promised {target:g}", ha="right", va="top", fontsize=6.5,
               color=str(style.reference_line))
    right.set_yscale("log")
    right.yaxis.set_major_locator(FixedLocator([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]))
    right.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    right.yaxis.set_minor_locator(NullLocator())
    right.set_ylim(0.004, 0.7)
    right.set_xticks(x, estimators)
    right.set_xlim(-0.5, len(estimators) - 0.5)
    right.grid(axis="x", visible=False)
    right.set_ylabel("achieved FPR on test (log)")
    right.set_title("what a monitor needs: the false-alarm rate")
    panel_label(right, "b")
    handles = [Line2D([], [], marker=m, color=colors[k], linestyle="none", markersize=5, label=lab)
               for k, _, _, _, m, lab in rows]
    figure.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), columnspacing=1.2)
    figure.tight_layout(w_pad=2.0)
    save(figure, "fig_headline", style)
    worst_fit = fpr["mean_fit"].loc[estimators].idxmax()
    worst_moved = fpr6["mean"].loc[estimators].idxmax()
    return (f"Similar AUROC, very different false-alarm rates. {MODEL_NAMES[MAIN_MODEL]}, swept layer. (a) Concept-mean "
            f"test AUROC on the {int(a['n'].iloc[0])} MWE concepts (95\\% CI over concepts, {len(e1r['seeds'])} seeds), and "
            f"the AUROC of probes fitted on {DATASET_NAMES[source]} and applied to {target_name} (mean $\\pm$ SD over "
            f"{len(e6r['plan'].seeds)} seeds). (b) Achieved false-positive rate on the test split when the threshold is set "
            f"for {target:g} (rule \\texttt{{{ctx.primary}}}): on a separate split, on the probe's own fitting data, and "
            f"carried to another dataset. Labels give the multiple of the promised rate. The threshold does not change "
            f"AUROC, so the two MWE settings share panel (a)'s value. Fitting-data thresholds miss most for "
            f"\\texttt{{{worst_fit}}} ({fpr.loc[worst_fit, 'mean_fit']:.2f}); after transfer the most accurate probe, "
            f"\\texttt{{{worst_moved}}}, misses most ({fpr6.loc[worst_moved, 'mean']:.2f}).")


# --------------------------------------------------------------------------------------------- driver
def write_captions(captions: dict[str, str], style) -> None:
    path = ROOT / str(style.captions_file)
    existing = {}
    if path.exists():
        for block in path.read_text(encoding="utf-8").split("\n\\newcommand")[1:]:
            name = block.split("}", 1)[0].lstrip("{\\")
            existing[name] = "\\newcommand" + block.rstrip("\n")
    for key, text in captions.items():
        name = f"caption{CAPTION_NAMES[key]}"
        existing[name] = f"\\newcommand{{\\{name}}}{{{text}}}"
    lines = ["% Figure captions, generated by scripts/make_figures.py (T24). Use \\caption{\\captionEOne} etc.",
             "% Every caption states the concepts, seeds and split, as the plan requires.", ""]
    lines += [existing[name] for name in sorted(existing)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(ROOT).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(root=ROOT)
    style_cfg = OmegaConf.load(ROOT / "configs" / "figures.yaml")
    style = style_cfg.figures
    apply_style(style)
    inp = Inputs(cfg, style_cfg)
    print(f"frozen file verified: {inp.record['sha256']} ({inp.record['n_rows']} rows)")
    only, captions = set(args.only), {}
    s1 = s1_curves(inp)
    if "S1" in only:
        captions["S1"] = fig_s1(inp, style)
    e1r = e1_results(inp) if only & {"E1", "GATE", "HEAD"} else None
    e2r = e2_results(inp) if only & {"E2", "HEAD"} else None
    e6r = e6_results(inp) if only & {"E6", "HEAD"} else None
    if "HEAD" in only:
        captions["HEAD"] = fig_headline(inp, style, e1r, e2r, e6r)
    if "E1" in only:
        captions["E1"] = fig_e1(inp, style, e1r)
        tab_e1(inp, style, e1r)
    if "E2" in only:
        captions["E2"] = fig_e2(inp, style, e2r)
        tab_e2(inp, style, e2r)
    if "E3" in only:
        r = e3_results(inp)
        captions["E3"] = fig_e3(inp, style, r)
        tab_e3(inp, style, r)
    if "E4" in only:
        r = e4_results(inp)
        captions["E4"] = fig_e4(inp, style, r)
        tab_e4(inp, style, r)
    if "E5" in only:
        r = e5_results(inp, s1)
        captions["E5"] = fig_e5(inp, style, r)
        tab_e5(inp, style, r)
    if "E6" in only:
        captions["E6"] = fig_e6(inp, style, e6r)
        tab_e6(inp, style, e6r)
    if "GATE" in only:
        r = gate_results(inp, e1r)
        captions["GATE"] = fig_gate(inp, style, r)
        tab_gates(inp, style, r)
    if "COST" in only:
        tab_cost(inp, style)
    write_captions(captions, style)


if __name__ == "__main__":
    main()
