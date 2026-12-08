"""E8 figure: the closed-form probe along the whole shrinkage axis.

    python scripts/plot_shrinkage.py

Reads results/shrinkage (the per-cell files of scripts/shrinkage_sweep.py and the CSV files of
scripts/analyse_shrinkage.py); E8 is not part of the frozen results file, so this figure is not made by
scripts/make_figures.py. It uses that script's style and writes the figure next to the other figures and
its caption to the file named in configs/shrinkage.yaml.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import make_figures as mf  # noqa: E402
from probepipe.config.loader import load_config  # noqa: E402

CELL = ["model", "dataset", "layer", "family"]
ONE_CONCEPT = "one concept"
TUNED, FORMULA = "cvlr", "oas"
TUNED_X = 5.0  # where the tuned probe is drawn, to the right of λ = 1
LAMBDA_TICKS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
LAMBDA_LABELS = ["0.0001", "0.001", "0.01", "0.1", "1\n(= mm)"]
FPR_TICKS = [0.02, 0.05, 0.1, 0.2, 0.5]


def formula_lambda(folder: Path, groups: dict[str, str]) -> pd.Series:
    """Median over concepts and seeds of the λ the OAS formula chose, per cell, family and n."""
    fits = pd.concat([pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))], ignore_index=True)
    fits = fits[fits["estimator"] == FORMULA].copy()
    one = fits.groupby(["model", "dataset"])["concept"].transform("nunique") == 1
    fits["family"] = [ONE_CONCEPT if single else groups[concept] for single, concept in zip(one, fits["concept"], strict=True)]
    return fits.groupby([*CELL, "n_target"])["lam"].median()


def curve_label(curve, style, concepts: int) -> str:
    if curve.family == ONE_CONCEPT:
        return f"{mf.DATASET_NAMES[str(curve.dataset)]} (layer {int(curve.layer)})"
    return f"{style.families[str(curve.family)].label} ({concepts} concepts, layer {int(curve.layer)})"


def curve_color(curve, style) -> str:
    if curve.family == ONE_CONCEPT:
        return str(style.datasets[str(curve.dataset)])
    return str(style.families[str(curve.family)].color)


def main() -> None:
    cfg = load_config(root=ROOT)
    style = OmegaConf.load(ROOT / "configs" / "figures.yaml").figures
    spec = OmegaConf.load(ROOT / "configs" / "shrinkage.yaml").shrinkage
    folder = ROOT / str(spec.out_dir)
    groups = {str(entry.name): str(entry.group) for entry in cfg.concepts.entries}
    summary, curves = pd.read_csv(folder / "summary.csv"), pd.read_csv(folder / "lambda_curves.csv")
    chosen = formula_lambda(folder, groups)
    fixed, target = float(spec.primary_lambda), float(cfg.thresholds.target_fpr)
    mf.apply_style(style)
    figure, (left, right) = plt.subplots(1, 2, figsize=(float(style.text_width_in), 2.9))
    handles, facts = [], []
    for curve in spec.figure.curves:
        key = (str(curve.model), str(curve.dataset), int(curve.layer), str(curve.family))
        rows = curves[(curves[CELL] == list(key)).all(axis=1)]
        rows = rows[rows["n"] == rows["n"].max()].sort_values("lam")
        means = summary[(summary[CELL] == list(key)).all(axis=1) & (summary["n"] == rows["n"].max())].set_index("estimator")
        color, lam = curve_color(curve, style), float(chosen[(*key, int(rows["n"].max()))])
        label = curve_label(curve, style, int(means.loc[FORMULA, "concepts"]))
        for axis, metric in ((left, "recall"), (right, "fpr_fit")):
            axis.plot(rows["lam"], rows[metric], color=color, linewidth=1.5, marker="o", markersize=2.6, zorder=3)
            axis.plot([lam], [means.loc[FORMULA, metric]], linestyle="none", marker="D", markersize=6.5, markerfacecolor="white",
                      markeredgecolor=color, markeredgewidth=1.4, zorder=5)
            if pd.notna(means.loc[TUNED, metric]):
                axis.plot([TUNED_X], [means.loc[TUNED, metric]], linestyle="none", marker="^", markersize=6, color=color, zorder=5)
        handles.append(Line2D([], [], color=color, linewidth=1.5, marker="o", markersize=2.6, label=label))
        best = rows.loc[rows["recall"].idxmax()]
        at_fixed = rows[rows["lam"] == fixed].iloc[0]
        facts.append({"label": label, "formula": lam, "best": float(best["lam"]), "fixed_recall": float(at_fixed["recall"]),
                      "oas_recall": float(means.loc[FORMULA, "recall"]), "tuned_recall": float(means.loc[TUNED, "recall"])})
    for axis in (left, right):
        axis.set_xscale("log")
        axis.set_xlim(LAMBDA_TICKS[0] / 1.6, TUNED_X * 2.2)
        axis.xaxis.set_major_locator(FixedLocator([*LAMBDA_TICKS, TUNED_X]))
        axis.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([*LAMBDA_LABELS, "tuned\n(cvlr)"]))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.axvline(fixed, color=str(style.reference_line), linestyle="--", linewidth=0.9, zorder=1)
        axis.axvline(2.2, color="#bbbbbb", linewidth=0.6, zorder=1)
        axis.set_xlabel("shrinkage λ of the closed-form probe")
    left.set_ylim(0.0, 1.0)
    left.set_ylabel("recall at 2% FPR on test")
    left.set_title("what the probe catches")
    left.text(fixed * 1.15, 0.03, f"fixed λ = {fixed:g}", fontsize=7, ha="left", va="bottom", color=str(style.reference_line))
    mf.panel_label(left, "a")
    mf.log_axis(right, FPR_TICKS, target / 1.35, 0.75)
    right.axhline(target, color=str(style.reference_line), linestyle=":", linewidth=0.9, zorder=1)
    right.text(LAMBDA_TICKS[0], target * 1.06, f"promised FPR {target:g}", fontsize=7, ha="left", va="bottom",
               color=str(style.reference_line))
    right.set_ylabel("real FPR on test (log)")
    right.set_title("false alarms, threshold set on the fitting rows")
    mf.panel_label(right, "b")
    marks = [Line2D([], [], linestyle="none", marker="D", markersize=6, markerfacecolor="white", markeredgecolor="#555555",
                    markeredgewidth=1.3, label="where the OAS formula lands"),
             Line2D([], [], linestyle="none", marker="^", markersize=6, color="#555555", label="tuned probe (cvlr)")]
    figure.legend(handles=[*handles, *marks], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12), columnspacing=1.6)
    figure.tight_layout(w_pad=1.8)
    mf.save(figure, str(spec.figure.name), style)
    seeds, model = len(spec.seeds), mf.MODEL_NAMES[str(spec.figure.curves[0].model)]
    parts = "; ".join(f"{f['label']}: formula λ {f['formula']:.2g}, recall {f['oas_recall']:.2f} with the formula, "
                      f"{f['fixed_recall']:.2f} at λ = {fixed:g}, {f['tuned_recall']:.2f} tuned, best at λ = {f['best']:g}"
                      for f in facts)
    caption = (f"E8: the closed-form probe along the whole shrinkage axis. {model}, largest n, {seeds} seeds, test split, means "
               f"over concepts; the rows are confirmation rows, not the cell on which λ = {fixed:g} was chosen. Lines: the "
               f"probe of Eq.~(1) refitted at {len(spec.lambda_grid)} values of λ, from almost plain LDA (left) to the "
               f"mass-mean probe (λ = 1). Diamonds: where the OAS formula puts the probe. Triangles: the tuned logistic "
               f"regression. Dashed line: the fixed λ = {fixed:g}. (a) Recall at a 2\\% false-positive rate, threshold on the "
               f"thr split. (b) The false-positive rate on test when the threshold is set on the fitting rows (dotted: the "
               f"promise; the tuned probe was measured this way on MWE only). {parts}. The best λ is read off test data.")
    caption = caption.replace("λ", "$\\lambda$").replace("%", "\\%").replace("\\\\%", "\\%")
    out = ROOT / str(spec.figure.caption_file)
    out.write_text("% Written by scripts/plot_shrinkage.py; do not edit.\n"
                   f"\\newcommand{{\\captionEEight}}{{{caption}}}\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
