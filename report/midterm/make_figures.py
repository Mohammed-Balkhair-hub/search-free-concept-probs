"""Midterm report figures, drawn from the committed derived tables (no run folder needed).

    python report/midterm/make_figures.py

- figures/fig_e3_nsweep.pdf: test AUROC against n per estimator on mwe, tqa, halud
  (results/derived/E3_tables.md, "Bands of the figure"; the same numbers as
  scripts/analyse_E3.py's fig_E3_nsweep, redrawn for one-column grayscale print);
- figures/fig_e2_trap.pdf: achieved test FPR with θ set on thr vs on fit, rule pct
  (results/derived/E2_tables.md; the numbers of scripts/analyse_E2.py's fig_E2_trap).

Colours are the Okabe-Ito colour-blind-safe palette; every series also differs by
marker, line style or hatching, so the figures still read when printed in grey.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_numbers import DERIVED, fixed, num, table

OUT = Path(__file__).resolve().parent / "figures"
STYLE = {
    "mm": dict(color="#999999", marker="v", linestyle=":", label="mass-mean (mm)"),
    "oas": dict(color="#0072B2", marker="o", linestyle="-", label="closed form (oas)"),
    "cvlr": dict(color="#D55E00", marker="s", linestyle="--", label="tuned LR (cvlr)"),
    "copylr": dict(color="#009E73", marker="^", linestyle="-.", label=r"copied $\lambda$ (copylr)"),
}
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42})


def e3() -> None:
    bands = table(DERIVED / "E3_tables.md", "Bands of the figure")
    bands["n_num"] = bands.n.astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.75), sharey=False)
    titles = {"mwe": "MWE persona (40 concepts)", "tqa": "TruthfulQA (1 concept)", "halud": "HaluEval-D (1 concept)"}
    for ax, ds in zip(axes, ("mwe", "tqa", "halud")):
        d = bands[bands.dataset == ds]
        for est, style in STYLE.items():
            s = d[d.estimator == est].sort_values("n_num")
            if s.empty:
                continue
            x = s.n_num.to_numpy()
            y = s.auroc.map(num).to_numpy()
            ax.plot(x, y, markersize=3, linewidth=0.9, **style)
            ax.fill_between(x, s.low.map(num), s.high.map(num), color=style["color"], alpha=0.15, linewidth=0)
        ax.set_xscale("log")
        last = 818 if ds == "tqa" else 1000
        ax.set_xticks([50, 100, 250, 500, last])
        ax.set_xticklabels(["50", "100", "250", "500", str(last)])
        ax.minorticks_off()
        ax.set_title(titles[ds], fontsize=7)
        ax.set_xlabel("training rows n")
        ax.grid(alpha=0.3, linewidth=0.4)
    axes[0].set_ylabel("test AUROC")
    # One shared legend above the panels, so it never covers a curve.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "fig_e3_nsweep.pdf")
    plt.close(fig)


def e2() -> None:
    fpr = table(DERIVED / "E2_tables.md", "Achieved FPR on test")
    fpr = fpr[fpr.rule == "pct"].set_index("estimator")
    order = ["mm", "lw", "oas", "cvlr"]
    fig, ax = plt.subplots(figsize=(3.3, 1.4))
    width = 0.38
    for i, est in enumerate(order):
        r = fpr.loc[est]
        for j, (col, lo, hi, face, hatch, label) in enumerate(
            [("mean_thr", "mean_thr_low", "mean_thr_high", "#56B4E9", "", r"$\theta$ on separate split (thr)"),
             ("mean_fit", "mean_fit_low", "mean_fit_high", "#E69F00", "////", r"$\theta$ on fitting data (fit)")]
        ):
            y = num(r[col])
            err = [[y - num(r[lo])], [num(r[hi]) - y]]
            ax.bar(i + (j - 0.5) * width, y, width, color=face, edgecolor="black", linewidth=0.5, hatch=hatch,
                   yerr=err, capsize=1.5, error_kw={"linewidth": 0.5}, label=label if i == 0 else None)
            ax.text(i + (j - 0.5) * width, num(r[hi]) + 0.008, fixed(y, 3), ha="center", fontsize=5.5)
    ax.axhline(0.02, color="black", linewidth=0.6, linestyle="--", label="target FPR 0.02")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("achieved FPR on test")
    ax.set_ylim(0, 0.43)
    ax.set_xlim(-0.65, 3.65)
    ax.legend(fontsize=5.5, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.3, linewidth=0.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_e2_trap.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    e3()
    e2()
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
