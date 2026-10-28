"""Task T11 figure draft `fig_S1_sweep.pdf`: mean thr AUROC vs layer per estimator, one panel per model.

    python scripts/plot_layer_sweep.py
    python scripts/plot_layer_sweep.py --out report/figures/draft/fig_S1_sweep.pdf

Reads only `results/derived/layer_choice.json` (its per-layer table is the mean
over held-out concepts and seeds). The swept layer is marked by a solid line,
the copied layer (`copied_layer_fraction` × L) by a dashed one. This is the
week-8 draft; T24 renders the final figure from the frozen file.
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

from probepipe.config.loader import load_config, repo_root
from probepipe.splits import copied_layer

DEFAULT_OUT = "report/figures/draft/fig_S1_sweep.pdf"
PANEL_INCHES = (4.2, 3.2)
STYLES = {"mm": ("#7f7f7f", ":"), "lw": ("#1f77b4", "-"), "oas": ("#d62728", "-")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=None, help="layer-choice file (default: pipeline.layer_choice_file)")
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    path = Path(args.file) if args.file else root / str(cfg.pipeline.layer_choice_file)
    record = json.loads(path.read_text(encoding="utf-8"))
    models = sorted(record, key=lambda name: record[name]["n_blocks"], reverse=True)
    width, height = PANEL_INCHES
    figure, axes = plt.subplots(1, len(models), figsize=(width * len(models), height), squeeze=False)
    for axis, model in zip(axes[0], models):
        entry = record[model]
        table = entry["mean_auroc_by_layer"]
        layers = sorted(int(layer) for layer in table)
        for estimator in cfg.layers.selection_estimators:
            color, style = STYLES[str(estimator)]
            values = [table[str(layer)][str(estimator)] for layer in layers]
            axis.plot(layers, values, style, color=color, label=str(estimator), marker=".")
        axis.axvline(entry["layer"], color="black", linewidth=1, label=f"swept ({entry['layer']})")
        copied = copied_layer(cfg, int(entry["n_blocks"]))
        axis.axvline(copied, color="black", linewidth=1, linestyle="--", label=f"copied ({copied})")
        axis.set_title(f"{model} (L = {entry['n_blocks']}), variant {entry['closed_form_variant']}")
        axis.set_xlabel("layer")
        axis.set_ylabel("mean AUROC on thr")
        axis.grid(alpha=0.3)
        axis.legend(fontsize="small", loc="lower right")
    figure.suptitle(
        f"S1 layer sweep: {len(record[models[0]]['held_out_concepts'])} held-out MWE concepts, "
        f"{len(record[models[0]]['seeds'])} seeds"
    )
    figure.tight_layout()
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    figure.savefig(out.with_suffix(".png"), dpi=150)
    print(f"wrote {out.relative_to(root).as_posix()}")


if __name__ == "__main__":
    main()
