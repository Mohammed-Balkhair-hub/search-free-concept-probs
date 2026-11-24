"""Final report: the table and the numbers of the fixed-shrinkage experiment (E8).

Used by build_numbers.py. Reads summary.csv, paired.csv, verdicts.csv and lambda_curves.csv, written by
scripts/analyse_shrinkage.py. A value is for the largest n of its cell unless its name says Fifty.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
MODEL_LABELS = {"qwen0.5b": "0.5B", "qwen1.5b": "1.5B", "qwen7b": "7B"}
DATASET_LABELS = {"mwe": "MWE", "tqa": "TruthfulQA", "halud": "HaluEval-D"}
FAMILY_LABELS = {"persona": "persona", "advanced-ai-risk": "AI-risk", "one concept": "one concept"}
FIXED = "fixed λ"
CELL = ["model", "dataset", "layer", "family"]
ROLE_ORDER, FAMILY_ORDER = ["pilot", "confirm"], list(FAMILY_LABELS)
SMALL_N = 50
HEADER = r"""% Written by report/final/build_numbers.py; do not edit.
\begin{tabular}{llrlr ccc ccc cc}
\toprule
 & & & & & \multicolumn{3}{c}{test AUROC} & \multicolumn{3}{c}{recall at 2\% FPR} & \multicolumn{2}{c}{FPR, $\theta$ on fit} \\
\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-13}
Model & Data & Layer & Family & $n$ & \est{oas} & fixed & \est{cvlr} & \est{oas} & fixed & \est{cvlr} & \est{oas} & fixed \\
\midrule"""
FOOTER = r"""\bottomrule
\end{tabular}"""


def largest_n(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.groupby(CELL)["n"].transform("max") == frame["n"]]


def table(summary: pd.DataFrame, half_up) -> str:
    """One row per cell and family: the pilot cell, then the MWE confirm cells, then the one-concept datasets.

    The better of `oas` and the fixed λ is bold (both when they agree to three digits).
    """
    order = summary.assign(role_rank=summary["role"].map(ROLE_ORDER.index),
                           data_rank=summary["dataset"].map(list(DATASET_LABELS).index),
                           model_rank=summary["model"].map(list(MODEL_LABELS).index),
                           family_rank=summary["family"].map(FAMILY_ORDER.index))
    order = order.sort_values(["role_rank", "data_rank", "model_rank", "layer", "family_rank"],
                              ascending=[True, True, True, False, True])
    wide = order.pivot_table(index=[*CELL, "role", "n"], columns="estimator", values=["auroc", "recall", "fpr_fit"],
                             sort=False)
    keys = order[[*CELL, "role", "n"]].drop_duplicates().itertuples(index=False, name=None)
    lines, previous = [HEADER], None
    for model, dataset, layer, fam, role, n in keys:
        row = wide.loc[(model, dataset, layer, fam, role, n)]
        block = "pilot" if role == "pilot" else ("mwe" if dataset == "mwe" else "one concept")
        if previous not in (None, block):
            lines.append(r"\midrule")
        previous = block
        cells = [MODEL_LABELS[model] + (r"$^\ast$" if role == "pilot" else ""), DATASET_LABELS[dataset], str(int(layer)),
                 FAMILY_LABELS[fam], f"{int(n):,}".replace(",", "{,}")]
        for metric in ("auroc", "recall"):
            texts = {name: half_up(row[metric][name], 3) for name in ("oas", FIXED, "cvlr")}
            best = max(float(texts["oas"]), float(texts[FIXED]))
            for name, text in texts.items():
                cells.append(rf"\textbf{{{text}}}" if name != "cvlr" and float(text) == best else text)
        cells += [half_up(row["fpr_fit"]["oas"], 3), half_up(row["fpr_fit"][FIXED], 3)]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, FOOTER]) + "\n"


def shrinkage_numbers(numbers: dict[str, str], target: float, half_up, out: Path) -> bool:
    """Write generated/tab_E8.tex and add the E8 numbers; False when the E8 summary does not exist yet."""
    style = OmegaConf.load(ROOT / "configs" / "shrinkage.yaml").shrinkage
    folder = ROOT / str(style.out_dir)
    if not (folder / "summary.csv").exists():
        return False
    every_n = pd.read_csv(folder / "summary.csv")
    summary, pairs = largest_n(every_n), largest_n(pd.read_csv(folder / "paired.csv"))
    curves, verdicts = largest_n(pd.read_csv(folder / "lambda_curves.csv")), pd.read_csv(folder / "verdicts.csv")
    (out / "tab_E8.tex").write_text(table(summary, half_up), encoding="utf-8", newline="\n")

    def put(name: str, value: float, digits: int = 3) -> None:
        if name in numbers:
            raise SystemExit(f"macro {name} defined twice")
        numbers[name] = half_up(value, digits)

    def span(name: str, values: pd.Series, digits: int = 3) -> None:
        put(f"{name}Min", values.min(), digits)
        put(f"{name}Max", values.max(), digits)

    def groups(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """The confirm rows of a frame by family (MWE) or dataset (one concept each)."""
        rows = frame[frame["role"] == "confirm"]
        return {"Persona": rows[rows["family"] == "persona"], "Risk": rows[rows["family"] == "advanced-ai-risk"],
                "Tqa": rows[rows["dataset"] == "tqa"], "Halud": rows[rows["dataset"] == "halud"]}

    numbers["EightLambda"] = f"{float(style.primary_lambda):g}"
    numbers["EightGridSize"] = str(len(style.lambda_grid))
    numbers["EightRowsAll"] = str(len(verdicts))

    # ---- the verdicts of the rule written before the confirm cells were run
    confirm = verdicts[verdicts["role"] == "confirm"]
    for label, rows in (("", confirm), ("Mwe", confirm[confirm["dataset"] == "mwe"]),
                        ("Persona", confirm[confirm["family"] == "persona"]),
                        ("Risk", confirm[confirm["family"] == "advanced-ai-risk"]),
                        ("Hallu", confirm[confirm["dataset"] != "mwe"])):
        numbers[f"EightRows{label}"] = str(len(rows))
        numbers[f"EightBetter{label}"] = str(int(rows["better_than_formula"].sum()))
        numbers[f"EightMatch{label}"] = str(int(rows["matches_tuned"].sum()))
        numbers[f"EightBoth{label}"] = str(int((rows["better_than_formula"] & rows["matches_tuned"]).sum()))

    # ---- paired differences of the fixed λ to oas and to cvlr
    for label, block in groups(pairs).items():
        for other, metric, name in (("cvlr", "auroc", "AucToCvlr"), ("oas", "auroc", "AucToOas"), ("oas", "recall", "RecToOas"),
                                    ("cvlr", "recall", "RecToCvlr")):
            span(f"Eight{name}{label}", block[(block["comparison"] == f"{FIXED} − {other}") & (block["metric"] == metric)]["mean"])
    for label, block in groups(pairs).items():
        for metric, name in (("auroc", "AucBehind"), ("recall", "RecBehind")):
            behind = -block[(block["comparison"] == f"{FIXED} − cvlr") & (block["metric"] == metric)]["mean"]
            put(f"Eight{name}{label}Max", behind.max())
    recall_to_oas = groups(pairs)["Persona"]
    recall_to_oas = recall_to_oas[(recall_to_oas["comparison"] == f"{FIXED} − oas") & (recall_to_oas["metric"] == "recall")]
    numbers["EightWorsePersona"] = str(int((recall_to_oas["high"] < 0).sum()))
    put("EightRecLossPersonaMax", -recall_to_oas["mean"].min())

    # ---- the false-positive rate with θ on the fitting rows
    for label, block in groups(summary).items():
        for name, est in (("oas", "Oas"), (FIXED, "Fixed")):
            span(f"EightFprFit{est}{label}", block[block["estimator"] == name]["fpr_fit"])

    # ---- the λ with the best test AUROC per row (read off test data: descriptive)
    best = curves.loc[curves.groupby(CELL)["auroc"].idxmax()]
    for label, block in groups(best).items():
        if label in ("Persona", "Risk"):
            numbers[f"EightBestLam{label}Min"] = f"{block['lam'].min():g}"
            numbers[f"EightBestLam{label}Max"] = f"{block['lam'].max():g}"
        else:
            numbers[f"EightBestLam{label}"] = f"{block['lam'].iloc[0]:g}"
            put(f"EightBestAuc{label}", block["auroc"].iloc[0])
            put(f"EightBestRec{label}", block["recall"].iloc[0])
            tuned = groups(summary)[label]
            tuned = tuned[tuned["estimator"] == "cvlr"]
            put(f"EightCvlrAuc{label}", tuned["auroc"].iloc[0])
            put(f"EightCvlrRec{label}", tuned["recall"].iloc[0])
    tuned = summary[summary["estimator"] == "cvlr"].set_index(CELL)["auroc"]
    gap = best.set_index(CELL)["auroc"] - tuned
    put("EightBestGapMin", gap.min())
    put("EightBestGapMax", gap.max())

    # ---- the smallest n: the formula shrinks more than the fixed λ there
    small = every_n[(every_n["n"] == SMALL_N) & (every_n["role"] == "confirm")]
    for label, block in groups(small).items():
        if block.empty:
            continue
        for name, est in (("oas", "Oas"), (FIXED, "Fixed")):
            put(f"EightRecFifty{est}{label}", block[block["estimator"] == name]["recall"].iloc[0])
    return True
