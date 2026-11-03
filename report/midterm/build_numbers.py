"""Midterm report: every number in the report as a LaTeX macro, read from stored results.

    python report/midterm/build_numbers.py

Reads only committed result files, so anyone with the repository can rerun it:
- results/derived/{E1,E2,E3,GATES}_tables.md (written by scripts/analyse_E1.py,
  analyse_E2.py, analyse_E3.py and gate_table.py build from the run metrics);
- results/derived/layer_choice.json, lambda_copied.json;
- results/canonical/gate_table_v1.csv.

A few summaries need files that are git-ignored (the E1 run's metrics file and the
row manifests). When those files are present they are recomputed and written to
report/midterm/generated/local_summaries.json, which is committed; when they are
absent, that JSON is read instead. Nothing is refitted and no test split is read
beyond the stored metrics.

Writes report/midterm/generated/numbers.tex (one \\newcommand per number) and
report/midterm/generated/numbers.json (the same values, for the evidence ledger).
"""

from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ROOT / "results" / "derived"
OUT = Path(__file__).resolve().parent / "generated"
LOCAL = OUT / "local_summaries.json"
E1_RUN = "20261029-034653-T14-qwen1.5b-mwe-s11"
DATASET_RUNS = {
    "tqa": "20261102-194917-T16-qwen1.5b-tqa-s11",
    "halud": "20261102-195007-T16-qwen1.5b-halud-s11",
    "haluqa": "20261102-195111-T16-qwen1.5b-haluqa-s11",
}


def tables(path: Path) -> list[tuple[str, pd.DataFrame]]:
    """Every markdown table in a file, with the nearest heading above it."""
    out, heading, block = [], "", []
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.startswith("|"):
            block.append(line)
            continue
        if block:
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in block if not re.match(r"^\|[-| ]+\|$", r)]
            out.append((heading, pd.DataFrame(rows[1:], columns=rows[0])))
            block = []
    return out


def table(path: Path, heading_part: str, index: int = 0) -> pd.DataFrame:
    found = [t for h, t in tables(path) if heading_part in h]
    if not found:
        raise KeyError(f"no table under a heading containing {heading_part!r} in {path.name}")
    return found[index]


def fixed(value: float, places: int) -> str:
    """Round half up from the decimal text of a value (0.0255 -> 0.026), as a reader would."""
    step = Decimal(1).scaleb(-places)
    return str(Decimal(repr(float(value))).quantize(step, rounding=ROUND_HALF_UP))


def num(text: str) -> float:
    return float(text.replace("−", "-").split()[0])


def ci(text: str) -> tuple[float, float, float]:
    """'-0.00125 [-0.00474, -0.000472]' -> (median, low, high)."""
    m = re.match(r"\s*([-\d.e+]+)\s*\[([-\d.e+]+),\s*([-\d.e+]+)\]", text)
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def local_summaries() -> dict:
    """Summaries of git-ignored files, recomputed when present and cached in a committed JSON."""
    metrics = ROOT / "results" / "runs" / E1_RUN / "metrics.parquet"
    manifests = ROOT / "data" / "manifests"
    if not (metrics.is_file() and (manifests / "haluqa" / "rows.parquet").is_file()):
        return json.loads(LOCAL.read_text(encoding="utf-8"))
    out: dict = {}
    m = pd.read_parquet(metrics)
    q = m[(m.metric == "auroc") & (m.eval_split == "test") & (m.label_mode == "real") & (m.layer_rule == "swept")]
    cell = q.groupby(["concept", "estimator"]).value.mean().unstack()
    gap = (cell["oas"] - cell["cvlr"]).sort_values()
    out["e1_oas_cvlr_per_concept"] = {
        "concepts": int(len(gap)),
        "below_minus_002": int((gap < -0.02).sum()),
        "within_002": int((gap.abs() <= 0.02).sum()),
        "worst_concept": gap.index[0],
        "worst_value": float(gap.iloc[0]),
        "max_value": float(gap.iloc[-1]),
        "below_list": {k: float(v) for k, v in gap[gap < -0.02].items()},
    }
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from probepipe.stats import eta_squared

    where = {"eval_split": "test", "label_mode": "real"}
    out["e1_eta_without_mm"] = {k: float(v) for k, v in eta_squared(m[m.estimator != "mm"], "auroc", where=where).items()}
    mm_gap = cell["oas"] - cell["mm"]
    out["e1_oas_mm_per_concept"] = {"min": float(mm_gap.min()), "concepts_mm_better": int((mm_gap < 0).sum())}
    neg = {}
    for name, run in {"mwe": E1_RUN, **DATASET_RUNS}.items():
        r = pd.read_parquet(ROOT / "results" / "runs" / run / "metrics.parquet")
        r = r[r.label_mode == "real"]
        neg[name] = {s: [int(r[r.eval_split == s].n_neg_eval.min()), int(r[r.eval_split == s].n_neg_eval.max())] for s in ("thr", "test")}
    out["negatives"] = neg
    h = pd.read_parquet(manifests / "haluqa" / "rows.parquet")
    h["alen"] = h.answer_text.str.len()
    pivot = h.pivot_table(index="item_id", columns="label", values="alen")
    out["haluqa_lengths"] = {
        "median_chars_hallucinated": float(h[h.label == 1].alen.median()),
        "median_chars_right": float(h[h.label == 0].alen.median()),
        "share_items_hallucinated_longer": float((pivot[1] > pivot[0]).mean()),
        "items": int(len(pivot)),
    }
    rows = {}
    for d in ("mwe", "tqa", "halud", "haluqa"):
        r = pd.read_parquet(manifests / d / "rows.parquet", columns=["item_id", "concept"])
        rows[d] = {"rows": int(len(r)), "items": int(r.item_id.nunique())}
    out["manifests"] = rows
    LOCAL.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


class Macros:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def add(self, name: str, value, fmt: str | None = None) -> None:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"macro names are letters only: {name}")
        if name in self.values:
            raise ValueError(f"duplicate macro {name}")
        if isinstance(value, str):
            text = value
        elif fmt == "int":
            text = f"{int(round(value)):,}".replace(",", "{,}")
        elif fmt == "pct":
            text = f"{100 * value:.1f}\\%"
        elif fmt == "p":
            text = f"{value:.1e}".replace("e-0", "e-").replace("e-", "\\times10^{-") + "}" if value < 0.001 else f"{value:.3f}"
            text = f"\\ensuremath{{{text}}}"
        else:
            spec = fmt or ".3f"
            text = fixed(value, int(spec[1:-1])) if re.fullmatch(r"\.\d+f", spec) else f"{value:{spec}}"
        if text.startswith("-"):
            text = "$-$" + text[1:]
        self.values[name] = text

    def write(self) -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        lines = ["% Generated by report/midterm/build_numbers.py; do not edit by hand."]
        lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in self.values.items()]
        (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (OUT / "numbers.json").write_text(json.dumps(self.values, indent=2) + "\n", encoding="utf-8")


EST = {"mm": "MM", "lw": "LW", "oas": "Oas", "cvlr": "Cvlr", "copylr": "Copy"}
DS = {"mwe": "Mwe", "tqa": "Tqa", "halud": "Halud", "haluqa": "Haluqa"}
NWORD = {"50": "Fifty", "100": "Hundred", "250": "TwoFifty", "500": "FiveHundred", "1000": "Thousand", "818": "Thousand"}


def e1(mac: Macros) -> None:
    path = DERIVED / "E1_tables.md"
    cells = table(path, "Cells")
    for r in cells.itertuples():
        key = ("Copied" if r.layer_rule == "copied" else "Swept") + EST[r.estimator]
        mac.add(f"EOneAuc{key}", num(r.auroc))
        mac.add(f"EOneAucLo{key}", num(r.auroc_low))
        mac.add(f"EOneAucHi{key}", num(r.auroc_high))
        mac.add(f"EOneSeedSd{key}", num(r.auroc_seed_sd))
        mac.add(f"EOneSel{key}", num(r.selectivity))
    eta = table(path, "eta^2").iloc[0]
    for col, name in [("layer_rule", "Layer"), ("estimator", "Est"), ("layer_rule:estimator", "Inter"), ("concept", "Concept"), ("residual", "Resid")]:
        mac.add(f"EOneEta{name}", num(eta[col]))
    mac.add("EOneEtaRatio", num(eta["estimator"]) / num(eta["layer_rule"]), ".0f")
    gap = table(path, "Gap").iloc[0]
    mac.add("EOneGap", num(gap["gap"]))
    mac.add("EOneGapEst", num(gap["estimator_only"]))
    mac.add("EOneGapLayer", num(gap["layer_only"]))
    mac.add("EOneGapEstFrac", num(gap["estimator_fraction"]), "pct")
    mac.add("EOneGapLayerFrac", num(gap["layer_fraction"]), "pct")
    comp = table(path, "Estimator comparisons").set_index("comparison")
    for label, name in [("oas - cvlr (swept)", "OasCvlr"), ("lw - cvlr (swept)", "LWCvlr"), ("mm - oas (swept)", "MMOas"), ("lw - oas (swept)", "LWOas")]:
        med, lo, hi = ci(comp.loc[label, "median diff [95% CI]"])
        mac.add(f"EOneMed{name}", med, ".4f")
        mac.add(f"EOneMedLo{name}", lo, ".4f")
        mac.add(f"EOneMedHi{name}", hi, ".4f")
        mac.add(f"EOneMean{name}", num(comp.loc[label, "mean diff ± SD over seeds"]), ".4f")
        mac.add(f"EOneP{name}", num(comp.loc[label, "p (Holm)"]), "p")
    layer = table(path, "Swept against copied").set_index("comparison")
    for est in ("mm", "lw", "oas", "cvlr"):
        med, lo, hi = ci(layer.loc[f"swept - copied ({est})", "median diff [95% CI]"])
        mac.add(f"EOneLayerMed{EST[est]}", med, ".3f")
        mac.add(f"EOneLayerP{EST[est]}", num(layer.loc[f"swept - copied ({est})", "p (Holm)"]), "p")
    shuf = table(path, "Shuffled-label").iloc[0]
    mac.add("EOneShufN", num(shuf["count"]), "int")
    mac.add("EOneShufMin", num(shuf["min"]))
    mac.add("EOneShufMed", num(shuf["50%"]))
    mac.add("EOneShufMax", num(shuf["max"]))
    gates = table(path, "Gates at the canonical").set_index("gate")
    mac.add("EOneSignalRejRows", num(gates.loc["signal", "reject"]), "int")
    mac.add("EOneRandRejRows", num(gates.loc["random_label", "reject"]), "int")
    rejected = table(path, "Rejected rows")
    mac.add("EOneRejConcepts", rejected.concept.nunique(), "int")
    mac.add("EOneRejRowsMM", int((rejected.estimator == "mm").sum()), "int")
    mac.add("EOneRejRows", len(rejected), "int")


def e2(mac: Macros) -> None:
    path = DERIVED / "E2_tables.md"
    fpr = table(path, "Achieved FPR on test")
    for r in fpr.itertuples():
        key = EST[r.estimator] + r.rule.capitalize()
        mac.add(f"ETwoMedThr{key}", num(r.median_thr))
        mac.add(f"ETwoMedFit{key}", num(r.median_fit))
        mac.add(f"ETwoMeanThr{key}", num(r.mean_thr))
        mac.add(f"ETwoMeanFit{key}", num(r.mean_fit))
        mac.add(f"ETwoMeanFitLo{key}", num(r.mean_fit_low))
        mac.add(f"ETwoMeanFitHi{key}", num(r.mean_fit_high))
        mac.add(f"ETwoInfl{key}", num(r.inflation_ratio), ".1f")
        mac.add(f"ETwoRecThr{key}", num(r.recall_thr), ".2f")
        mac.add(f"ETwoRecFit{key}", num(r.recall_fit), ".2f")
    trap = table(path, "Rule `pct`", 0).set_index("comparison")
    for est in ("mm", "lw", "oas", "cvlr"):
        med, lo, hi = ci(trap.loc[f"{est}: fit - thr", "median diff [95% CI]"])
        mac.add(f"ETwoTrapMed{EST[est]}", med, ".3f")
        mac.add(f"ETwoTrapLo{EST[est]}", lo, ".3f")
        mac.add(f"ETwoTrapHi{EST[est]}", hi, ".3f")
        mac.add(f"ETwoTrapP{EST[est]}", num(trap.loc[f"{est}: fit - thr", "p (Holm)"]), "p")
    miss = table(path, "Certification quality")
    for r in miss.itertuples():
        mac.add(f"ETwoMiss{EST[r.estimator]}{r.rule.capitalize()}", num(r.concepts_missing), "int")
    thrneg = table(path, "Threshold-split negatives")
    mac.add("ETwoMinThrNeg", min(num(v) for v in thrneg.thr_negatives), "int")
    mac.add("ETwoUncertifiable", sum(num(v) < 150 for v in thrneg.thr_negatives), "int")


def e3(mac: Macros) -> None:
    path = DERIVED / "E3_tables.md"
    auc = table(path, "Test AUROC per n")
    for r in auc.itertuples():
        if r.n not in ("50", "1000", "818"):
            continue
        for est in ("mm", "oas", "cvlr", "copylr", "lw"):
            value = getattr(r, est)
            if value != "nan":
                mac.add(f"EThreeAuc{DS[r.dataset]}{EST[est]}{NWORD[r.n]}", num(value))
    cls = table(path, "`oas` − `cvlr` on mwe", 1).set_index("n_target")
    full = table(path, "`oas` − `cvlr` on mwe", 0).set_index("comparison")
    for n in ("50", "100", "1000"):
        mac.add(f"EThreeMweDiff{NWORD[n]}", num(cls.loc[n, "mean_diff"]), ".4f")
        mac.add(f"EThreeMweP{NWORD[n]}", num(full.loc[f"oas - cvlr (n {n})", "p (Holm)"]), "p")
        mac.add(f"EThreeMweClass{NWORD[n]}", cls.loc[n, "class"])
    mac.add("EThreeMweMaxAbsDiff", max(abs(num(v)) for v in cls.mean_diff), ".3f")
    med, lo, hi = ci(full.loc["oas - cvlr (n 50)", "median diff [95% CI]"])
    mac.add("EThreeMweMedFifty", med, ".4f")
    mac.add("EThreeMweMedLoFifty", lo, ".4f")
    mac.add("EThreeMweMedHiFifty", hi, ".4f")
    for ds in ("tqa", "halud"):
        t = table(path, f"`oas` − `cvlr` on {ds}").set_index("n")
        last = "818" if ds == "tqa" else "1000"
        for n in ("50", last):
            mac.add(f"EThreeDiff{DS[ds]}{NWORD[n]}", num(t.loc[n, "mean_diff"]), ".3f")
            mac.add(f"EThreeDiffSd{DS[ds]}{NWORD[n]}", num(t.loc[n, "seed_sd"]), ".3f")
    cost = table(path, "Copied-constant cost `cvlr` − `copylr` on mwe", 0).set_index("n")
    for n in ("50", "250", "1000"):
        mac.add(f"EThreeCost{NWORD[n]}", num(cost.loc[n, "mean_cost"]), ".3f")
        mac.add(f"EThreeCostLo{NWORD[n]}", num(cost.loc[n, "ci_low"]), ".3f")
        mac.add(f"EThreeCostHi{NWORD[n]}", num(cost.loc[n, "ci_high"]), ".3f")
    tcost = table(path, "Copied-constant cost `cvlr` − `copylr` on tqa").set_index("n")
    mac.add("EThreeCostTqaFifty", num(tcost.loc["50", "mean_diff"]), ".3f")
    mac.add("EThreeCostTqaSdFifty", num(tcost.loc["50", "seed_sd"]), ".3f")
    mac.add("EThreeCostTqaThousand", num(tcost.loc["818", "mean_diff"]), ".3f")
    op = table(path, "Operating point")
    for r in op.itertuples():
        if r.n_target in ("50", "1000", "818"):
            key = f"{DS[r.dataset]}{EST[r.estimator]}{NWORD[r.n_target]}"
            mac.add(f"EThreeRec{key}", num(r.recall_at_target), ".2f")
            mac.add(f"EThreeFpr{key}", num(r.achieved_fpr), ".3f")
            mac.add(f"EThreeSec{key}", num(r.fit_seconds_median), ".2f")
    ratio = table(path, "Fit-time ratio").set_index(["dataset", "n_target"])
    mac.add("EThreeRatioMweThousand", num(ratio.loc[("mwe", "1000"), "cvlr / oas"]), ".1f")
    mac.add("EThreeRatioHaludThousand", num(ratio.loc[("halud", "1000"), "cvlr / oas"]), ".1f")
    mac.add("EThreeRatioMweFifty", num(ratio.loc[("mwe", "50"), "cvlr / oas"]), ".2f")
    lam = json.loads((DERIVED / "lambda_copied.json").read_text(encoding="utf-8"))
    mac.add("LambdaCopied", lam["lambda"], ".0f")
    mac.add("LambdaCopiedCv", lam["cv_auroc"], ".3f")
    mac.add("LambdaGridSize", len(lam["mean_auroc_by_lambda"]), "int")


def layers(mac: Macros) -> None:
    lc = json.loads((DERIVED / "layer_choice.json").read_text(encoding="utf-8"))
    for model, name in [("qwen1.5b", "Main"), ("qwen0.5b", "Small")]:
        e = lc[model]
        mac.add(f"Swept{name}", e["layer"], "int")
        mac.add(f"Blocks{name}", e["n_blocks"], "int")
        mac.add(f"Depth{name}", e["relative_depth"], ".2f")
        mac.add(f"Variant{name}", e["closed_form_variant"])
        best = max(e["mean_auroc_by_layer"].items(), key=lambda kv: kv[1] if isinstance(kv[1], float) else kv[1].get("choice_mean", 0))
        mac.add(f"BestLayer{name}", int(best[0]), "int")


def gates(mac: Macros) -> None:
    path = DERIVED / "GATES_tables.md"
    surf = table(path, "Surface gate per dataset").set_index("dataset")
    for ds in ("tqa", "halud", "haluqa", "mwe"):
        mac.add(f"Surf{DS[ds]}", num(surf.loc[ds, "statistic_median"]))
        mac.add(f"SurfDec{DS[ds]}", surf.loc[ds, "decision"])
    for ds in ("tqa", "halud", "haluqa"):
        mac.add(f"PipeAuc{DS[ds]}", num(surf.loc[ds, "pipeline_test_auroc"]))
    sweep = table(path, "Sweep: true / false / mixed").set_index(["gate", "sweep_point"])
    sig = {"0.55": "1", "0.60": "2", "0.65": "3", "0.70": "4", "0.75": "5"}
    for cut, point in sig.items():
        r = sweep.loc[("signal", point)]
        tag = {"0.55": "FiftyFive", "0.60": "Sixty", "0.65": "SixtyFive", "0.70": "Seventy", "0.75": "SeventyFive"}[cut]
        mac.add(f"SigRej{tag}", num(r.rejected_units), "int")
        mac.add(f"SigTrue{tag}", num(r.true), "int")
    for point, tag in [("1", "Three"), ("2", "Five"), ("3", "Eight")]:
        r = sweep.loc[("random_label", point)]
        mac.add(f"RandRej{tag}", num(r.rejected_units), "int")
        mac.add(f"RandFalse{tag}", num(r.false), "int")
        mac.add(f"RandMixed{tag}", num(r.mixed), "int")
    r = sweep.loc[("surface", "0")]
    mac.add("SurfUnits", num(r.units), "int")
    mac.add("SurfTrue", num(r.true), "int")
    mac.add("GateUnits", num(sweep.loc[("signal", "0")].units), "int")
    copied = table(path, "Secondary: sweep at the copied layer").set_index(["gate", "sweep_point"])
    mac.add("SigRejCopied", num(copied.loc[("signal", "0")].rejected_units), "int")
    mac.add("SigMixedCopied", num(copied.loc[("signal", "0")].mixed), "int")
    study = table(path, "Known-good repetition study", 0).set_index("sweep_point")
    for point, tag in [("0", "Five"), ("1", "Three")]:
        r = study.loc[point]
        mac.add(f"StudyRej{tag}", num(r.rejections), "int")
        mac.add(f"StudyN{tag}", num(r.evaluations), "int")
        mac.add(f"StudyLo{tag}", num(r.wilson_low), "pct")
        mac.add(f"StudyHi{tag}", num(r.wilson_high), "pct")
    per = table(path, "Known-good repetition study", 1)
    mac.add("StudyMedMin", min(num(v) for v in per.median_of_medians))
    mac.add("StudyMedMax", max(num(v) for v in per.median_of_medians))
    mac.add("StudyMaxMedian", max(num(v) for v in per.max_median))
    gt = pd.read_csv(ROOT / "results" / "canonical" / "gate_table_v1.csv")
    mac.add("GateTableRows", len(gt), "int")


def local(mac: Macros) -> None:
    s = local_summaries()
    g = s["e1_oas_cvlr_per_concept"]
    mac.add("PerConceptBelow", g["below_minus_002"], "int")
    mac.add("PerConceptWithin", g["within_002"], "int")
    mac.add("PerConceptWorst", g["worst_value"], ".3f")
    mac.add("PerConceptWorstName", "\\texttt{" + g["worst_concept"] + "}")
    mac.add("PerConceptMax", g["max_value"], ".3f")
    eta = s["e1_eta_without_mm"]
    mac.add("EtaNoMMLayer", eta["layer_rule"])
    mac.add("EtaNoMMEst", eta["estimator"])
    mac.add("EtaNoMMConcept", eta["concept"])
    mm = s["e1_oas_mm_per_concept"]
    mac.add("PerConceptMMBetter", mm["concepts_mm_better"], "int")
    neg = s["negatives"]
    mac.add("NegThrTqa", neg["tqa"]["thr"][0], "int")
    mac.add("NegTestTqa", neg["tqa"]["test"][0], "int")
    mac.add("NegThrHalud", neg["halud"]["thr"][0], "int")
    mac.add("NegTestHalud", neg["halud"]["test"][0], "int")
    mac.add("NegThrMweMax", neg["mwe"]["thr"][1], "int")
    mac.add("NegThrMweMin", neg["mwe"]["thr"][0], "int")
    mac.add("NegTestMweMax", neg["mwe"]["test"][1], "int")
    mac.add("NegTestMweMin", neg["mwe"]["test"][0], "int")
    h = s["haluqa_lengths"]
    mac.add("HaluqaMedHall", h["median_chars_hallucinated"], ".0f")
    mac.add("HaluqaMedRight", h["median_chars_right"], ".0f")
    mac.add("HaluqaLongerShare", h["share_items_hallucinated_longer"], "pct")
    man = s["manifests"]
    for d in ("mwe", "tqa", "halud", "haluqa"):
        mac.add(f"Rows{DS[d]}", man[d]["rows"], "int")
        mac.add(f"Items{DS[d]}", man[d]["items"], "int")


def main() -> None:
    mac = Macros()
    for part in (e1, e2, e3, layers, gates, local):
        part(mac)
    mac.write()
    print(f"wrote {len(mac.values)} macros to {OUT / 'numbers.tex'}")


if __name__ == "__main__":
    main()
