"""Final report: every number in the text as a LaTeX macro.

    python report/final/build_numbers.py

Reads the frozen results file (its SHA-256 is checked against FROZEN.json) and, when present,
the E8 files written by scripts/shrinkage_sweep.py. Results are split by MWE concept family
(P = persona, R = advanced-AI-risk); the family is the `group` of a concept in configs/base.yaml.
A value is a mean over concepts of the mean over seeds, unless the name says otherwise.

Writes report/final/generated/numbers.tex and numbers.json (the same values) and, through
e8_numbers.py, generated/tab_E8.tex when the E8 summary of scripts/analyse_shrinkage.py exists.
"""

from __future__ import annotations

import hashlib
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from probepipe.config.loader import load_config  # noqa: E402
from probepipe.stats.inference import bootstrap_mean_ci  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e8_numbers import shrinkage_numbers  # noqa: E402

OUT = Path(__file__).resolve().parent / "generated"
CANONICAL = ROOT / "results" / "canonical"
FAMILIES = {"persona": "P", "advanced-ai-risk": "R"}
MODELS = {"qwen0.5b": "Small", "qwen1.5b": "Main", "qwen7b": "Large"}
MODEL_EXPERIMENT = {"qwen0.5b": "E4", "qwen1.5b": "E1", "qwen7b": "E4"}
ESTIMATORS = {"mm": "Mm", "lw": "Lw", "oas": "Oas", "cvlr": "Cvlr", "copylr": "Copy"}
SEED_NAMES = {11: "A", 22: "B", 33: "C"}
N_NAMES = {50: "Fifty", 1000: "Thousand"}
MAIN = "qwen1.5b"
REAL, TEST, THR, FIT, SWEPT, COPIED = "real", "test", "thr", "fit", "swept", "copied"
PCT, TARGET = "pct", "target_fpr"
KEYS = ["concept", "seed"]


def half_up(value: float, digits: int) -> str:
    """Round half up from the stored decimal (0.0255 -> 0.026), as a reader would."""
    return str(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def read_frozen() -> pd.DataFrame:
    meta = json.loads((CANONICAL / "FROZEN.json").read_text(encoding="utf-8"))
    path = ROOT / meta["results_file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise SystemExit(f"{path} does not match the SHA-256 in FROZEN.json")
    return pd.read_csv(path, low_memory=False)


def pick(frame: pd.DataFrame, metric: str, **where) -> pd.DataFrame:
    """Rows of one metric under a filter, with exactly one row per (concept, seed)."""
    rows = frame[frame["metric"] == metric]
    for column, value in where.items():
        rows = rows[rows[column] == value]
    if rows.empty or rows.duplicated(KEYS).any():
        raise SystemExit(f"filter for {metric} {where} leaves {len(rows)} rows, not one per concept and seed")
    return rows


def per_concept(rows: pd.DataFrame) -> pd.Series:
    return rows.groupby("concept")["value"].mean()


def family(values: pd.Series, groups: dict[str, str], group: str) -> pd.Series:
    return values[[groups[c] == group for c in values.index]]


def main() -> None:
    cfg = load_config(root=ROOT)
    groups = {str(e.name): str(e.group) for e in cfg.concepts.entries}
    data = read_frozen()
    real = data[data["label_mode"] == REAL]
    target = float(cfg.thresholds.target_fpr)
    numbers: dict[str, str] = {}

    def put(name: str, value: float, digits: int = 3) -> None:
        if name in numbers:
            raise SystemExit(f"macro {name} defined twice")
        numbers[name] = half_up(value, digits)

    # ---- E1 / E4: AUROC and recall at the target, per model, family and estimator (swept layer, n = 1,000)
    def cell(model: str, layer_rule: str, estimator: str, metric: str, **extra) -> pd.Series:
        return per_concept(pick(real, metric, experiment=MODEL_EXPERIMENT[model], model=model, layer_rule=layer_rule,
                                estimator=estimator, eval_split=TEST, **extra))

    for model, model_name in MODELS.items():
        for group, fam in FAMILIES.items():
            for estimator in ("mm", "lw", "oas", "cvlr"):
                est = ESTIMATORS[estimator]
                put(f"Auc{model_name}{fam}{est}", family(cell(model, SWEPT, estimator, "auroc"), groups, group).mean())
                put(f"Rec{model_name}{fam}{est}",
                    family(cell(model, SWEPT, estimator, "recall_at_target"), groups, group).mean())
    for group, fam in FAMILIES.items():
        for rule, rule_name in ((COPIED, "Copied"), (SWEPT, "Swept")):
            put(f"Rec{rule_name}{fam}Cvlr", family(cell(MAIN, rule, "cvlr", "recall_at_target"), groups, group).mean())
        strong = [numbers_value for e in ("lw", "oas", "cvlr")
                  for numbers_value in [family(cell(MAIN, SWEPT, e, "auroc"), groups, group).mean()]]
        put(f"AucSpread{fam}", max(strong) - min(strong))
    layers = real[(real["experiment"] == "E1") & (real["model"] == MAIN)].groupby("layer_rule")["layer"].first()
    numbers["LayerSwept"], numbers["LayerCopied"] = str(int(layers[SWEPT])), str(int(layers[COPIED]))
    counts = {fam: sum(groups[c] == group for c in cell(MAIN, SWEPT, "oas", "auroc").index) for group, fam in FAMILIES.items()}
    numbers["ConceptsP"], numbers["ConceptsR"] = str(counts["P"]), str(counts["R"])

    # ---- E2: the false-positive rate the probes really give, θ on thr and on fit (rule pct)
    for group, fam in FAMILIES.items():
        for estimator in ("mm", "lw", "oas", "cvlr"):
            for split, split_name in ((THR, "Thr"), (FIT, "Fit")):
                rows = pick(real, "achieved_fpr", experiment="E2", layer_rule=SWEPT, estimator=estimator, eval_split=TEST,
                            threshold_rule=PCT, objective=TARGET, threshold_split=split)
                mean = family(per_concept(rows), groups, group).mean()
                put(f"Fpr{split_name}{fam}{ESTIMATORS[estimator]}", mean)
                put(f"Mult{split_name}{fam}{ESTIMATORS[estimator]}", mean / target, 0)
    numbers["TargetFpr"] = f"{target:g}"
    on_thr = [float(numbers[f"FprThr{fam}{ESTIMATORS[e]}"]) for fam in FAMILIES.values() for e in ("mm", "lw", "oas", "cvlr")]
    put("FprThrMin", min(on_thr))
    put("FprThrMax", max(on_thr))
    recalls = [float(numbers[f"RecMainR{ESTIMATORS[e]}"]) for e in ("lw", "oas", "cvlr")]
    put("RecSpreadR", max(recalls) - min(recalls))

    # ---- E3: learning curves on MWE at the swept layer; the formula λ
    def e3(estimator: str, n: int, metric: str) -> pd.Series:
        return per_concept(pick(real, metric, experiment="E3", dataset="mwe", estimator=estimator, n_target=n,
                                eval_split=TEST))

    for group, fam in FAMILIES.items():
        for n, n_name in N_NAMES.items():
            for estimator in ("lw", "oas", "cvlr", "copylr"):
                est = ESTIMATORS[estimator]
                put(f"EThreeAuc{fam}{est}{n_name}", family(e3(estimator, n, "auroc"), groups, group).mean())
                put(f"EThreeRec{fam}{est}{n_name}", family(e3(estimator, n, "recall_at_target"), groups, group).mean())
            for estimator in ("lw", "oas"):
                lam = pick(real, "lambda_used", experiment="E3", dataset="mwe", estimator=estimator, n_target=n,
                           eval_split=TEST).set_index("concept")["value"]
                median = float(lam[[groups[c] == group for c in lam.index]].median())
                numbers[f"Lam{ESTIMATORS[estimator]}{fam}{n_name}"] = f"{median:.2g}" if median >= 1e-3 else f"{median:.1g}"
    for dataset, name in (("tqa", "Tqa"), ("halud", "Halud")):
        lam = pick(real, "lambda_used", experiment="E3", dataset=dataset, estimator="oas", n_target=50, eval_split=TEST)
        numbers[f"LamOas{name}Fifty"] = f"{float(lam['value'].median()):.2g}"
    gap = family(e3("cvlr", 1000, "recall_at_target") - e3("oas", 1000, "recall_at_target"), groups, "advanced-ai-risk")
    ci = bootstrap_mean_ci(gap.to_numpy(), cfg)
    put("RecGapR", ci.mean)
    put("RecGapRLo", ci.ci_low)
    put("RecGapRHi", ci.ci_high)
    numbers["RecGapRWins"] = str(int((gap > 0).sum()))
    copied_lambda = pick(real, "lambda_used", experiment="E3", dataset="mwe", estimator="copylr", n_target=1000,
                         eval_split=TEST)["value"]
    numbers["LambdaCopied"] = f"{copied_lambda.iloc[0]:g}"

    # ---- Mass-mean per seed (one shared split per seed), against oas and cvlr
    for model, model_name in MODELS.items():
        rows = pick(real, "auroc", experiment=MODEL_EXPERIMENT[model], model=model, layer_rule=SWEPT, estimator="mm",
                    eval_split=TEST)
        rows = rows[[groups[c] == "persona" for c in rows["concept"]]]
        for seed, mean in rows.groupby("seed")["value"].mean().items():
            put(f"Mm{model_name}Seed{SEED_NAMES[int(seed)]}", mean)
        if model == MAIN:
            best = rows.loc[rows.groupby("concept")["value"].idxmax(), "seed"]
            numbers["MmBestSeedAConcepts"] = str(int((best == 11).sum()))
    for estimator in ("oas", "cvlr"):
        rows = pick(real, "auroc", experiment="E1", model=MAIN, layer_rule=SWEPT, estimator=estimator, eval_split=TEST)
        by_seed = rows[[groups[c] == "persona" for c in rows["concept"]]].groupby("seed")["value"].mean()
        put(f"{ESTIMATORS[estimator]}SeedMin", by_seed.min())
        put(f"{ESTIMATORS[estimator]}SeedMax", by_seed.max())
    nuisance = OmegaConf.load(ROOT / "configs" / "figures.yaml").nuisance
    for seed, count in nuisance.yes_matching_fit.items():
        numbers[f"YesFitSeed{SEED_NAMES[int(seed)]}"] = str(int(count))
    numbers["FitItems"] = str(int(nuisance.fit_items))

    # ---- E5: the layer curve of oas on thr, per family
    curve = real[(real["experiment"] == "E5") & (real["model"] == MAIN) & (real["dataset"] == "mwe")
                 & (real["estimator"] == "oas") & (real["metric"] == "auroc") & (real["eval_split"] == THR)]
    for group, fam in FAMILIES.items():
        by_layer = curve[[groups[c] == group for c in curve["concept"]]].groupby(["layer", "concept"])["value"].mean()
        by_layer = by_layer.groupby("layer").mean()
        put(f"LayerCurve{fam}First", by_layer.loc[1], 2)
        put(f"LayerCurve{fam}Twelve", by_layer.loc[12], 2)
        put(f"LayerCurve{fam}Swept", by_layer.loc[int(layers[SWEPT])], 2)

    OUT.mkdir(parents=True, exist_ok=True)
    if not shrinkage_numbers(numbers, target, half_up, OUT):
        print("no E8 summary yet: run scripts/shrinkage_sweep.py and scripts/analyse_shrinkage.py")
    lines = ["% Written by report/final/build_numbers.py; do not edit."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(numbers.items())]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT / "numbers.json").write_text(json.dumps(dict(sorted(numbers.items())), indent=1) + "\n", encoding="utf-8",
                                      newline="\n")
    print(f"wrote {len(numbers)} numbers to {(OUT / 'numbers.tex').relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
