"""E8: shrinkage LDA with a fixed, hand-set shrinkage λ (reads the activation caches, CPU only).

The closed-form probes `lw` and `oas` use Σ̂ = (1 − λ) S + λ (tr S / D) I with λ from a formula.
This script refits the same probe with λ fixed by hand, for every λ in `configs/shrinkage.yaml`,
and also with the two formula values, so the frozen `lw` and `oas` results can be reproduced as
a check. One SVD of the class-centred fit rows gives β for every λ (`decompose`, `solve`).

    python scripts/shrinkage_sweep.py            # all cells; finished cells are skipped
    python scripts/shrinkage_sweep.py --quick    # 2 concepts, 1 seed, written to <out_dir>/quick

One parquet file per cell is written to `shrinkage.out_dir`. A progress bar shows the time left.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.covariance import ledoit_wolf_shrinkage, oas
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import probepipe.baselines  # noqa: E402,F401  (registers the estimators)
from probepipe.config.loader import load_config  # noqa: E402
from probepipe.pipeline import PipelineInputs, Plan, Setting  # noqa: E402
from probepipe.pipeline.runner import select_parts  # noqa: E402

EXPERIMENT = "E8"
FIXED = "fixed"


def cell_name(cell) -> str:
    return f"{cell.model}_{cell.dataset}_L{int(cell.layer)}"


def formula_lambda(name: str, residuals: np.ndarray) -> float:
    """λ of `lw` or `oas` on the class-centred fit rows (the same sklearn formulas as the pipeline)."""
    if name == "lw":
        return float(ledoit_wolf_shrinkage(residuals, assume_centered=True))
    if name == "oas":
        return float(oas(residuals, assume_centered=True)[1])
    raise ValueError(f"no formula for {name}")


def decompose(x: np.ndarray, positive: np.ndarray) -> dict:
    """One SVD of the class-centred fit rows; `solve` then gives β for any λ."""
    mu_pos, mu_neg = x[positive].mean(axis=0), x[~positive].mean(axis=0)
    delta = mu_pos - mu_neg
    residuals = x - np.where(positive[:, None], mu_pos, mu_neg)
    _, singular, vt = np.linalg.svd(residuals, full_matrices=False)
    eigen = singular**2 / len(residuals)             # eigenvalues of S on its row space
    inside = vt @ delta                              # the part of μ₊ − μ₋ in the row space of S
    return {"delta": delta, "residuals": residuals, "vt": vt, "eigen": eigen, "mean_eigen": eigen.sum() / x.shape[1],
            "inside": inside, "outside": delta - vt.T @ inside}


def solve(parts: dict, lam: float) -> np.ndarray:
    """β = Σ̂(λ)⁻¹ (μ₊ − μ₋) with Σ̂ = (1 − λ) S + λ (tr S / D) I."""
    if lam >= 1.0:
        return parts["delta"] / parts["mean_eigen"]
    shrunk = (1 - lam) * parts["eigen"] + lam * parts["mean_eigen"]
    # outside the row space of S, Σ̂ acts as λ (tr S / D)
    return parts["vt"].T @ (parts["inside"] / shrunk) + parts["outside"] / (lam * parts["mean_eigen"])


def fit_rows(parts: dict, cfg, style, base: dict) -> list[dict]:
    """All rows (one per λ) of one fit: AUROC, recall and FPR at the target, θ on thr and on fit."""
    names = cfg.splits.names
    fit, thr, test = parts[str(names.fit)], parts[str(names.thr)], parts[str(names.test)]
    positive_label = int(cfg.labels.positive)
    alpha = float(cfg.thresholds.target_fpr)
    method = str(cfg.thresholds.quantile_method)
    x = fit.x.astype(np.float64)
    fit_pos = fit.y == positive_label
    grid = [float(v) for v in style.lambda_grid]
    svd = decompose(x, fit_pos)
    formulas = {str(name): formula_lambda(str(name), svd["residuals"]) for name in style.formula_estimators}
    labels = [(FIXED, lam) for lam in grid] + list(formulas.items())
    beta = np.stack([solve(svd, lam) for _, lam in labels])
    scores = {name: part.x.astype(np.float64) @ beta.T for name, part in (("fit", fit), ("thr", thr), ("test", test))}
    test_pos = test.y == positive_label
    thr_neg = thr.y != positive_label
    rows = []
    for k, (estimator, lam) in enumerate(labels):
        theta_thr = np.quantile(scores["thr"][thr_neg, k], 1 - alpha, method=method)
        theta_fit = np.quantile(scores["fit"][~fit_pos, k], 1 - alpha, method=method)
        s = scores["test"][:, k]
        rows.append({**base, "estimator": estimator, "lam": lam, "n_train": int(len(fit.y)),
                     "auroc": float(roc_auc_score(test_pos, s)),
                     "recall": float((s[test_pos] > theta_thr).mean()),
                     "fpr_thr": float((s[~test_pos] > theta_thr).mean()),
                     "fpr_fit": float((s[~test_pos] > theta_fit).mean()),
                     "recall_fit": float((s[test_pos] > theta_fit).mean())})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="2 concepts and 1 seed per cell, written to <out_dir>/quick")
    parser.add_argument("--cells", nargs="*", default=None, help="only these cells, e.g. qwen7b_mwe_L18")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    log = logging.getLogger("shrinkage")
    cfg = load_config(root=ROOT)
    style = OmegaConf.load(ROOT / "configs" / "shrinkage.yaml").shrinkage
    out_dir = ROOT / str(style.out_dir) / ("quick" if args.quick else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in style.seeds][: 1 if args.quick else None]
    todo = []
    for cell in style.cells:
        name = cell_name(cell)
        if args.cells and name not in args.cells:
            continue
        concepts = list(Plan.from_config(cfg, str(cell.plan)).concepts)[: 2 if args.quick else None]
        path = out_dir / f"{name}.parquet"
        if path.exists():
            print(f"skip {name}: {path.relative_to(ROOT).as_posix()} exists")
            continue
        todo.append((cell, name, concepts, path))
    total = sum(len(concepts) * len(seeds) * len(cell.n_grid) for cell, _, concepts, _ in todo)
    print(f"{len(todo)} cells, {total} fits, {len(style.lambda_grid) + len(style.formula_estimators)} values of lambda per fit")
    started = time.perf_counter()
    inputs, opened = None, None
    with tqdm(total=total, unit="fit", dynamic_ncols=True, smoothing=0.05) as bar:
        for cell, name, concepts, path in todo:
            plan = Plan.from_config(cfg, str(cell.plan))
            key = (str(cell.model), str(cell.dataset), plan.cache)
            if key != opened:
                bar.set_description(f"opening {cell.model} {cell.dataset}")
                inputs, opened = PipelineInputs(cfg, ROOT, str(cell.model), str(cell.dataset), plan.cache, True, log), key
            bar.set_description(f"{name} ({cell.role})")
            rows = []
            for seed in seeds:
                for n in (int(v) for v in cell.n_grid):
                    for concept in concepts:
                        setting = Setting(experiment=EXPERIMENT, task_id=EXPERIMENT, model=str(cell.model),
                                          dataset=str(cell.dataset), concept=concept, layer=int(cell.layer), layer_rule="fixed",
                                          estimator="oas", n_target=n, seed=seed)
                        base = {"model": str(cell.model), "dataset": str(cell.dataset), "layer": int(cell.layer),
                                "role": str(cell.role), "concept": concept, "n_target": n, "seed": seed}
                        rows.extend(fit_rows(select_parts(inputs, setting, cfg, log), cfg, style, base))
                        bar.update(1)
            pd.DataFrame(rows).to_parquet(path, index=False)
            bar.write(f"wrote {path.relative_to(ROOT).as_posix()} ({len(rows)} rows)")
    print(f"finished in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
