"""The logistic baselines `cvlr` and `copylr` (Section 3.5, Task T08).

Both subclass the T05 `DirectionEstimator`, so input checks, class means and
timing come from the base class. `cvlr` searches the 22 λ × 2 scalings grid of
`directions.cvlr` by mean AUROC over the split manifest's five `cv_fold`
folds, breaks ties toward the larger λ (then the earlier scaling), and refits
on all fit rows; `fit_seconds` includes the grid. `copylr` fits once with
λ = `lambda_copied`, raw scaling. Every fit is
`LogisticRegression(C=1/λ, solver, max_iter, tol, fit_intercept, class_weight)`;
`penalty` and `l1_ratio` are never passed (deprecated in sklearn 1.9.1).

`cvlr` needs the fold of every row, which the T05 signature does not carry:

    direction = get_estimator("cvlr", cfg).fit(acts, labels, item_ids, seed, cv_fold=folds)

where `folds` is the manifest's `cv_fold` column for the same rows. Estimators
that need it have `needs_cv_fold = True`.

β is returned in raw activation space: with z-scoring, β = w / σ, so
β · x differs from the sklearn decision function only by a constant. Both
estimators always set `scale_mean` and `scale_std` (Section 2.4.4 requires
them for scaled estimators); for raw scaling they are 0 and 1.
"""

from __future__ import annotations

import json
import logging
import math
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from probepipe.config.loader import repo_root
from probepipe.directions.base import Direction, DirectionError, DirectionEstimator, FitParts

log = logging.getLogger(__name__)

RAW = "raw"
ZSCORE = "zscore"
CV_GRID_COLUMNS = ("lambda", "C", "scaling", "mean_auroc", "convergence_warnings", "chosen")


class _Logistic(DirectionEstimator):
    """Shared settings of `cvlr` and `copylr`: the `directions.cvlr` solver block."""

    needs_cv_fold = False

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        spec = cfg.directions.cvlr
        if bool(spec.pass_penalty) or bool(spec.pass_l1_ratio):
            raise DirectionError(f"{self.name}: penalty and l1_ratio are never passed (sklearn 1.9.1)")
        self.settings = {
            "solver": str(spec.solver),
            "max_iter": int(spec.max_iter),
            "tol": float(spec.tol),
            "fit_intercept": bool(spec.fit_intercept),
            "class_weight": spec.class_weight,
        }

    def _refit(self, x: np.ndarray, labels: np.ndarray, lam: float, scaling: str, details: dict) -> FitParts:
        """Fit on all rows; return β in raw space and the scaling statistics."""
        model, mean, std, warned = _fit_logistic(x, labels, lam, scaling, self.settings)
        if warned:
            log.warning("%s: %d convergence warning(s) in the final fit (λ = %s, %s)", self.name, warned, lam, scaling)
        weights = np.asarray(model.coef_[0], dtype=x.dtype)
        details = dict(details, scaling=scaling, model=model, refit_convergence_warnings=warned)
        return FitParts(beta=weights / std, lam=lam, scale_mean=mean, scale_std=std, details=details)


class CrossValidatedLogistic(_Logistic):
    """`cvlr`: λ and scaling chosen by grouped 5-fold CV AUROC on the fit rows."""

    name = "cvlr"
    needs_cv_fold = True

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        spec = cfg.directions.cvlr
        self.lambdas = [float(value) for value in spec.lambdas]
        self.scalings = [str(value) for value in spec.scalings]
        if str(spec.tie_break) != "larger_lambda":
            raise DirectionError(f"cvlr: unknown tie_break {spec.tie_break}")
        self.n_folds = int(cfg.splits.n_cv_folds)
        self.n_jobs = int(cfg.n_jobs)
        self._cv_fold: np.ndarray | None = None

    def fit(self, acts, labels, item_ids, seed: int, cv_fold=None) -> Direction:
        """As the base class, plus the manifest's `cv_fold` for every row."""
        if cv_fold is None:
            raise DirectionError("cvlr: pass the split manifest's cv_fold for every row")
        self._cv_fold = _check_folds(cv_fold, item_ids, labels, self.n_folds, self.positive)
        try:
            return super().fit(acts, labels, item_ids, seed)
        finally:
            self._cv_fold = None

    def _fit(self, x, labels, item_ids, seed, mu_pos, mu_neg) -> FitParts:
        folds = self._cv_fold
        grid = [(lam, scaling) for lam in self.lambdas for scaling in self.scalings]
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(_cross_validate)(x, labels, folds, lam, scaling, self.n_folds, self.settings)
            for lam, scaling in grid
        )
        means = [mean for mean, _ in results]
        order = {scaling: index for index, scaling in enumerate(self.scalings)}
        best = max(range(len(grid)), key=lambda i: (means[i], grid[i][0], -order[grid[i][1]]))
        lam, scaling = grid[best]
        frame = pd.DataFrame(
            {
                "lambda": [g[0] for g in grid],
                "C": [1 / g[0] for g in grid],
                "scaling": [g[1] for g in grid],
                "mean_auroc": means,
                "convergence_warnings": [count for _, count in results],
                "chosen": [index == best for index in range(len(grid))],
            },
            columns=list(CV_GRID_COLUMNS),
        )
        warned = int(frame["convergence_warnings"].sum())
        if warned:
            log.warning("cvlr: %d convergence warning(s) across the CV grid", warned)
        details = {"cv_grid": frame, "cv_auroc": means[best], "cv_convergence_warnings": warned}
        return self._refit(x, labels, lam, scaling, details)


class CopiedLogistic(_Logistic):
    """`copylr`: one fit with the copied λ of `results/derived/lambda_copied.json`, raw scaling.

    `lam` overrides the file, for tests and for T17 before the file exists.
    """

    name = "copylr"

    def __init__(self, cfg, lam: float | None = None) -> None:
        super().__init__(cfg)
        self.scaling = str(cfg.directions.copylr.scaling)
        self._lam = lam

    def lambda_copied(self) -> float:
        """The copied λ: the override if given, else the value in `lambda_copied.json`."""
        if self._lam is not None:
            return _positive(float(self._lam))
        path = repo_root() / str(self.cfg.directions.copylr.lambda_file)
        if not path.is_file():
            raise DirectionError(f"copylr: {path} does not exist yet (T17 step 1 writes it)")
        record = json.loads(path.read_text(encoding="utf-8"))
        if "lambda" not in record:
            raise DirectionError(f"copylr: {path} has no 'lambda' field")
        if "scaling" in record and str(record["scaling"]) != self.scaling:
            raise DirectionError(f"copylr: {path} was chosen with {record['scaling']}, not {self.scaling}")
        return _positive(float(record["lambda"]))

    def _fit(self, x, labels, item_ids, seed, mu_pos, mu_neg) -> FitParts:
        return self._refit(x, labels, self.lambda_copied(), self.scaling, {})


def _positive(lam: float) -> float:
    if not (math.isfinite(lam) and lam > 0):
        raise DirectionError(f"λ must be a positive finite number, got {lam}")
    return lam


def _check_folds(cv_fold, item_ids, labels, n_folds: int, positive: int) -> np.ndarray:
    """The manifest's folds as int64; every fold present, items never split, both classes per fold."""
    folds = np.asarray(cv_fold)
    items = np.asarray(item_ids, dtype=object)
    y = np.asarray(labels)
    if folds.shape != items.shape or folds.ndim != 1:
        raise DirectionError("cvlr: cv_fold must have one entry per row")
    if not np.issubdtype(folds.dtype, np.integer):
        raise DirectionError(f"cvlr: cv_fold must be integers, got {folds.dtype}")
    folds = folds.astype(np.int64)
    if set(np.unique(folds).tolist()) != set(range(n_folds)):
        raise DirectionError(f"cvlr: cv_fold must use exactly the folds 0..{n_folds - 1} (rows outside fit?)")
    if pd.DataFrame({"item": items, "fold": folds}).groupby("item")["fold"].nunique().gt(1).any():
        raise DirectionError("cvlr: the rows of one item are in different folds")
    for fold in range(n_folds):
        held = y[folds == fold]
        if not ((held == positive).any() and (held != positive).any()):
            raise DirectionError(f"cvlr: fold {fold} does not contain both classes")
    return folds


def _scale(x: np.ndarray, scaling: str) -> tuple[np.ndarray, np.ndarray]:
    """(mean, std) for z-scoring; zeros and ones for raw. A zero std becomes 1."""
    if scaling == RAW:
        return np.zeros(x.shape[1], dtype=x.dtype), np.ones(x.shape[1], dtype=x.dtype)
    if scaling == ZSCORE:
        std = x.std(axis=0)
        return x.mean(axis=0), np.where(std > 0, std, 1)
    raise DirectionError(f"unknown scaling {scaling}")


def _fit_logistic(x, labels, lam: float, scaling: str, settings: dict):
    """One `LogisticRegression` fit; returns (model, mean, std, convergence warnings)."""
    mean, std = _scale(x, scaling)
    model = LogisticRegression(C=1 / lam, **settings)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit((x - mean) / std, labels)
    warned = sum(issubclass(item.category, ConvergenceWarning) for item in caught)
    return model, mean, std, warned


def _cross_validate(x, labels, folds, lam: float, scaling: str, n_folds: int, settings: dict):
    """Mean held-out AUROC of one grid point over the folds, and its convergence-warning count.

    The z-scoring statistics come from the training folds only.
    """
    aurocs = []
    warned = 0
    for fold in range(n_folds):
        train = folds != fold
        model, mean, std, count = _fit_logistic(x[train], labels[train], lam, scaling, settings)
        warned += count
        held = model.decision_function((x[~train] - mean) / std)
        aurocs.append(roc_auc_score(labels[~train], held))
    return float(np.mean(aurocs)), warned
