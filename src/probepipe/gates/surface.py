"""Surface-feature gate (Section 5.2).

A logistic regression on the nine standardised answer features, fitted on the
fit split and scored on the threshold split. The test split is never read.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probepipe.data.manifest import SURFACE_COLUMNS
from probepipe.gates.decisions import SURFACE, GateResult, decide
from probepipe.gates.rows import concat_gate_rows, to_gate_rows
from probepipe.metrics import auroc

_RESULTS_ROLE = "results"


def surface_gate(rows: pd.DataFrame, splits: pd.DataFrame, seed: int, cfg: DictConfig) -> GateResult:
    """Fit the surface classifier on fit rows; AUROC on thr rows; decide.

    `rows` holds `row_id`, `label` and the nine surface columns; `splits` is the
    split manifest of `seed`. Rows absent from `splits` are an error. A feature
    that is constant on the fit rows is scaled to zero by `StandardScaler`, so
    all-constant features give constant scores and AUROC 0.5.
    """
    if (splits["seed"] != seed).any():
        raise ValueError(f"split manifest is not for seed {seed}")
    table = rows[["row_id", "label", *SURFACE_COLUMNS]].merge(
        splits[["row_id", "split"]], on="row_id", how="left", validate="one_to_one"
    )
    if table["split"].isna().any():
        raise ValueError("some rows are missing from the split manifest")
    if table[list(SURFACE_COLUMNS)].isna().any().any():
        raise ValueError("surface features are missing; run scripts/add_surface_features.py")
    names = cfg.splits.names
    fit = table[table["split"] == str(names.fit)]
    thr = table[table["split"] == str(names.thr)]
    spec = cfg.gates.surface
    x_fit = fit[list(SURFACE_COLUMNS)].to_numpy(dtype=np.float64)
    x_thr = thr[list(SURFACE_COLUMNS)].to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(x_fit)
    classifier = LogisticRegression(
        C=float(spec.classifier_C), solver=str(spec.solver), max_iter=int(spec.max_iter)
    ).fit(scaler.transform(x_fit), fit["label"].to_numpy())
    scores = classifier.decision_function(scaler.transform(x_thr)).astype(np.float64)
    statistic = float(auroc(thr["label"].to_numpy(), scores))
    cutoff, decision = decide(SURFACE, statistic, 0, cfg)
    return GateResult(SURFACE, statistic, cutoff, decision, int(len(fit)), int(len(thr)))


def result_concepts(cfg: DictConfig) -> list[str]:
    """The 40 MWE result concepts of `concepts.yaml` (held-out concepts excluded)."""
    return sorted(str(entry.name) for entry in cfg.concepts.entries if str(entry.role) == _RESULTS_ROLE)


def surface_gate_rows(
    rows_by_dataset: Mapping[str, pd.DataFrame],
    splits_for: Callable[[str, int], pd.DataFrame],
    run_id: str,
    cfg: DictConfig,
) -> pd.DataFrame:
    """Canonical surface-gate rows for every dataset, MWE concept and experiment seed.

    A dataset whose rows carry one concept equal to its name gives one row per
    seed. A multi-concept dataset (MWE) is restricted to the result concepts
    and gives a pooled row (`concept = gates.placeholders.pooled_mwe_concept`)
    plus one row per concept, per seed.
    """
    placeholders = cfg.gates.placeholders
    keep = set(result_concepts(cfg))
    frames = []
    for dataset, rows in rows_by_dataset.items():
        concepts = sorted(rows["concept"].unique())
        single = concepts == [dataset]
        for seed in [int(value) for value in cfg.seeds.experiments]:
            splits = splits_for(dataset, seed)
            if single:
                groups = [(dataset, rows)]
            else:
                pooled = rows[rows["concept"].isin(keep)]
                groups = [(str(placeholders.pooled_mwe_concept), pooled)]
                present = sorted(set(concepts) & keep)
                groups += [(concept, pooled[pooled["concept"] == concept]) for concept in present]
            for concept, part in groups:
                result = surface_gate(part, splits[splits["row_id"].isin(part["row_id"])], seed, cfg)
                frames.append(
                    to_gate_rows(
                        result,
                        run_id=run_id,
                        model=str(placeholders.model),
                        dataset=dataset,
                        concept=concept,
                        layer=int(placeholders.layer),
                        estimator=str(placeholders.estimator),
                        n_train=int(result.n_fit_rows),
                        n_target=int(placeholders.n_target),
                        seed=seed,
                        cfg=cfg,
                    )
                )
    return concat_gate_rows(frames)
