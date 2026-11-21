"""Gate table v1, the false-rejection sweep and the known-good repetition study (Section 5.4, Task T16).

    names = known_good(e1_metrics, cfg)                    # fixed before the study runs
    study = repetition_study(inputs, names, cfg)           # 200 random-label gate evaluations
    classes = classify(gate_rows, cfg)                     # true / false / mixed rejections per cut-off
    counts = sweep_counts(classes)

A unit is a dataset (`tqa`, `halud`, `haluqa`) or an MWE result concept, at the
swept layer. At each sweep point, a gate's rejections of one unit are classified
from the decisions of its settings (Section 5.4, before E3 exists: every
estimator at n = 1,000):

- `true`: every estimator, at every n present, rejects in at least `min_seeds` of the seeds
  (v1 rows have one n per unit; T23's v2 passes E3's rows, so the n axis enters);
- `false`: rejected under one estimator only, or in one seed only;
- `mixed`: rejected, but neither of the above (reported separately);
- `none`: no setting rejected.

The surface gate does not depend on an estimator, so its unit is `true` when at
least `min_seeds` seeds reject and `false` when one seed does.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from statsmodels.stats.proportion import proportion_confint

from probepipe.gates.decisions import REJECT, SURFACE, WARN, decide, random_label_cutoff
from probepipe.gates.random_label import random_label_gate
from probepipe.stats.select import concept_values

TRUE, FALSE, MIXED, NONE = "true", "false", "mixed", "none"
UNIT = ["dataset", "concept", "gate", "sweep_point"]
CELL = ("estimator", "n_target")  # a true rejection needs every estimator at every n (Section 5.4)
_WILSON = "wilson"


def known_good(metrics: pd.DataFrame, cfg: DictConfig) -> pd.Series:
    """The `known_good_concepts` result concepts with the highest concept-mean E1 AUROC.

    Section 5.4: under the chosen closed-form variant (`pipeline.estimator`), at
    `gate_table.known_good_layer_rule`, on `gate_table.known_good_eval_split`,
    real labels, averaged over seeds. Returns the AUROC of the chosen concepts,
    best first.
    """
    spec = cfg.gate_table
    where = {
        "experiment": str(spec.source_experiment),
        "layer_rule": str(spec.known_good_layer_rule),
        "estimator": str(cfg.pipeline.estimator),
        "eval_split": str(spec.known_good_eval_split),
        "label_mode": str(cfg.pipeline.real_labels),
        "threshold_rule": "none",
    }
    values = concept_values(metrics, "auroc", where).sort_values(ascending=False, kind="mergesort")
    return values.head(int(cfg.gates.false_rejection.known_good_concepts))


def study_repetitions(evaluation: int, cfg: DictConfig) -> range:
    """The shuffle repetitions of one study evaluation: blocks of `repetitions` after `study_first_repetition`."""
    size = int(cfg.gates.random_label.repetitions)
    first = int(cfg.gate_table.study_first_repetition) + evaluation * size
    return range(first, first + size)


@dataclass(frozen=True)
class StudySetting:
    concept: str
    layer: int
    estimator: str
    seed: int
    n_target: int


def repetition_study(inputs, settings: list[StudySetting], fit_parts, refit_for, cfg: DictConfig,
                     log: logging.Logger | None = None) -> pd.DataFrame:
    """`known_good_repetitions` independent random-label gate evaluations per setting.

    `fit_parts(setting) -> (fit, thr)` gives the setting's rows and
    `refit_for(setting, fit) -> refit` the bound refit (both from T09's runner).
    Evaluation k uses the repetitions `study_repetitions(k)`, disjoint from the
    canonical 0 … 4 and from each other. Each evaluation's decision is taken at
    the canonical δ; its stored statistic gives the decisions at the other δ.
    """
    log = log or logging.getLogger(__name__)
    records = []
    for setting in settings:
        fit, thr = fit_parts(setting)
        refit = refit_for(setting, fit)
        for evaluation in range(int(cfg.gates.false_rejection.known_good_repetitions)):
            reps = study_repetitions(evaluation, cfg)
            result = random_label_gate(
                fit.x, fit.y, fit.items, thr.x, thr.y, thr.items, refit, setting.seed, cfg, repetitions=reps
            )
            records.append(
                {
                    "concept": setting.concept, "layer": setting.layer, "estimator": setting.estimator,
                    "seed": setting.seed, "n_target": setting.n_target, "evaluation": evaluation,
                    "first_repetition": reps.start, "last_repetition": reps.stop - 1,
                    "statistic": result.statistic, "cutoff": result.cutoff, "decision": result.decision,
                    "shuffled_aurocs": list(result.shuffled_aurocs),
                }
            )
            log.info("study %s evaluation %s median %.4f %s", setting.concept, evaluation, result.statistic, result.decision)
    return pd.DataFrame.from_records(records)


def wilson(rejections: int, evaluations: int, cfg: DictConfig) -> tuple[float, float]:
    """Wilson interval of a rejection rate at `gate_table.wilson_confidence`."""
    alpha = 1 - float(cfg.gate_table.wilson_confidence)
    low, high = proportion_confint(rejections, evaluations, alpha=alpha, method=_WILSON)
    return float(low), float(high)


def study_rates(study: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """False-rejection rate of the random-label gate on the known-good settings at every δ."""
    spec = cfg.gates.random_label
    deltas = [float(spec.delta)] + [float(value) for value in spec.sweep_delta]
    records = []
    for point, delta in enumerate(deltas):
        cutoff = random_label_cutoff(point, cfg)
        rejected = int((study["statistic"] > cutoff).sum())
        low, high = wilson(rejected, len(study), cfg)
        records.append({"sweep_point": point, "delta": delta, "cutoff": cutoff, "rejections": rejected,
                        "evaluations": int(len(study)), "rate": rejected / len(study), "wilson_low": low, "wilson_high": high})
    return pd.DataFrame.from_records(records)


def classify_unit(rows: pd.DataFrame, cfg: DictConfig) -> str:
    """Section 5.4 class of one unit's settings at one sweep point."""
    min_seeds = int(cfg.gates.false_rejection.min_seeds)
    rejected = rows[rows["decision"] == REJECT]
    if rejected.empty:
        return NONE
    if (rows["gate"] == SURFACE).all():
        seeds = rejected["seed"].nunique()
        return TRUE if seeds >= min_seeds else FALSE if seeds == 1 else MIXED
    keys = [column for column in CELL if column in rows.columns]
    cells = pd.MultiIndex.from_frame(rows[keys].drop_duplicates())
    per_cell = rejected.groupby(keys)["seed"].nunique().reindex(cells, fill_value=0)
    if (per_cell >= min_seeds).all():
        return TRUE
    if rejected["estimator"].nunique() == 1 or rejected["seed"].nunique() == 1:
        return FALSE
    return MIXED


def classify(gate_rows: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """The class of every (dataset, concept, gate, sweep point) unit, with its counts."""
    records = []
    for key, rows in gate_rows.groupby(UNIT, sort=True):
        records.append(
            {
                **dict(zip(UNIT, key)),
                "cutoff": float(rows["cutoff"].iloc[0]),
                "settings": int(len(rows)),
                "rejected": int((rows["decision"] == REJECT).sum()),
                "warned": int((rows["decision"] == WARN).sum()),
                "class": classify_unit(rows, cfg),
            }
        )
    return pd.DataFrame.from_records(records)


def sweep_counts(classes: pd.DataFrame) -> pd.DataFrame:
    """Per gate and sweep point: units evaluated, true / false / mixed rejections, false-rejection rates."""
    out = []
    for (gate, point), rows in classes.groupby(["gate", "sweep_point"], sort=True):
        counts = rows["class"].value_counts()
        true, false, mixed = (int(counts.get(name, 0)) for name in (TRUE, FALSE, MIXED))
        rejected = true + false + mixed
        out.append(
            {
                "gate": gate, "sweep_point": int(point), "cutoff": float(rows["cutoff"].iloc[0]),
                "units": int(len(rows)), "warned_units": int((rows["warned"] > 0).sum()),
                "rejected_units": rejected, "true": true, "false": false, "mixed": mixed,
                "false_share_of_rejections": false / rejected if rejected else np.nan,
                "false_rate_per_unit": false / len(rows),
            }
        )
    return pd.DataFrame.from_records(out)


def check_decisions(gate_rows: pd.DataFrame, cfg: DictConfig) -> int:
    """T10 (d): every stored (cutoff, decision) is what `decide` gives for the stored statistic; returns rows checked."""
    for row in gate_rows.itertuples(index=False):
        cutoff, decision = decide(row.gate, row.statistic, int(row.sweep_point), cfg)
        if not (np.isclose(cutoff, row.cutoff) and decision == row.decision):
            raise ValueError(f"row does not reproduce: {row}")
    return int(len(gate_rows))


def majority(decisions: pd.Series, cfg: DictConfig) -> str:
    """The decision of at least `min_seeds` seeds (reject before warn); otherwise pass."""
    min_seeds = int(cfg.gates.false_rejection.min_seeds)
    counts = decisions.value_counts()
    for name in (REJECT, WARN):
        if counts.get(name, 0) >= min_seeds:
            return name
    return "pass"

