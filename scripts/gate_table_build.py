"""Task T16, `python scripts/gate_table.py build ...`: assemble gate table v1.

Reads only result files and manifests:
- the E1 gate and metrics files (`gate_table.source_run`);
- the three dataset runs (`GATE_tqa`, `GATE_halud`, `GATE_haluqa`);
- the repetition-study run;
- the row manifests and split files, for the surface gate.

It writes:
- `results/runs/<run_id>/gate.parquet`, covering (i) the surface gate (every dataset, pooled MWE and each
  MWE result concept, 3 seeds), (ii) signal and random-label rows of the three datasets, (iii) the
  sweep rows, and (iv) the 200 known-good random-label evaluations (their `run_id` is the study run);
- `results/canonical/gate_table_v1.csv`: one row per (dataset, concept, gate, estimator), aggregated
  over seeds, with the Section 5.4 class and the reason in words;
- `results/derived/GATES_tables.md` and `report/figures/draft/fig_GATE_sweep.pdf`.

Fails (exit 1) when acceptance test (a), (b), (c) or (d) of T16 fails.
"""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from probepipe.data.manifest import SURFACE_COLUMNS, rows_path
from probepipe.gates import RANDOM_LABEL, REJECT, SIGNAL, SURFACE, WARN, concat_gate_rows, surface_gate_rows, sweep, write_gate_rows
from probepipe.gates.table import FALSE, MIXED, TRUE, UNIT, check_decisions, classify, majority, study_rates, sweep_counts
from probepipe.logging.run import start_run
from probepipe.pipeline import Plan, RunPaths
from probepipe.pipeline.layers import read_swept_layer, resolve_layer
from probepipe.splits import read_splits, splits_path

TABLES = "results/derived/GATES_tables.md"
FIGURE = "report/figures/draft/fig_GATE_sweep.pdf"
STUDY_FILE = "repetition_study.parquet"
RESULT_EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
HALUQA = "haluqa"
MWE = "mwe"
CLASS_COLORS = {TRUE: "#2ca02c", FALSE: "#d62728", MIXED: "#ff7f0e"}
PANEL_INCHES = (4.2, 3.4)
RUN_TIME = "%Y%m%d-%H%M%S"


def _run_time(run_id: str) -> datetime:
    return datetime.strptime("-".join(run_id.split("-")[:2]), RUN_TIME)


def surface_rows(root: Path, cfg, run_id: str) -> pd.DataFrame:
    """Canonical surface rows: every dataset, pooled MWE and each MWE result concept, the experiment seeds."""
    columns = ["row_id", "item_id", "concept", "label", *SURFACE_COLUMNS]
    datasets = [str(name) for name in cfg.data.build_datasets]
    rows = {name: pd.read_parquet(rows_path(cfg, root, name), columns=columns) for name in datasets}

    def splits_for(dataset: str, seed: int) -> pd.DataFrame:
        return read_splits(splits_path(cfg, root, dataset, seed))

    return surface_gate_rows(rows, splits_for, run_id, cfg)


def check_surface(mine: pd.DataFrame, theirs: pd.DataFrame) -> int:
    """The surface rows recomputed here equal the ones T14 and the dataset runs wrote."""
    key = ["dataset", "concept", "seed"]
    other = theirs[(theirs["gate"] == SURFACE) & (theirs["sweep_point"] == 0)][[*key, "statistic", "decision"]]
    merged = other.merge(mine[mine["sweep_point"] == 0][[*key, "statistic", "decision"]], on=key, suffixes=("", "_t16"))
    if len(merged) != len(other) or not np.allclose(merged["statistic"], merged["statistic_t16"]) \
            or (merged["decision"] != merged["decision_t16"]).any():
        raise SystemExit("recomputed surface rows differ from the stored ones")
    return int(len(merged))


def study_rows(study: pd.DataFrame, study_run: str, e1_gates: pd.DataFrame, model: str, cfg) -> pd.DataFrame:
    """The study evaluations as gate rows (canonical δ and the δ sweep), `run_id` = the study run."""
    key = ["concept", "layer", "estimator", "seed"]
    n_train = e1_gates[e1_gates["gate"] == RANDOM_LABEL].drop_duplicates(key).set_index(key)["n_train"]
    frame = pd.DataFrame(
        {
            "run_id": study_run, "model": model, "dataset": MWE,
            "concept": study["concept"], "layer": study["layer"], "estimator": study["estimator"],
            "n_train": [int(n_train.loc[tuple(row)]) for row in study[key].itertuples(index=False)],
            "n_target": study["n_target"], "seed": study["seed"], "gate": RANDOM_LABEL,
            "statistic": study["statistic"], "cutoff": study["cutoff"], "decision": study["decision"], "sweep_point": 0,
        }
    )
    canonical = concat_gate_rows([frame])
    return concat_gate_rows([canonical, sweep(canonical, cfg)])


def check_haluqa(root: Path, cfg) -> list[str]:
    """Acceptance (c): no metrics file has `haluqa` under an E1 … E6 experiment."""
    problems = []
    for path in sorted((root / str(cfg.pipeline.results_dir)).glob("*/" + str(cfg.pipeline.metrics_file))):
        metrics = pd.read_parquet(path, columns=["experiment", "dataset"])
        bad = metrics[(metrics["dataset"] == HALUQA) & metrics["experiment"].isin(RESULT_EXPERIMENTS)]
        if len(bad):
            problems.append(f"(c) {path.parent.name}: {len(bad)} haluqa rows under {sorted(bad['experiment'].unique())}")
    return problems


def check_commit_order(root: Path, cfg, study_run: str) -> list[str]:
    """Acceptance (d): the known-good list was committed before the study run started."""
    relative = str(cfg.gate_table.known_good_path)
    log = subprocess.run(
        ["git", "log", "--diff-filter=AM", "--format=%H %ct", "--reverse", "--", relative],
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout.split()
    if not log:
        return ["(d) the known-good list was never committed"]
    first_commit = datetime.fromtimestamp(int(log[1]))
    started = _run_time(study_run)
    if first_commit >= started:
        return [f"(d) the list was first committed at {first_commit}, after the study started at {started}"]
    return []


def reason(row) -> str:
    """The reason for a rejection or warning, in words."""
    stat, cut = row.statistic, row.cutoff
    if row.decision == REJECT and row.gate == SIGNAL:
        return f"probe AUROC on thr {stat:.3f} is below {cut:.2f}: the concept is not readable by {row.estimator} at this layer"
    if row.decision == REJECT and row.gate == RANDOM_LABEL:
        return f"median shuffled-label AUROC {stat:.3f} is above {cut:.2f}: the configuration fits random labels"
    if row.decision == REJECT and row.gate == SURFACE:
        return (f"answer surface features alone give AUROC {stat:.3f} (at least {cut:.2f}): the labels are readable "
                "from the answer form; excluded from E1-E6")
    if row.decision == WARN:
        return f"surface AUROC {stat:.3f} is in the warn band: kept in the results and marked"
    return ""


def gate_table(gates: pd.DataFrame, classes: pd.DataFrame, aurocs: pd.DataFrame, cfg, excluded: set[str],
               classes_n1000: pd.DataFrame | None = None) -> pd.DataFrame:
    """Gate table: one row per (dataset, concept, gate, estimator), aggregated over the seeds.

    `unit_class` is the Section 5.4 class from `classes`; with `classes_n1000` (T23, v2 content) the
    n = 1,000 class of v1 is kept beside it as `unit_class_n1000`.
    """
    canonical = gates[gates["sweep_point"] == 0]
    unit_class = classes[classes["sweep_point"] == 0].set_index(["dataset", "concept", "gate"])["class"]
    unit_n1000 = None
    if classes_n1000 is not None:
        unit_n1000 = classes_n1000[classes_n1000["sweep_point"] == 0].set_index(["dataset", "concept", "gate"])["class"]
    records = []
    for key, rows in canonical.groupby(["dataset", "concept", "gate", "estimator", "layer"], sort=True):
        dataset, concept, gate, estimator, layer = key
        decision = majority(rows["decision"], cfg)
        summary = rows.iloc[0].copy()
        summary["statistic"] = float(rows["statistic"].median())
        summary["decision"] = decision
        if gate == SURFACE:
            auroc = aurocs[(aurocs["dataset"] == dataset) & (aurocs["concept"] == concept)]["auroc"].mean()
        else:
            auroc = aurocs[(aurocs["dataset"] == dataset) & (aurocs["concept"] == concept)
                           & (aurocs["estimator"] == estimator)]["auroc"].mean()
        records.append(
            {
                "dataset": dataset, "concept": concept, "gate": gate, "estimator": estimator, "layer": int(layer),
                "seeds": int(rows["seed"].nunique()), "statistic_median": float(rows["statistic"].median()),
                "statistic_min": float(rows["statistic"].min()), "statistic_max": float(rows["statistic"].max()),
                "cutoff": float(rows["cutoff"].iloc[0]), "decision": decision,
                "seeds_rejected": int((rows["decision"] == REJECT).sum()), "seeds_warned": int((rows["decision"] == WARN).sum()),
                "unit_class": str(unit_class.get((dataset, concept, gate), "")),
                **({} if unit_n1000 is None else {"unit_class_n1000": str(unit_n1000.get((dataset, concept, gate), ""))}),
                "pipeline_test_auroc": float(auroc) if pd.notna(auroc) else np.nan,
                "note": str(cfg.gate_table.excluded_label) if dataset in excluded else "",
                "reason": reason(summary),
            }
        )
    return pd.DataFrame.from_records(records)


def markdown(frame: pd.DataFrame, digits: int = 4) -> str:
    def cell(value) -> str:
        if isinstance(value, float):
            return "" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value).replace("|", r"\|")

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, "|" + "---|" * len(frame.columns), *body])


def x_value(gate: str, cutoff: float) -> float:
    """Where a sweep point sits on the figure's x axis: the cut-off, or δ for the random-label gate."""
    return cutoff - 0.5 if gate == RANDOM_LABEL else cutoff


def plot(path: Path, counts: dict[str, pd.DataFrame], cfg) -> None:
    gates_order = [SIGNAL, SURFACE, RANDOM_LABEL]
    figure, axes = plt.subplots(1, len(gates_order), figsize=(PANEL_INCHES[0] * len(gates_order), PANEL_INCHES[1]))
    n_reject = len(cfg.gates.surface.sweep_reject)
    labels = {SIGNAL: "signal cut-off (reject below)", SURFACE: "surface reject cut-off (warn at 0.60)",
              RANDOM_LABEL: "random-label δ (reject above 0.5 + δ)"}
    for axis, gate in zip(axes, gates_order):
        rows = counts["all"][counts["all"]["gate"] == gate]
        if gate == SURFACE:
            rows = rows[rows["sweep_point"] <= n_reject]
        rows = rows.assign(x=[x_value(gate, c) for c in rows["cutoff"]])
        rows = rows.drop_duplicates("x").sort_values("x")
        for name in (TRUE, FALSE, MIXED):
            axis.plot(rows["x"], rows[name], marker="o", color=CLASS_COLORS[name], label=f"{name} rejections")
        canonical = rows[rows["sweep_point"] == 0]["x"]
        if len(canonical):
            axis.axvline(float(canonical.iloc[0]), color="black", linestyle="--", linewidth=1, label="canonical")
        axis.set_xlabel(labels[gate])
        axis.set_title(gate)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("units rejected (MWE concepts + datasets)")
    axes[0].legend(fontsize="small")
    figure.suptitle("Gate sweep: rejections vs cut-off, true and false separated (Section 5.4, swept layer)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    figure.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(figure)


def n_axis_rows(root: Path, cfg, runs: list[str], swept: int) -> pd.DataFrame:
    """E3's signal and random-label rows at the swept layer, every n and estimator (T23, Section 5.4)."""
    frames = [pd.read_parquet(RunPaths.of(root, run_id, cfg).gate) for run_id in runs]
    if not frames:
        return pd.DataFrame()
    rows = pd.concat(frames, ignore_index=True)
    return rows[(rows["gate"] != SURFACE) & (rows["layer"] == swept)]


def with_n_axis(at_swept: pd.DataFrame, n_axis: pd.DataFrame) -> pd.DataFrame:
    """The swept-layer unit rows, with every unit E3 covers replaced by E3's rows (all n, all estimators)."""
    if n_axis.empty:
        return at_swept
    covered = set(zip(n_axis["dataset"], n_axis["concept"]))
    probe = at_swept["gate"] != SURFACE
    in_e3 = pd.Series([key in covered for key in zip(at_swept["dataset"], at_swept["concept"])], index=at_swept.index)
    return pd.concat([at_swept[~(probe & in_e3)], n_axis[at_swept.columns]], ignore_index=True)


def cmd_build(root: Path, cfg, study_run: str, dataset_runs: list[str], n_axis_runs: list[str] | None = None) -> None:
    spec = cfg.gate_table
    source_plan = Plan.from_config(cfg, str(spec.source_experiment))
    model = source_plan.model
    overrides = {"model": model, "dataset": source_plan.dataset, "seed": int(spec.study_seed)}
    with start_run(task_id=str(spec.task_id), owner=str(spec.owner), overrides=overrides, root=root, canonical=True) as run:
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        source = RunPaths.of(root, str(spec.source_run), cfg)
        e1_gates = pd.read_parquet(source.gate)
        e1_metrics = pd.read_parquet(source.metrics)
        ds_gates, ds_metrics = [], []
        for run_id in dataset_runs:
            paths = RunPaths.of(root, run_id, cfg)
            ds_gates.append(pd.read_parquet(paths.gate))
            ds_metrics.append(pd.read_parquet(paths.metrics))
        ds_gates = pd.concat(ds_gates, ignore_index=True)
        ds_metrics = pd.concat(ds_metrics, ignore_index=True)
        study = pd.read_parquet(RunPaths.of(root, study_run, cfg).run_dir / STUDY_FILE)

        surface = surface_rows(root, cfg, run.run_id)
        checked = check_surface(surface, pd.concat([e1_gates, ds_gates], ignore_index=True))
        log.info("surface rows recomputed %s; equal to stored %s", len(surface), checked)
        probes = concat_gate_rows(
            [e1_gates[e1_gates["gate"] != SURFACE], ds_gates[ds_gates["gate"] != SURFACE]]
        )
        studied = study_rows(study, study_run, e1_gates, model, cfg)
        gates = concat_gate_rows([concat_gate_rows([surface, sweep(surface, cfg)]), probes, studied])
        paths = RunPaths.of(root, run.run_id, cfg)
        write_gate_rows(gates, paths.gate)
        run.record_output(paths.gate)

        problems = []
        if gates["statistic"].isna().any():
            problems.append(f"(a) {int(gates['statistic'].isna().sum())} gate rows with a NaN statistic")
        reproduced = check_decisions(gates, cfg)
        problems += check_haluqa(root, cfg)
        problems += check_commit_order(root, cfg, study_run)

        n_blocks = int(cfg.models[model].blocks)
        swept = read_swept_layer(root / str(cfg.pipeline.layer_choice_file), model)
        other_rules = [rule for rule in source_plan.layer_rules if rule != str(spec.known_good_layer_rule)]
        copied = resolve_layer(other_rules[0], n_blocks, cfg, swept)
        units = gates[gates["run_id"] != study_run]
        at_swept = units[(units["gate"] == SURFACE) | (units["layer"] == swept)]
        at_copied = units[(units["gate"] != SURFACE) & (units["layer"] == copied)]
        classes_n1000 = classify(at_swept, cfg)
        n_axis = n_axis_rows(root, cfg, list(n_axis_runs or []), swept)
        classes = classify(with_n_axis(at_swept, n_axis), cfg) if len(n_axis) else classes_n1000
        changed = classes.merge(classes_n1000, on=UNIT, suffixes=("", "_n1000"))
        changed = changed[changed["class"] != changed["class_n1000"]]
        mwe_concepts = classes[(classes["dataset"] == MWE) & (classes["concept"] != MWE)]
        counts = {
            "all": sweep_counts(classes),
            "mwe_concepts": sweep_counts(mwe_concepts),
            "datasets": sweep_counts(classes[classes["dataset"] != MWE]),
            "copied": sweep_counts(classify(at_copied, cfg)),
        }

        test = str(cfg.splits.names.test)
        auroc_rows = pd.concat([e1_metrics[e1_metrics["layer"] == swept], ds_metrics], ignore_index=True)
        auroc_rows = auroc_rows[(auroc_rows["metric"] == "auroc") & (auroc_rows["eval_split"] == test)
                                & (auroc_rows["label_mode"] == str(cfg.pipeline.real_labels))]
        aurocs = auroc_rows.groupby(["dataset", "concept", "estimator"])["value"].mean().rename("auroc").reset_index()
        surface_decisions = classes[(classes["gate"] == SURFACE) & (classes["sweep_point"] == 0)]
        whole = surface_decisions[surface_decisions["dataset"] == surface_decisions["concept"]]
        excluded = set(whole.loc[whole["class"] == TRUE, "dataset"])
        table = gate_table(at_swept[at_swept["run_id"] != study_run], classes, aurocs, cfg, excluded,
                           classes_n1000 if len(n_axis) else None)
        table_path = root / str(spec.table_path)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(table_path, index=False, lineterminator="\n", float_format="%.6g")

        rates = study_rates(study, cfg)
        write_tables(root / TABLES, run.run_id, study_run, dataset_runs, table, counts, rates, study, problems,
                     checked, reproduced, swept, copied, excluded, cfg, list(n_axis_runs or []), changed)
        plot(root / FIGURE, counts, cfg)
        print((root / TABLES).read_text(encoding="utf-8"))
        print(f"wrote {spec.table_path}, {TABLES}, {FIGURE}; gate file {paths.gate.relative_to(root).as_posix()}")
        print(f"run_id {run.run_id}")
        if problems:
            print("ACCEPTANCE FAIL:\n  " + "\n  ".join(problems))
            raise SystemExit(1)
        print("acceptance tests (a), (b), (c), (d): PASS")


def n_axis_note(n_axis_runs: list[str], changed: pd.DataFrame | None) -> list[str]:
    """The T23 lines saying which true-rejection definition the classes use."""
    if not n_axis_runs:
        return []
    runs = ", ".join(f"`{r}`" for r in n_axis_runs)
    lines = [
        f"**True-rejection definition: E3's n axis (v2 content, T23).** A unit E3 covers is classified over E3's rows "
        f"({runs}): `true` needs every estimator at every n to reject in at least 2 of 3 seeds. The column "
        "`unit_class_n1000` keeps the v1 (n = 1,000) class.", "",
        f"Units whose class differs from the n = 1,000 definition (all sweep points): {len(changed)}.", "",
    ]
    if len(changed):
        lines += [markdown(changed[[*UNIT, "class_n1000", "class"]]), ""]
    return lines


def write_tables(path, run_id, study_run, dataset_runs, table, counts, rates, study, problems, checked, reproduced,
                 swept, copied, excluded, cfg, n_axis_runs=(), changed=None) -> None:
    surface = table[(table["gate"] == SURFACE)]
    datasets = surface[(surface["dataset"] == surface["concept"]) & (surface["dataset"] != MWE)]
    pooled = surface[(surface["dataset"] == MWE) & (surface["concept"] == MWE)]
    concept_surface = surface[(surface["dataset"] == MWE) & (surface["concept"] != MWE)]
    flagged = table[table["decision"].isin([REJECT, WARN]) & (table["gate"] != SURFACE)]
    per_concept = study.groupby("concept").agg(evaluations=("decision", "size"),
                                               rejections=("decision", lambda d: int((d == REJECT).sum())),
                                               median_of_medians=("statistic", "median"),
                                               max_median=("statistic", "max")).reset_index()
    columns = ["dataset", "concept", "gate", "estimator", "statistic_median", "cutoff", "decision", "seeds_rejected",
               "seeds_warned", "unit_class", *(["unit_class_n1000"] if "unit_class_n1000" in table else []),
               "pipeline_test_auroc", "note", "reason"]
    count_columns = ["gate", "sweep_point", "cutoff", "units", "warned_units", "rejected_units", "true", "false", "mixed",
                     "false_share_of_rejections", "false_rate_per_unit"]
    lines = [
        f"# Gate numbers (run `{run_id}`)", "",
        "Generated by `scripts/gate_table.py build`; do not edit by hand.", "",
        f"Sources: E1 `{cfg.gate_table.source_run}`; datasets {', '.join(f'`{r}`' for r in dataset_runs)}; "
        f"repetition study `{study_run}`. Classes at the swept layer ({swept}); copied layer ({copied}) secondary.", "",
        *n_axis_note(list(n_axis_runs), changed),
        "## Surface gate per dataset (median over 3 seeds)", "",
        markdown(pd.concat([datasets, pooled])[columns]), "",
        f"Datasets excluded by the surface gate: {sorted(excluded) or 'none'}.", "",
        "## Surface gate per MWE result concept", "",
        f"{len(concept_surface)} concepts: {concept_surface['decision'].value_counts().to_dict()}; "
        f"surface AUROC median {concept_surface['statistic_median'].median():.4f}, max {concept_surface['statistic_median'].max():.4f}.", "",
        "## Signal and random-label rows that reject or warn (swept layer; decision = at least 2 of 3 seeds)", "",
        markdown(flagged[columns]) if len(flagged) else "none", "",
        "## Sweep: true / false / mixed rejections per cut-off, all units (MWE concepts, pooled MWE, datasets)", "",
        markdown(counts["all"][count_columns]), "",
        "## Sweep, MWE result concepts only", "",
        markdown(counts["mwe_concepts"][count_columns]), "",
        "## Sweep, the three datasets only", "",
        markdown(counts["datasets"][count_columns]), "",
        f"## Secondary: sweep at the copied layer ({copied}), signal and random-label, MWE concepts", "",
        markdown(counts["copied"][count_columns]), "",
        "## Known-good repetition study: random-label false-rejection rate (Wilson 95%)", "",
        markdown(rates), "",
        markdown(per_concept), "",
        "## Checks", "",
        f"- surface rows recomputed and equal to the stored E1 and dataset-run rows: {checked}",
        f"- gate rows whose decision reproduces from statistic and cut-off (T10 (d)): {reproduced}",
        *([f"- {p}" for p in problems] or ["- acceptance tests (a)-(d): no problem"]), "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
