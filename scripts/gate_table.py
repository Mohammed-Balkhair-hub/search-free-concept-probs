"""Task T16 entry point: the known-good list, the repetition study, and gate table v1.

    python scripts/gate_table.py known-good        # write the list into docs/analysis/GATES.md; commit it
    python scripts/gate_table.py study             # 200 random-label gate evaluations (refuses before the commit)
    python scripts/gate_table.py build --study-run <run_id> --dataset-runs <tqa> <halud> <haluqa>
    # T23: the build also reads gate_table.n_axis_runs (E3) for the n-axis true-rejection definition

`known-good` picks the 10 result concepts of Section 5.4 from the E1 metrics
(`gate_table.source_run`) and writes them into `GATES.md`; an existing list is
never changed. `study` runs only when that list is committed (T16 acceptance
test (d): the list precedes the study in the git history).
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.gates.table import StudySetting, known_good, repetition_study, study_rates
from probepipe.logging.run import start_run
from probepipe.pipeline import PipelineInputs, Plan, RunPaths, Setting
from probepipe.pipeline.layers import read_swept_layer, resolve_layer
from probepipe.pipeline.runner import fit_direction, gate_refit, make_estimator, select_parts

KNOWN_GOOD_START = "<!-- known-good list: written by scripts/gate_table.py known-good; never edited -->"
KNOWN_GOOD_END = "<!-- end of known-good list -->"
STUDY_FILE = "repetition_study.parquet"
STUDY_RATES = "repetition_study_rates.csv"
_NAME = re.compile(r"^\| \d+ \| `([^`]+)` \|", re.MULTILINE)


def gates_md(root: Path, cfg) -> Path:
    return root / str(cfg.gate_table.known_good_path)


def read_known_good(text: str) -> list[str]:
    """The concepts between the markers of `GATES.md`, in rank order."""
    if KNOWN_GOOD_START not in text or KNOWN_GOOD_END not in text:
        return []
    block = text.split(KNOWN_GOOD_START, 1)[1].split(KNOWN_GOOD_END, 1)[0]
    return _NAME.findall(block)


def known_good_block(values: pd.Series, cfg) -> str:
    spec = cfg.gate_table
    rows = "\n".join(f"| {rank} | `{name}` | {value:.6f} |" for rank, (name, value) in enumerate(values.items(), start=1))
    return "\n".join(
        [
            KNOWN_GOOD_START,
            "",
            f"Rule (Section 5.4): the {len(values)} result concepts with the highest concept-mean E1 AUROC under the "
            f"chosen closed-form variant `{cfg.pipeline.estimator}` (T11), at the {spec.known_good_layer_rule} layer, "
            f"on {spec.known_good_eval_split}, averaged over seeds. Source: `{spec.source_run}`. Fixed before the "
            "repetition study and not changed afterwards.",
            "",
            "| Rank | Concept | E1 AUROC |",
            "|---|---|---|",
            rows,
            "",
            KNOWN_GOOD_END,
        ]
    )


def cmd_known_good(root: Path, cfg) -> None:
    path = gates_md(root, cfg)
    metrics = pd.read_parquet(RunPaths.of(root, str(cfg.gate_table.source_run), cfg).metrics)
    values = known_good(metrics, cfg)
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    existing = read_known_good(text)
    if existing:
        if existing != list(values.index):
            raise SystemExit(f"{path} already holds a different known-good list; it is never changed")
        print(f"{path.relative_to(root)} already holds this list")
        return
    header = text or "# Gates: gate table v1, false-rejection sweep, HaluEval-QA (Task T16)\n\n## Known-good concepts\n\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header.rstrip("\n") + "\n\n" + known_good_block(values, cfg) + "\n", encoding="utf-8")
    print(f"wrote the known-good list to {path.relative_to(root)}; commit it before running the study:")
    print(values.round(6).to_string())


def committed_known_good(root: Path, cfg) -> list[str]:
    """The list as committed in git HEAD; empty if not committed or edited since."""
    relative = str(cfg.gate_table.known_good_path)
    shown = subprocess.run(["git", "show", f"HEAD:{relative}"], cwd=root, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", relative], cwd=root, capture_output=True, text=True)
    if shown.returncode != 0 or dirty.stdout.strip():
        return []
    return read_known_good(shown.stdout)


def cmd_study(root: Path, cfg) -> None:
    names = committed_known_good(root, cfg)
    if not names:
        raise SystemExit("the known-good list is not committed in docs/analysis/GATES.md; run known-good and commit first")
    source = Plan.from_config(cfg, str(cfg.gate_table.source_experiment))
    spec = cfg.gate_table
    overrides = {"model": source.model, "dataset": source.dataset, "seed": int(spec.study_seed)}
    with start_run(task_id=str(spec.task_id), owner=str(spec.owner), overrides=overrides, root=root) as run:
        run_cfg = load_config(overrides=overrides, root=root)
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        inputs = PipelineInputs(run_cfg, root, source.model, source.dataset, source.cache, True, log)
        swept = read_swept_layer(root / str(run_cfg.pipeline.layer_choice_file), source.model)
        layer = resolve_layer(str(spec.known_good_layer_rule), inputs.n_blocks, run_cfg, swept)
        estimator_name = str(run_cfg.pipeline.estimator)
        estimator = make_estimator(estimator_name, source, run_cfg)
        names_thr = run_cfg.splits.names
        settings = [StudySetting(name, layer, estimator_name, int(spec.study_seed), source.n_target) for name in names]

        def fit_parts(s: StudySetting):
            setting = Setting(
                experiment=str(spec.source_experiment), task_id=str(spec.task_id), model=source.model,
                dataset=source.dataset, concept=s.concept, layer=s.layer, layer_rule=str(spec.known_good_layer_rule),
                estimator=s.estimator, n_target=s.n_target, seed=s.seed,
            )
            parts = select_parts(inputs, setting, run_cfg, log, with_test=False)
            return parts[str(names_thr.fit)], parts[str(names_thr.thr)]

        def refit_for(s: StudySetting, fit):
            return gate_refit(fit_direction(estimator, fit, s.seed), estimator, run_cfg, s.seed)

        log.info("known-good %s; layer %s; estimator %s", names, layer, estimator_name)
        study = repetition_study(inputs, settings, fit_parts, refit_for, run_cfg, log)
        paths = RunPaths.of(root, run.run_id, run_cfg)
        paths.run_dir.mkdir(parents=True, exist_ok=True)
        study.to_parquet(paths.run_dir / STUDY_FILE, index=False)
        rates = study_rates(study, run_cfg)
        rates.to_csv(paths.run_dir / STUDY_RATES, index=False, lineterminator="\n")
        run.record_output(paths.run_dir / STUDY_FILE)
        print(rates.to_string(index=False))
        print(f"run_id {run.run_id}")


def main() -> None:
    configure_process()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("known-good", help="write the known-good list into GATES.md")
    sub.add_parser("study", help="run the known-good repetition study")
    build = sub.add_parser("build", help="assemble gate table v1")
    build.add_argument("--study-run", required=True)
    build.add_argument("--dataset-runs", nargs="+", required=True)
    build.add_argument("--n-axis-runs", nargs="*", default=None,
                       help="E3 runs for the n-axis true-rejection definition (T23); default: gate_table.n_axis_runs")
    args = parser.parse_args()
    root = repo_root()
    cfg = load_config(root=root)
    if args.command == "known-good":
        cmd_known_good(root, cfg)
    elif args.command == "study":
        cmd_study(root, cfg)
    else:
        from gate_table_build import cmd_build

        n_axis = args.n_axis_runs
        if n_axis is None:
            n_axis = [str(run_id) for run_id in cfg.gate_table.n_axis_runs]
        cmd_build(root, cfg, args.study_run, args.dataset_runs, n_axis)


if __name__ == "__main__":
    main()
