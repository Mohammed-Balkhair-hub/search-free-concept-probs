"""What one pipeline fit is (`Setting`) and what a plan computes from it (`Plan`), Task T09.

A setting is one fit: (model, dataset, concept, layer, estimator, n, seed) plus
its experiment and layer rule. A plan holds everything its settings share: the
threshold specifications, the evaluation splits, the gates and the number of
shuffled-label repetitions; a plan with `n_grid` (E3) repeats every setting at
each n. Plans come from `experiment_plans.<name>` in
`configs/base.yaml`:

    plan = Plan.from_config(cfg, "T09_dev")
    settings = plan.settings(cfg, n_blocks, swept_layer=13)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from omegaconf import DictConfig

from probepipe.pipeline.layers import SWEEP, resolve_layer, sweep_layers

# Columns that identify one fit in the metrics file; the driver skips a
# setting whose rows under this key are complete.
SETTING_KEY = (
    "experiment",
    "model",
    "dataset",
    "concept",
    "layer",
    "layer_rule",
    "estimator",
    "n_target",
    "seed",
    "fit_dataset",
)
# Columns that identify a probe in the gate file (two layer rules can name the same layer).
GATE_KEY = ("model", "dataset", "concept", "layer", "estimator", "n_target", "seed")

COPYLR = "copylr"
# The experiment of the layer sweep: selection only, so it never evaluates on test (T11 (a)).
S1 = "S1"
_HELD_OUT = "held_out"
_RESULTS = "results"
_DEV = "dev"


class PlanError(Exception):
    """Raised when a plan or a setting is malformed."""


@dataclass(frozen=True)
class ThresholdSpec:
    """One threshold: rule, objective and the split θ is set on (`thr`, or `fit` for the trap)."""

    rule: str
    objective: str
    split: str

    @classmethod
    def parse(cls, text: str, cfg: DictConfig) -> ThresholdSpec:
        """`rule/objective/split`, as written in a plan's `thresholds` list."""
        parts = str(text).split(str(cfg.pipeline.threshold_separator))
        if len(parts) != len(("rule", "objective", "split")):
            raise PlanError(f"threshold {text!r} is not rule/objective/split")
        spec = cls(*parts)
        spec.check(cfg)
        return spec

    def check(self, cfg: DictConfig) -> None:
        if self.rule not in {str(rule) for rule in cfg.thresholds.rule_order}:
            raise PlanError(f"unknown threshold rule {self.rule}")
        if self.objective not in {str(item) for item in cfg.thresholds.objectives}:
            raise PlanError(f"unknown threshold objective {self.objective}")
        names = cfg.splits.names
        if self.split not in (str(names.fit), str(names.thr)):
            raise PlanError(f"thresholds are set on fit or thr, not {self.split}")


@dataclass(frozen=True)
class Setting:
    """One fit of the pipeline. `n_target` = -1 uses all fit rows."""

    experiment: str
    task_id: str
    model: str
    dataset: str
    concept: str
    layer: int
    layer_rule: str
    estimator: str
    n_target: int
    seed: int
    fit_dataset: str = ""
    label_mode: str = "real"
    repetition: int = -1

    def __post_init__(self) -> None:
        if not self.fit_dataset:
            object.__setattr__(self, "fit_dataset", self.dataset)

    def key(self) -> tuple:
        """The values of `SETTING_KEY`."""
        return tuple(getattr(self, column) for column in SETTING_KEY)

    def gate_key(self) -> tuple:
        """The values of `GATE_KEY`."""
        return tuple(getattr(self, column) for column in GATE_KEY)


@dataclass(frozen=True)
class Plan:
    """Shared settings of one batch of fits (an experiment plan)."""

    name: str
    experiment: str
    task_id: str
    model: str
    dataset: str
    cache: str
    concepts: tuple[str, ...]
    n_target: int
    estimators: tuple[str, ...]
    layer_rules: tuple[str, ...]
    seeds: tuple[int, ...]
    eval_splits: tuple[str, ...]
    thresholds: tuple[ThresholdSpec, ...] = ()
    repetitions: int = 0
    gates: bool = True
    write_probes: bool = True
    copylr_lambda: float | None = None
    swept_layer: str = ""
    sweep: Plan | None = None
    n_grid: tuple[int, ...] = ()

    @classmethod
    def from_config(cls, cfg: DictConfig, name: str) -> Plan:
        """The plan `experiment_plans.<name>`."""
        if name not in cfg.experiment_plans:
            raise PlanError(f"no plan {name} in experiment_plans")
        spec = cfg.experiment_plans[name]
        dataset = str(spec.get("dataset", cfg.dataset))
        names = cfg.splits.names
        if "thresholds" in spec:
            thresholds = tuple(ThresholdSpec.parse(text, cfg) for text in spec.thresholds)
        elif "threshold_rule" in spec:
            single = ThresholdSpec(str(spec.threshold_rule), str(spec.objective), str(spec.threshold_split))
            single.check(cfg)
            thresholds = (single,)
        else:
            thresholds = ()
        lam = spec.get("copylr_lambda", None)
        plan = cls(
            name=name,
            experiment=str(spec.get("experiment", name)),
            task_id=str(spec.task_id),
            model=str(spec.get("model", cfg.model)),
            dataset=dataset,
            cache=str(spec.get("cache", dataset)),
            concepts=tuple(concept_list(cfg, spec.get("concepts", None), dataset)),
            n_target=int(spec.get("n_train", cfg.pipeline.unset_index)),
            estimators=tuple(str(item) for item in spec.estimators),
            layer_rules=tuple(str(item) for item in spec.layer_rules),
            seeds=tuple(int(item) for item in spec.get("seeds", cfg.seeds.experiments)),
            eval_splits=tuple(str(item) for item in spec.get("eval_splits", (names.thr, names.test))),
            thresholds=thresholds,
            repetitions=int(spec.get("shuffle_repetitions", cfg.gates.random_label.repetitions)),
            copylr_lambda=None if lam is None else float(lam),
            swept_layer=str(spec.get("swept_layer", "")),
            gates=bool(spec.get("gates", True)),
            write_probes=bool(spec.get("write_probes", True)),
            n_grid=tuple(int(item) for item in spec.get("n_grid", ())),
        )
        if "sweep" in spec:
            plan = replace(plan, sweep=sweep_plan(cfg, plan, spec.sweep))
        plan.check(cfg)
        return plan

    def check(self, cfg: DictConfig) -> None:
        """Reject names outside the Section 2.2 / 2.4.5 enums before anything is fitted."""
        enums = cfg.enums
        if self.experiment not in {str(item) for item in enums.experiment}:
            raise PlanError(f"unknown experiment {self.experiment}")
        unknown = set(self.estimators) - {str(item) for item in cfg.directions.names}
        if unknown:
            raise PlanError(f"unknown estimators {sorted(unknown)}")
        rules = set(self.layer_rules) - {str(item) for item in enums.layer_rule}
        if rules:
            raise PlanError(f"unknown layer rules {sorted(rules)}")
        names = cfg.splits.names
        if not self.eval_splits or not set(self.eval_splits) <= {str(names.thr), str(names.test)}:
            raise PlanError(f"evaluation splits must be thr and/or test, got {self.eval_splits}")
        if (SWEEP in self.layer_rules or self.experiment == S1) and str(names.test) in self.eval_splits:
            raise PlanError("the layer sweep never reads the test split (Section 3.9, T11 (a))")
        unset = int(cfg.pipeline.unset_index)
        for n in self.n_targets():
            if n != unset and (n <= 0 or n % 2):
                raise PlanError(f"n must be a positive even row count or -1, got {n}")
        if self.n_grid and self.n_target != unset:
            raise PlanError("a plan sets n_train or n_grid, not both")
        if len(set(self.n_grid)) != len(self.n_grid):
            raise PlanError(f"n_grid repeats a value: {self.n_grid}")
        if self.gates and self.repetitions <= 0:
            raise PlanError("the random-label gate needs at least one repetition")
        if not self.concepts:
            raise PlanError(f"plan {self.name} has no concepts")

    def n_targets(self) -> tuple[int, ...]:
        """The n of every setting: the plan's `n_grid` (E3), else its single `n_train`."""
        return self.n_grid or (self.n_target,)

    def settings(self, cfg: DictConfig, n_blocks: int, swept_layer: int | None = None) -> list[Setting]:
        """Every setting of the plan, ordered by layer so each layer slab is read once.

        `copylr` is skipped on the datasets of `directions.copylr.not_run_on`
        (its constant was chosen there, Section 3.5).
        """
        skip_copylr = self.dataset in {str(item) for item in cfg.directions.copylr.not_run_on}
        out = []
        for layer_rule in self.layer_rules:
            if layer_rule == SWEEP:
                layers = sweep_layers(n_blocks, cfg)
            else:
                layers = [resolve_layer(layer_rule, n_blocks, cfg, swept_layer)]
            for layer in layers:
                for concept in self.concepts:
                    for seed in self.seeds:
                        for n_target in self.n_targets():
                            for estimator in self.estimators:
                                if estimator == COPYLR and skip_copylr:
                                    continue
                                out.append(
                                    Setting(
                                        experiment=self.experiment,
                                        task_id=self.task_id,
                                        model=self.model,
                                        dataset=self.dataset,
                                        concept=concept,
                                        layer=layer,
                                        layer_rule=layer_rule,
                                        estimator=estimator,
                                        n_target=n_target,
                                        seed=seed,
                                    )
                                )
        return sorted(out, key=lambda s: (s.layer, s.concept, s.seed, s.n_target, s.estimator, s.layer_rule))


def concept_list(cfg: DictConfig, chosen, dataset: str) -> list[str]:
    """`dev`, `held_out`, `results`, an explicit list, or (default) every concept of the dataset.

    The default for a dataset built from one file per concept (MWE, which has
    `items_per_concept`) is its 40 result concepts; another dataset's only
    concept is its own name (Section 2.2).
    """
    if chosen is None:
        chosen = _RESULTS if "items_per_concept" in cfg.datasets[dataset] else [dataset]
    if isinstance(chosen, str):
        if chosen == _DEV:
            return [str(name) for name in cfg.extract.dev_concepts]
        if chosen in (_HELD_OUT, _RESULTS):
            return sorted(str(entry.name) for entry in cfg.concepts.entries if str(entry.role) == chosen)
        return [chosen]
    return [str(name) for name in chosen]


def sweep_plan(cfg: DictConfig, parent: Plan, spec) -> Plan:
    """The layer sweep run before a plan whose swept layer comes from the same run (Section 3.9).

    All layers of `sweep_layers`, all fit rows, AUROC on `thr` only; no
    thresholds, gates or probe files.
    """
    names = cfg.splits.names
    return Plan(
        name=f"{parent.name}.sweep",
        experiment=str(spec.experiment),
        task_id=parent.task_id,
        model=parent.model,
        dataset=parent.dataset,
        cache=parent.cache,
        concepts=tuple(concept_list(cfg, spec.get("concepts", None), parent.dataset)),
        n_target=int(cfg.pipeline.unset_index),
        estimators=tuple(str(item) for item in spec.estimators),
        layer_rules=(SWEEP,),
        seeds=tuple(int(item) for item in spec.get("seeds", cfg.seeds.experiments)),
        eval_splits=tuple(str(item) for item in spec.get("eval_splits", (names.thr,))),
        gates=False,
        write_probes=False,
    )
