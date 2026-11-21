# Schemas

Shared files. Validators live in `src/probepipe/schemas/` and raise `SchemaError` on any violation. A change to a schema needs review from MB, TA, and SA.

## constants

Leaf keys of `configs/base.yaml`. The config-completeness test requires this set to equal the file.

```
project.name
project.owner
project.license
project.repository
cli_override_whitelist
numeric_literal_allow
n_jobs
dataloader_num_workers
max_path_chars
seed
model
dataset
limit_rows
run_id
experiment_id
task_id
canonical
env.lockfile
env.python_version_file
env.hf_hub_disable_symlinks_warning
env.hdf5_use_file_locking
logging.log_dirname
logging.mlflow_tracking_dir
logging.console_level
logging.file_level
logging.git_short_hash_hex_chars
logging.mlflow_param_value_max_chars
logging.run_id_template
logging.run_id_date_format
logging.run_id_time_format
hash_chunk_bytes
provenance_keys
labels.positive
labels.negative
seeds.experiments
seeds.e6
seeds.prompt_only
seeds.bootstrap
seeds.numpy_offsets.splits
seeds.numpy_offsets.label_shuffle
seeds.numpy_offsets.bootstrap
seeds.numpy_offsets.n_subsampling
splits.unit
splits.fit_fraction
splits.thr_fraction
splits.test_fraction
splits.proportion_tolerance_items
splits.n_cv_folds
splits.cv_fold_outside_fit
splits.fit_rank_outside_fit
splits.certifiable_thr_negatives
splits.min_items_per_concept
splits.names.fit
splits.names.thr
splits.names.test
splits.filename_template
splits.e6_datasets
s0.experiment
s0.task_id
s0.owner
s0.model
s0.dataset
s0.cache_subset
s0.seed
s0.layer_rule
s0.estimator
s0.threshold_rule
s0.threshold_split
s0.objective
s0.label_mode
s0.eval_split
s0.metric
s0.auroc_expected
s0.auroc_tolerance
prompts.chat_template
prompts.max_len
prompts.answer_token_cap
prompts.padding_side
prompts.truncation
prompts.read_position
prompts.prompt_only_items
prompts.separators.mwe
prompts.separators.tqa
prompts.separators.halud_knowledge
prompts.separators.halud_response
prompts.separators.haluqa_knowledge
prompts.separators.haluqa_answer
data.raw_dirname
data.manifest_dirname
data.rows_filename
data.build_log_filename
data.data_card_path
data.build_datasets
data.row_id_index_digits
data.row_id_field_separator
data.row_id_positive_suffix
data.row_id_negative_suffix
data.answer_cap_model
data.answer_cap_tokenizer_revision
data.tokenizer_batch_size
data.parquet_compression
data.parquet_version
data.parquet_row_group_size
data.parquet_write_statistics
data.surface_features_filled_by
data.fixture_rows_per_dataset
data.fixture_filename_template
data.fixture_pending_check_filename
data.download_timeout_seconds
data.download_chunk_bytes
models.tinyllama.hub_id
models.tinyllama.blocks
models.tinyllama.hidden
models.tinyllama.memory_bf16_gb
models.tinyllama.placement
models.tinyllama.used_in
models.tinyllama.in_results
models.tinyllama.revision
models.qwen0.5b.hub_id
models.qwen0.5b.blocks
models.qwen0.5b.hidden
models.qwen0.5b.memory_bf16_gb
models.qwen0.5b.placement
models.qwen0.5b.used_in
models.qwen0.5b.in_results
models.qwen0.5b.revision
models.qwen1.5b.hub_id
models.qwen1.5b.blocks
models.qwen1.5b.hidden
models.qwen1.5b.memory_bf16_gb
models.qwen1.5b.placement
models.qwen1.5b.used_in
models.qwen1.5b.in_results
models.qwen1.5b.main_model
models.qwen1.5b.revision
models.qwen7b.hub_id
models.qwen7b.blocks
models.qwen7b.hidden
models.qwen7b.memory_bf16_gb
models.qwen7b.placement
models.qwen7b.used_in
models.qwen7b.in_results
models.qwen7b.revision
models.llama8b.hub_id
models.llama8b.blocks
models.llama8b.hidden
models.llama8b.memory_bf16_gb
models.llama8b.placement
models.llama8b.used_in
models.llama8b.in_results
models.llama8b.descope_first
models.llama8b.revision
load.dtype
load.low_cpu_mem_usage
load.eval_mode
load.gradient
load.use_cache
load.attn_implementation
load.pad_token
offload.device_map
offload.max_memory_gpu
offload.max_memory_cpu
offload.batch_size
offload.microbatch_sorted_length
batch_size_ongpu
datasets.mwe.source
datasets.mwe.hub_repo
datasets.mwe.hub_revision
datasets.mwe.download
datasets.mwe.fallback_download
datasets.mwe.fallback_repo
datasets.mwe.fallback_commit
datasets.mwe.fallback_url_template
datasets.mwe.raw_filename_template
datasets.mwe.licence
datasets.mwe.items_per_concept
datasets.mwe.role
datasets.tqa.hub_id
datasets.tqa.hub_revision
datasets.tqa.config
datasets.tqa.split
datasets.tqa.hub_file
datasets.tqa.raw_filename
datasets.tqa.download
datasets.tqa.licence
datasets.tqa.n_records
datasets.tqa.role
datasets.tqa.sha256
datasets.halud.repo
datasets.halud.commit
datasets.halud.path
datasets.halud.url
datasets.halud.raw_filename
datasets.halud.download
datasets.halud.licence
datasets.halud.n_items
datasets.halud.role
datasets.halud.sha256
datasets.haluqa.repo
datasets.haluqa.commit
datasets.haluqa.path
datasets.haluqa.url
datasets.haluqa.raw_filename
datasets.haluqa.download
datasets.haluqa.licence
datasets.haluqa.n_items
datasets.haluqa.role
datasets.haluqa.sha256
concepts.source
concepts.advanced_files_in_plan
concepts.advanced_files_used
concepts.persona_files_used
concepts.n_concepts
concepts.n_results
concepts.n_held_out
concepts.min_items
concepts.items_kept_per_file
concepts.held_out_positions
concepts.count_verified
concepts.entries
directions.covariance_dtype
directions.cholesky_jitter
directions.score
directions.names
directions.closed_form_selection
directions.tie_favours
directions.cvlr.solver
directions.cvlr.max_iter
directions.cvlr.tol
directions.cvlr.fit_intercept
directions.cvlr.class_weight
directions.cvlr.pass_penalty
directions.cvlr.pass_l1_ratio
directions.cvlr.lambdas
directions.cvlr.scalings
directions.cvlr.tie_break
directions.copylr.scaling
directions.copylr.lambda_source_dataset
directions.copylr.lambda_source_n_train
directions.copylr.lambda_source_model
directions.copylr.lambda_source_seed
directions.copylr.not_run_on
directions.copylr.lambda_file
directions.lw.assume_centered
directions.lw.solver
directions.oas.assume_centered
directions.oas.solver
thresholds.target_fpr
thresholds.rule_order
thresholds.objectives
thresholds.gauss_std_ddof
thresholds.pipeline_rule
thresholds.pipeline_objective
thresholds.pipeline_split
thresholds.quantile_method
thresholds.strict_inequality
thresholds.platt_C
thresholds.platt_probability
thresholds.iso_out_of_bounds
thresholds.iso_probability
thresholds.trap_split
metrics.names
metrics.score_dtype
metrics.test_atol_float64
metrics.test_atol_float16
metrics.export_significant_digits
statistics.wilcoxon_zero_method
statistics.wilcoxon_alternative
statistics.wilcoxon_method
statistics.holm_method
statistics.alpha
statistics.bootstrap_resamples
statistics.bootstrap_confidence
statistics.match_margin
statistics.n_concepts
statistics.table_significant_digits
layers.selection_excludes_embedding
layers.selection_estimators
layers.choice_estimators
layers.tie_favours
layers.copied_layer_fraction
layers.middle_layer_rule
layers.near_tie_margin
layers.selection_split
reproducibility.storage_dtype
reproducibility.read_dtype
reproducibility.cosine_min
reproducibility.max_abs_diff
reproducibility.scaled_error_max
reproducibility.check_rows
reproducibility.activation_abs_max
reproducibility.canonical_requires_clean_git
cache.chunk_rows
cache.compression
cache.partial_suffix
cache.storage_dtype
extract.cache_dirname
extract.cache_suffix
extract.name_separator
extract.dev_subset
extract.dev_concepts
extract.prompt_only_tag
extract.limit_tag
extract.position
extract.window_rows
extract.sort_descending
extract.fallback_storage_dtype
extract.revision_ref
extract.tokenizer_files
gates.signal.reject_below
gates.signal.sweep
gates.surface.warn_at
gates.surface.reject_at
gates.surface.classifier_C
gates.surface.solver
gates.surface.max_iter
gates.surface.sweep_reject
gates.surface.sweep_warn
gates.random_label.delta
gates.random_label.repetitions
gates.random_label.swap_probability
gates.random_label.seed_multiplier
gates.random_label.leak_low
gates.random_label.leak_high
gates.random_label.sweep_delta
gates.placeholders.model
gates.placeholders.estimator
gates.placeholders.layer
gates.placeholders.n_target
gates.placeholders.pooled_mwe_concept
gates.false_rejection.known_good_concepts
gates.false_rejection.known_good_repetitions
gates.false_rejection.known_good_evaluations
gates.false_rejection.min_seeds
gates.false_rejection.n_seeds
gates.false_rejection.n_before_e3
probe.metadata_keys
probe.scaled_estimators
probe.cv_grid_suffix
probe.model_suffix
enums.experiment
enums.layer_rule
enums.estimator
enums.threshold_rule
enums.threshold_split
enums.objective
enums.label_mode
enums.eval_split
enums.metric
enums.gate
enums.decision
pipeline.estimator
pipeline.unset_index
pipeline.real_labels
pipeline.shuffled_labels
pipeline.results_dir
pipeline.probes_dir
pipeline.metrics_file
pipeline.gate_file
pipeline.layer_choice_file
pipeline.run_layer_choice_file
pipeline.probe_theta_split
pipeline.probe_theta_objective
pipeline.threshold_separator
pipeline.all_rows_tag
pipeline.layer_slabs_kept
gate_table.task_id
gate_table.owner
gate_table.source_run
gate_table.source_experiment
gate_table.dataset_plans
gate_table.known_good_layer_rule
gate_table.known_good_eval_split
gate_table.study_seed
gate_table.study_first_repetition
gate_table.wilson_confidence
gate_table.excluded_label
gate_table.table_path
gate_table.known_good_path
gate_table.n_axis_runs
freeze.task_id
freeze.runs_file
freeze.output_dir
freeze.results_file
freeze.frozen_file
freeze.git_tag
freeze.frozen_by
freeze.experiments
experiment_plans.E1.task_id
experiment_plans.E1.model
experiment_plans.E1.dataset
experiment_plans.E1.n_train
experiment_plans.E1.threshold_rule
experiment_plans.E1.threshold_split
experiment_plans.E1.objective
experiment_plans.E1.estimators
experiment_plans.E1.layer_rules
experiment_plans.E1.seeds
experiment_plans.E1.shuffle_repetitions
experiment_plans.E2.task_id
experiment_plans.E2.target_fpr
experiment_plans.E2.rules
experiment_plans.E2.experiment
experiment_plans.E2.model
experiment_plans.E2.dataset
experiment_plans.E2.source_plan
experiment_plans.E2.source_run
experiment_plans.E2.expected_probes
experiment_plans.E2.eval_splits
experiment_plans.E2.thresholds
experiment_plans.E2.trap_rules
experiment_plans.E2.primary_rule
experiment_plans.E2.analysis_layer_rule
experiment_plans.E2.strength_pairs
experiment_plans.E2.fpr_tolerance
experiment_plans.E2.material_difference
experiment_plans.GATE_tqa.experiment
experiment_plans.GATE_tqa.task_id
experiment_plans.GATE_tqa.model
experiment_plans.GATE_tqa.dataset
experiment_plans.GATE_tqa.n_train
experiment_plans.GATE_tqa.threshold_rule
experiment_plans.GATE_tqa.threshold_split
experiment_plans.GATE_tqa.objective
experiment_plans.GATE_tqa.estimators
experiment_plans.GATE_tqa.layer_rules
experiment_plans.GATE_tqa.seeds
experiment_plans.GATE_tqa.shuffle_repetitions
experiment_plans.GATE_halud.experiment
experiment_plans.GATE_halud.task_id
experiment_plans.GATE_halud.model
experiment_plans.GATE_halud.dataset
experiment_plans.GATE_halud.n_train
experiment_plans.GATE_halud.threshold_rule
experiment_plans.GATE_halud.threshold_split
experiment_plans.GATE_halud.objective
experiment_plans.GATE_halud.estimators
experiment_plans.GATE_halud.layer_rules
experiment_plans.GATE_halud.seeds
experiment_plans.GATE_halud.shuffle_repetitions
experiment_plans.GATE_haluqa.experiment
experiment_plans.GATE_haluqa.task_id
experiment_plans.GATE_haluqa.model
experiment_plans.GATE_haluqa.dataset
experiment_plans.GATE_haluqa.n_train
experiment_plans.GATE_haluqa.threshold_rule
experiment_plans.GATE_haluqa.threshold_split
experiment_plans.GATE_haluqa.objective
experiment_plans.GATE_haluqa.estimators
experiment_plans.GATE_haluqa.layer_rules
experiment_plans.GATE_haluqa.seeds
experiment_plans.GATE_haluqa.shuffle_repetitions
experiment_plans.E3.task_id
experiment_plans.E3.n_grid
experiment_plans.E3.tqa_full_fit_rows
experiment_plans.E3.estimators
experiment_plans.E3_mwe.experiment
experiment_plans.E3_mwe.task_id
experiment_plans.E3_mwe.model
experiment_plans.E3_mwe.dataset
experiment_plans.E3_mwe.n_grid
experiment_plans.E3_mwe.threshold_rule
experiment_plans.E3_mwe.threshold_split
experiment_plans.E3_mwe.objective
experiment_plans.E3_mwe.estimators
experiment_plans.E3_mwe.layer_rules
experiment_plans.E3_mwe.seeds
experiment_plans.E3_mwe.shuffle_repetitions
experiment_plans.E3_tqa.experiment
experiment_plans.E3_tqa.task_id
experiment_plans.E3_tqa.model
experiment_plans.E3_tqa.dataset
experiment_plans.E3_tqa.n_grid
experiment_plans.E3_tqa.threshold_rule
experiment_plans.E3_tqa.threshold_split
experiment_plans.E3_tqa.objective
experiment_plans.E3_tqa.estimators
experiment_plans.E3_tqa.layer_rules
experiment_plans.E3_tqa.seeds
experiment_plans.E3_tqa.shuffle_repetitions
experiment_plans.E3_halud.experiment
experiment_plans.E3_halud.task_id
experiment_plans.E3_halud.model
experiment_plans.E3_halud.dataset
experiment_plans.E3_halud.n_grid
experiment_plans.E3_halud.threshold_rule
experiment_plans.E3_halud.threshold_split
experiment_plans.E3_halud.objective
experiment_plans.E3_halud.estimators
experiment_plans.E3_halud.layer_rules
experiment_plans.E3_halud.seeds
experiment_plans.E3_halud.shuffle_repetitions
experiment_plans.E4.task_id
experiment_plans.E4.models
experiment_plans.E4.shuffle_repetitions_qwen0.5b
experiment_plans.E4.shuffle_repetitions_qwen7b
experiment_plans.E4_qwen0.5b.experiment
experiment_plans.E4_qwen0.5b.task_id
experiment_plans.E4_qwen0.5b.model
experiment_plans.E4_qwen0.5b.dataset
experiment_plans.E4_qwen0.5b.n_train
experiment_plans.E4_qwen0.5b.threshold_rule
experiment_plans.E4_qwen0.5b.threshold_split
experiment_plans.E4_qwen0.5b.objective
experiment_plans.E4_qwen0.5b.estimators
experiment_plans.E4_qwen0.5b.layer_rules
experiment_plans.E4_qwen0.5b.seeds
experiment_plans.E4_qwen0.5b.shuffle_repetitions
experiment_plans.E4_qwen7b.experiment
experiment_plans.E4_qwen7b.task_id
experiment_plans.E4_qwen7b.model
experiment_plans.E4_qwen7b.dataset
experiment_plans.E4_qwen7b.n_train
experiment_plans.E4_qwen7b.threshold_rule
experiment_plans.E4_qwen7b.threshold_split
experiment_plans.E4_qwen7b.objective
experiment_plans.E4_qwen7b.estimators
experiment_plans.E4_qwen7b.layer_rules
experiment_plans.E4_qwen7b.seeds
experiment_plans.E4_qwen7b.shuffle_repetitions
experiment_plans.E5.task_id
experiment_plans.E5.copied_layer_fraction
experiment_plans.E5.selection_split
experiment_plans.E6.task_id
experiment_plans.E6.seeds
experiment_plans.E6.threshold_rule
experiment_plans.E6.mwe_transfer_concept
experiment_plans.E6.experiment
experiment_plans.E6.model
experiment_plans.E6.pairs
experiment_plans.E6.estimators
experiment_plans.E6.layer_rule
experiment_plans.E6.n_train.tqa
experiment_plans.E6.n_train.halud
experiment_plans.E6.threshold_split
experiment_plans.E6.objective
experiment_plans.E6.eval_split
experiment_plans.E6.target_metrics
experiment_plans.E6.reference_runs.tqa
experiment_plans.E6.reference_runs.halud
experiment_plans.E6.reference_seeds
experiment_plans.E6.reference_tolerance
experiment_plans.S1_qwen1.5b.experiment
experiment_plans.S1_qwen1.5b.task_id
experiment_plans.S1_qwen1.5b.model
experiment_plans.S1_qwen1.5b.dataset
experiment_plans.S1_qwen1.5b.concepts
experiment_plans.S1_qwen1.5b.estimators
experiment_plans.S1_qwen1.5b.layer_rules
experiment_plans.S1_qwen1.5b.seeds
experiment_plans.S1_qwen1.5b.eval_splits
experiment_plans.S1_qwen1.5b.gates
experiment_plans.S1_qwen1.5b.write_probes
experiment_plans.S1_qwen0.5b.experiment
experiment_plans.S1_qwen0.5b.task_id
experiment_plans.S1_qwen0.5b.model
experiment_plans.S1_qwen0.5b.dataset
experiment_plans.S1_qwen0.5b.concepts
experiment_plans.S1_qwen0.5b.estimators
experiment_plans.S1_qwen0.5b.layer_rules
experiment_plans.S1_qwen0.5b.seeds
experiment_plans.S1_qwen0.5b.eval_splits
experiment_plans.S1_qwen0.5b.gates
experiment_plans.S1_qwen0.5b.write_probes
experiment_plans.S1_qwen7b.experiment
experiment_plans.S1_qwen7b.task_id
experiment_plans.S1_qwen7b.model
experiment_plans.S1_qwen7b.dataset
experiment_plans.S1_qwen7b.concepts
experiment_plans.S1_qwen7b.estimators
experiment_plans.S1_qwen7b.layer_rules
experiment_plans.S1_qwen7b.seeds
experiment_plans.S1_qwen7b.eval_splits
experiment_plans.S1_qwen7b.gates
experiment_plans.S1_qwen7b.write_probes
experiment_plans.S1_llama8b.experiment
experiment_plans.S1_llama8b.task_id
experiment_plans.S1_llama8b.model
experiment_plans.S1_llama8b.dataset
experiment_plans.S1_llama8b.concepts
experiment_plans.S1_llama8b.estimators
experiment_plans.S1_llama8b.layer_rules
experiment_plans.S1_llama8b.seeds
experiment_plans.S1_llama8b.eval_splits
experiment_plans.S1_llama8b.gates
experiment_plans.S1_llama8b.write_probes
experiment_plans.E5_mwe.experiment
experiment_plans.E5_mwe.task_id
experiment_plans.E5_mwe.model
experiment_plans.E5_mwe.dataset
experiment_plans.E5_mwe.concepts
experiment_plans.E5_mwe.estimators
experiment_plans.E5_mwe.layer_rules
experiment_plans.E5_mwe.seeds
experiment_plans.E5_mwe.eval_splits
experiment_plans.E5_mwe.gates
experiment_plans.E5_mwe.write_probes
experiment_plans.E5_tqa.experiment
experiment_plans.E5_tqa.task_id
experiment_plans.E5_tqa.model
experiment_plans.E5_tqa.dataset
experiment_plans.E5_tqa.estimators
experiment_plans.E5_tqa.layer_rules
experiment_plans.E5_tqa.seeds
experiment_plans.E5_tqa.eval_splits
experiment_plans.E5_tqa.gates
experiment_plans.E5_tqa.write_probes
experiment_plans.E5_halud.experiment
experiment_plans.E5_halud.task_id
experiment_plans.E5_halud.model
experiment_plans.E5_halud.dataset
experiment_plans.E5_halud.estimators
experiment_plans.E5_halud.layer_rules
experiment_plans.E5_halud.seeds
experiment_plans.E5_halud.eval_splits
experiment_plans.E5_halud.gates
experiment_plans.E5_halud.write_probes
experiment_plans.T09_dev.experiment
experiment_plans.T09_dev.task_id
experiment_plans.T09_dev.model
experiment_plans.T09_dev.dataset
experiment_plans.T09_dev.cache
experiment_plans.T09_dev.concepts
experiment_plans.T09_dev.n_train
experiment_plans.T09_dev.estimators
experiment_plans.T09_dev.layer_rules
experiment_plans.T09_dev.seeds
experiment_plans.T09_dev.shuffle_repetitions
experiment_plans.T09_dev.eval_splits
experiment_plans.T09_dev.thresholds
experiment_plans.T09_dev.copylr_lambda
experiment_plans.T09_dev.swept_layer
experiment_plans.T09_dev.sweep.experiment
experiment_plans.T09_dev.sweep.concepts
experiment_plans.T09_dev.sweep.estimators
experiment_plans.T09_dev.sweep.seeds
experiment_plans.T09_dev.sweep.eval_splits
smoke.gpu_name_substring
smoke.gpu_memory_gib_min
smoke.bf16_matrix_n
smoke.bf16_rel_error
smoke.tinyllama_tokens
smoke.hook_max_abs
smoke.offload_batch
smoke.offload_tokens
smoke.offload_peak_gpu_gib
smoke.offload_blocks
smoke.equivalence_rows
smoke.equivalence_gpu_memory
smoke.equivalence_cosine_min
smoke.equivalence_max_abs
smoke.long_path_chars
smoke.import_modules
```

## 2.4.1 Row manifest

Path: `data/manifests/<dataset>/rows.parquet`.

| Column | Type |
|---|---|
| `row_id` | string |
| `item_id` | string |
| `dataset` | string |
| `concept` | string |
| `label` | int8 |
| `prompt_text` | string |
| `answer_text` | string |
| `text` | string |
| `source_file` | string |
| `source_index` | int32 |
| `n_chars_answer` | float32 |
| `n_words_answer` | float32 |
| `n_punct_answer` | float32 |
| `n_digits_answer` | float32 |
| `n_upper_answer` | float32 |
| `n_sentences_answer` | float32 |
| `mean_word_len_answer` | float32 |
| `ends_with_period` | float32 |
| `type_token_ratio_answer` | float32 |
| `n_chars_prompt` | int32 |

`row_id` is unique. Every `item_id` appears twice, with labels `{0, 1}`. Both rows of an item share `prompt_text`. `answer_text` is non-empty. Surface-feature columns may be filled later; the columns themselves are required. `validate_rows` checks a file path.

## 2.4.2 Split manifest

Path: `data/manifests/<dataset>/splits_s<seed>.parquet`.

| Column | Type |
|---|---|
| `row_id` | string |
| `item_id` | string |
| `concept` | string |
| `seed` | int32 |
| `split` | string, `fit`, `thr`, or `test` |
| `cv_fold` | int8, `0` … `4` on fit rows and `-1` otherwise |
| `fit_rank` | int32, rank inside the fit split and `-1` otherwise |

Both rows of an item share `split` and `cv_fold`. Per concept, item proportions are 50/20/30 within one item. `validate_splits` checks a file path.

## 2.4.3 Config snapshot

Path: `logs/<run_id>/config.yaml`.

The merged config, plus `_provenance`:

| Key | Meaning |
|---|---|
| `git_commit` | full git hash |
| `git_dirty` | boolean |
| `lockfile_xxhash` | xxhash of `env/requirements.lock.txt` |
| `python_version` | interpreter version |
| `torch_version` | installed torch, or `unavailable` |
| `cuda_version` | CUDA version, or `unavailable` |
| `gpu_name` | device name, or `unavailable` |
| `hostname` | machine name |
| `started_utc` | UTC timestamp |

`validate_config_snapshot` checks a file path.

## 2.4.4 Probe file

Path: `probes/<run_id>/<concept>_<estimator>_L<layer>_n<n_target>_s<seed>.safetensors`.

| Tensor | Content |
|---|---|
| `beta` | float32 vector |
| `mu_pos`, `mu_neg` | float32 vectors, same shape as `beta` |
| `theta` | float32 vector, one value per rule in `gauss,pct,platt,iso`, set on `theta_split` (`thr`) under `theta_objective` (`target_fpr`); `platt` and `iso` are NaN |
| `scale_mean`, `scale_std` | float32 vectors, only for `cvlr` and `copylr` |

Metadata strings: `model_short`, `model_revision`, `dataset`, `concept`, `layer`, `estimator`, `lambda`, `n_train_rows`, `seed`, `split_manifest_xxhash`, `rule_order`, `run_id`, `git_commit`, `n_target`, `theta_split`, `theta_objective`. `validate_probe` checks a file path.

## Direction estimator interface (T05)

Code: `src/probepipe/directions/`. Every estimator of Section 3.5 is a subclass of `DirectionEstimator` and is created by name:

```python
from probepipe.directions import get_estimator

direction = get_estimator("lw", cfg).fit(acts, labels, item_ids, seed)
scores = direction.score(other_acts)   # float64, s = beta . x, no intercept
```

Inputs of `fit`:

| Argument | Type | Content |
|---|---|---|
| `acts` | float32 `(n, D)` | one layer's fit rows, as `read_layer` returns them |
| `labels` | int `(n,)` | values in `labels.positive` / `labels.negative`; both classes present |
| `item_ids` | `(n,)` | the rows' item IDs (used by `cvlr` for grouped folds) |
| `seed` | int | the run seed, recorded; the closed-form estimators do not use it |

Output, a frozen `Direction`:

| Field | Type | Content | Goes to |
|---|---|---|---|
| `estimator` | str | Section 3.5 name | probe metadata `estimator` |
| `beta` | float64 `(D,)` | the direction, always in raw activation space | probe tensor `beta` (stored float32) |
| `mu_pos`, `mu_neg` | float64 `(D,)` | class means of the rows used | probe tensors `mu_pos`, `mu_neg` |
| `lam` | float | shrinkage (`lw`, `oas`) or regularisation (`cvlr`, `copylr`) constant actually used; NaN for `mm` | probe metadata `lambda`, metrics `lambda` |
| `n_train` | int | rows used | probe metadata `n_train_rows`, metrics `n_train` |
| `fit_seconds` | float | wall time of the fit after the input checks | metrics `fit_seconds` |
| `jittered` | bool | true only if the Cholesky jitter of T05 step 6 was needed | run log |
| `scale_mean`, `scale_std` | float64 `(D,)` or None | z-scoring statistics, set only by `cvlr`/`copylr` | probe tensors `scale_mean`, `scale_std` |
| `details` | dict | estimator-specific extras (for example T08's CV grid) | not stored in the probe file |

Rules shared by every estimator: activations are cast to `directions.covariance_dtype` (float64) before any arithmetic; class means come from the base class; the input checks reject non-float32 input, labels outside {0, 1}, a missing class, mismatched lengths and non-finite values. `lw` and `oas` fit `LedoitWolf` / `OAS` with `assume_centered=True` on the class-centred residuals and solve with Cholesky; if the factorisation fails, `directions.cholesky_jitter` × trace/D is added to the diagonal once and a warning is logged.

To add an estimator (T08): subclass `DirectionEstimator`, set `name`, implement `_fit(x, labels, item_ids, seed, mu_pos, mu_neg) -> FitParts(beta, lam, ...)`, and call `register_estimator(cls)`.

### Logistic baselines (T08)

Code: `src/probepipe/baselines/`. `import probepipe.baselines` registers `cvlr` and `copylr`. `cvlr` also needs the split manifest's `cv_fold` for the same rows; estimators that need it have `needs_cv_fold = True`:

```python
import probepipe.baselines
direction = get_estimator("cvlr", cfg).fit(acts, labels, item_ids, seed, cv_fold=fit_rows["cv_fold"])
```

`cv_fold` must use exactly the folds 0..4, keep both rows of an item in one fold, and give every fold both classes; otherwise `DirectionError`. Both baselines always set `scale_mean` and `scale_std` (zeros and ones for raw scaling), as the probe validator requires for `probe.scaled_estimators`. `details` holds `scaling`, the fitted `model` and `refit_convergence_warnings`; `cvlr` adds `cv_grid` (columns `lambda`, `C`, `scaling`, `mean_auroc`, `convergence_warnings`, `chosen`; 44 rows), `cv_auroc` and `cv_convergence_warnings`. `write_cv_grid` and `save_model` write `<stem>_cvgrid.parquet` and `<stem>.skops` beside the probe file.

`copylr` reads `lambda` from `directions.copylr.lambda_file` (`results/derived/lambda_copied.json`, written by T17), and refuses the file if its `scaling` is not `raw`. `CopiedLogistic(cfg, lam=...)` overrides the file.

## 2.4.5 Metrics file

Path: `results/runs/<run_id>/metrics.parquet`.

Columns, in order: `experiment`, `task_id`, `run_id`, `git_commit`, `model`, `dataset`, `concept`, `layer` (int16), `layer_rule`, `estimator`, `lambda` (float64), `n_train` (int32), `n_target` (int32), `threshold_rule`, `threshold_split`, `objective`, `label_mode`, `repetition` (int8), `fit_dataset`, `seed` (int32), `eval_split`, `metric`, `value` (float64), `n_pos_eval` (int32), `n_neg_eval` (int32).

Allowed `metric` names are the `metrics.names` list in `configs/base.yaml`. One row per setting and metric. `validate_metrics` checks a file path. It also checks that `n_train` ≤ `n_target` (or `n_target` = −1, all fit rows) and that `repetition` is −1 exactly on `label_mode = real` rows (`pipeline.unset_index`).

## 2.4.6 Gate file

Path: `results/runs/<run_id>/gate.parquet`.

Columns, in order: `run_id`, `model`, `dataset`, `concept`, `layer` (int16), `estimator`, `n_train` (int32), `n_target` (int32), `seed` (int32), `gate`, `statistic` (float64), `cutoff` (float64), `decision`, `sweep_point` (int8).

`gate` is `signal`, `surface`, or `random_label`. `decision` is `pass`, `warn`, or `reject`. `sweep_point` is non-negative. `validate_gate` checks a file path.

`sweep_point` numbering (Task T10). The grids are those of `configs/gates.yaml`.

| Gate | 0 (canonical) | Sweep points |
|---|---|---|
| `signal` | `reject_below` | 1–5 follow `signal.sweep`, in order |
| `surface` | `warn_at`, `reject_at` | 1–4: reject cut-off from `surface.sweep_reject`, warn held at `warn_at`; 5–7: warn cut-off from `surface.sweep_warn`, reject held at `reject_at` |
| `random_label` | 0.5 + `delta` | 1–3: 0.5 + each value of `random_label.sweep_delta`, in order |

`cutoff` holds the decisive cut-off of the row: `reject_below` for `signal`, 0.5 + δ for `random_label`, and the reject cut-off for `surface`. A surface row's warn cut-off is not stored. It is recovered from `sweep_point` through `gates.yaml` (`warn_at` for points 0–4, `sweep_warn[k − 5]` for points 5–7).

Surface rows use the placeholders of `gates.placeholders`: `model = "none"`, `estimator = "none"`, `layer = -1`, `n_target = -1`. `n_train` is the number of fit rows the classifier used. The pooled MWE row has `concept = "mwe"`.

## 2.4.7 Canonical results

`results/canonical/results_v1.csv` uses the columns of 2.4.5, UTF-8, LF, six significant digits. `FROZEN.json` holds `sha256`, `n_rows`, `git_tag`, `git_commit`, `frozen_utc`, `frozen_by`, and the included `run_id`s. Produced by T23.

## 2.4.8 Derived constants

`results/derived/layer_choice.json` and `results/derived/lambda_copied.json`. Produced by T11 and T17.

`layer_choice.json` (T11, extended by T20) maps each model short name to one entry. It is written by `scripts/choose_layer.py` and validated by `probepipe.schemas.validate_layer_choice`:

| Key | Type | Meaning |
|---|---|---|
| `layer` | int | the swept layer, in 1 … L (`layers.selection_excludes_embedding`) |
| `n_blocks` | int | L, equal to `models.<model>.blocks` |
| `relative_depth` | float | `layer / n_blocks` (E5) |
| `closed_form_variant` | string | `lw` or `oas`: the better `layers.choice_estimators` mean at `layer`, ties to `layers.tie_favours` |
| `near_tie` | bool | a higher layer was within `layers.near_tie_margin` of the best mean, and the lower one was taken |
| `held_out_concepts` | list of strings | exactly the `held_out` concepts of `concepts.yaml` |
| `seeds` | list of ints | the seeds averaged over |
| `mean_auroc_by_layer` | object | for every layer 1 … L, `{mm, lw, oas, choice_mean}`: mean thr AUROC over concepts and seeds; `choice_mean` is the mean of `lw` and `oas`, the value Section 3.9 maximises |
| `run_id` | string | the S1 run whose metrics produced the entry |

`scripts/check_layer_choice.py` re-derives every entry from its run's metrics with separate code (T11 acceptance test (d)).

`lambda_copied.json` (T17 step 1) is the copied constant of `copylr` (Section 3.5). It is written once by `scripts/choose_lambda_copied.py`, which refuses to overwrite it, and validated by `probepipe.schemas.validate_lambda_copied`:

| Key | Type | Meaning |
|---|---|---|
| `lambda` | float | the λ `cvlr` chose; a value of `directions.cvlr.lambdas` |
| `scaling` | string | `directions.copylr.scaling` (`raw`); the `cvlr` grid is restricted to it |
| `dataset`, `model`, `seed`, `n_target` | string, string, int, int | `directions.copylr.lambda_source_*` (`halud`, `qwen1.5b`, 11, 1000) |
| `layer` | int | the swept layer of `model` in `layer_choice.json` |
| `n_train` | int | fit rows used |
| `cv_auroc` | float | mean CV AUROC of the chosen λ |
| `mean_auroc_by_lambda` | object | mean CV AUROC for every λ of the grid (keys are the λ values); its best value, ties to the larger λ, is `lambda` |
| `run_id` | string | the T17 run that chose it |

## Gates API (T10)

`from probepipe.gates import ...`. Every gate returns a `GateResult(gate, statistic, cutoff, decision, n_fit_rows, n_thr_rows, shuffled_aurocs)`. A non-finite statistic raises `ValueError` and is never written. Gates read only the `fit` and `thr` splits.

| Function | Inputs | Returns |
|---|---|---|
| `signal_gate(scores_thr, y_thr, cfg, n_fit_rows=None)` | float64 scores of the thr rows, their real labels | `GateResult` for `signal`: AUROC, reject if < `reject_below` |
| `random_label_gate(x_fit, y_fit, items_fit, x_thr, y_thr, items_thr, refit, seed, cfg, repetitions=None)` | float32 activations, labels and item IDs of the fit and thr rows; `refit(x, y, item_ids) -> β (D,)` with hyperparameters already bound; `repetitions` defaults to `range(gates.random_label.repetitions)` | `GateResult` for `random_label`: median shuffled AUROC, per-repetition AUROCs in `shuffled_aurocs`; raises `ShuffledLabelLeakError(repetition, auroc)` outside `[leak_low, leak_high]` |
| `surface_gate(rows, splits, seed, cfg)` | manifest rows (`row_id`, `label`, nine surface columns) and the split manifest of `seed` | `GateResult` for `surface`: thr AUROC of the surface classifier |
| `surface_gate_rows(rows_by_dataset, splits_for, run_id, cfg)` | `{dataset: rows}`, `splits_for(dataset, seed) -> splits` | canonical gate rows for every dataset, the pooled MWE result concepts and each result concept, per experiment seed |
| `within_item_shuffle(labels, item_ids, seed, repetition, cfg)` | labels and item IDs (both rows of every item) | new labels; generator `default_rng(seed × seed_multiplier + repetition)`; independent of row order |
| `decide(gate, statistic, sweep_point, cfg)` | a stored statistic and a sweep point | `(cutoff, decision)`, the single decision rule |
| `to_gate_rows(result, *, run_id, model, dataset, concept, layer, estimator, n_train, seed, sweep_point=0, cfg=None)` | a `GateResult` and the setting | one-row DataFrame in the 2.4.6 column order and types |
| `write_gate_rows(frame, path)` | gate rows | appends to `gate.parquet`; validates with `validate_gate` before replacing the file |
| `sweep(gate_rows, cfg)` | canonical rows (`sweep_point = 0`) | rows for points 1 … k, decisions recomputed by `decide`, nothing refitted |

T09 call sequence, per (concept, estimator, n, seed) setting, as exercised by `tests/gates/test_t09_contract.py`:

1. `direction = get_estimator(name, cfg).fit(x_fit, y_fit, items_fit, seed)`, then `scores_thr = direction.score(x_thr)`.
2. `signal = signal_gate(scores_thr, y_thr, cfg, n_fit_rows=direction.n_train)`.
3. `refit = lambda x, y, items: estimator.fit(x, y, items, seed).beta`. For `cvlr`, bind the real-label λ and scaling instead of re-running CV.
4. `shuffled = random_label_gate(x_fit, y_fit, items_fit, x_thr, y_thr, items_thr, refit, seed, cfg)`. Then `selectivity(signal.statistic, shuffled.shuffled_aurocs)` and `auroc_shuffled(shuffled.shuffled_aurocs)` come from T07.
5. `write_gate_rows(pd.concat([to_gate_rows(r, **setting) for r in (signal, shuffled)]), path)` (`setting` includes `n_target`), then `write_gate_rows(sweep(canonical, cfg), path)`.

Surface rows are computed once per dataset and seed, not per probe. Placeholders (`gates.placeholders`): `model = "none"`, `estimator = "none"`, `layer = -1`, `n_target = -1`, `n_train` = surface fit rows, pooled MWE `concept = "mwe"`. The `sweep_point` numbering is under 2.4.6 above.

## Pipeline API (T09)

Code: `src/probepipe/pipeline/`; entry point `scripts/run_pipeline.py --plan <name> [--resume <run_id>]`. A plan is `experiment_plans.<name>` in `configs/base.yaml`; `Plan.from_config(cfg, name)` reads it and `plan.settings(cfg, n_blocks, swept_layer)` lists its settings.

```python
from probepipe.pipeline import Plan, PipelineInputs, run_plan, run_setting, load_probe

plan = Plan.from_config(cfg, "E1")
inputs = PipelineInputs(cfg, root, plan.model, plan.dataset, plan.cache)   # row order, revision, registry checks
run_plan(inputs, plan, plan.settings(cfg, inputs.n_blocks, swept_layer), cfg,
         run_id=run_id, git_commit=commit, root=root)
```

Plan keys: `experiment` (default: the plan's name), `task_id`, `model`, `dataset`, `cache` (default: the dataset), `concepts` (`dev`, `held_out`, `results`, or a list; default: MWE's 40 result concepts, or the dataset's own name), `n_train` (the n asked for, stored as `n_target`; −1 or absent = all fit rows), `estimators`, `layer_rules`, `seeds`, `eval_splits` (default `thr`, `test`), `thresholds` (a list of `rule/objective/split`; or the single `threshold_rule`, `objective`, `threshold_split` of E1), `shuffle_repetitions`, `copylr_lambda` (development stand-in only), `swept_layer: sweep` (development: run the `sweep` sub-plan on held-out concepts first in the same run).

Rows of one setting (`metric_layout`), for each evaluation split in order:

| Rows | `threshold_*`, `objective` | `label_mode`, `repetition` | Split |
|---|---|---|---|
| `auroc`, `lambda_used`, `fit_seconds`, `n_train_rows` | `none` | `real`, −1 | every evaluation split |
| `selectivity`, `auroc_shuffled`, `surface_auroc` | `none` | `real`, −1 | `thr` only, where the gates run (plans with gates) |
| `auroc` of each shuffled refit | `none` | `shuffled`, 0 … k−1 | `thr` only (plans with gates) |
| per threshold spec under `target_fpr`: `recall_at_target`, `achieved_fpr`, `thr_negatives` | the spec | `real`, −1 | every evaluation split |
| per threshold spec under `balanced`: `balanced_acc`, `thr_negatives` | the spec | `real`, −1 | every evaluation split |

`thr_negatives` counts the negatives of the split θ was set on (the spec's split), whatever the evaluation split. `lambda_used` is NaN for `mm`; `platt` and `iso` under `target_fpr` give NaN metrics. Scores always use the probe file's float32 β, so `load_probe(path).score(x)` reproduces every stored metric. The probe's `theta` is the `target_fpr` vector on `thr`; other thresholds appear only in the metrics.

Gate rows per setting: `signal` and `random_label` at `sweep_point` 0 and their sweep points, keyed by the probe (`GATE_KEY`: two layer rules at the same layer share them). Surface rows: one canonical row per (concept, seed) of the plan, placeholders as above; T16 still builds the full surface table with `surface_gate_rows`.

Restart: a setting is complete when the metrics file holds all its `metric_layout` rows under its `SETTING_KEY`; complete settings are skipped. Rows of incomplete settings are removed from both files before those settings run again. A `ShuffledLabelLeakError` stops the batch.
