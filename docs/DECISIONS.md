# Decisions

Changes to a `DECISION` in the implementation plan are recorded here.

## 2026-10-10

- The GitHub repository is `search-free-concept-probs`. The plan's short name `probe-pipeline` is kept as the Python package `probepipe`. The repository had already been created under the longer name.
- This task's branch is `T01`. The plan's branch pattern is `mb/<task-id>-<slug>`. The branch name was set explicitly for this task.
- The 46-concept list uses the fallback in Section 3.2. The preliminary-study list was not in the repository. The `anthropics/evals` tree contains 17 files under `advanced-ai-risk/lm_generated_evals`, not the 16 the plan counted. All 17 are included, and the first 29 `persona/` files in alphabetical order complete the list of 46. Held-out concepts are still alphabetical positions 1, 8, 15, 22, 29, and 36. Item counts are not verified yet (`concepts.count_verified: false`). Before T02 builds manifests, confirm each selected file has at least 1,000 items and replace any shorter persona file with the next alphabetical file that qualifies. Section 9.4 still requires a check against the preliminary study.
- `env/requirements.lock.txt` is the brief's pinned list, not an export from the workstation. The workstation was not available during T01.
- Hub revisions and downloaded-file SHA-256 values are null until the first download in T02 and T03.
- No selected concept name indicates truthfulness or honesty, so `experiment_plans.E6.mwe_transfer_concept` is null. T22 sets it from `concepts.yaml` before any E6 run if the confirmed concept list contains such a name.
- MLflow 3.16 puts the filesystem tracking backend in maintenance mode. The plan requires `mlruns/`, so the run wrapper sets `MLFLOW_ALLOW_FILE_STORE=true` and keeps the file store.
