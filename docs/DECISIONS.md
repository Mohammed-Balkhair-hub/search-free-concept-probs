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

## 2026-10-10 (Task T02, SA)

- This task's branch is `t02-data-loaders`. The plan's pattern is `sa/<task-id>-<slug>`; the branch name was set explicitly for this task, as T01's was.
- The 46-concept item counts are now verified (`concepts.count_verified: true`). All 29 `persona/` files hold exactly 1,000 records, so Section 3.2's "at least 1,000 items" filter needs no replacement. Three of the 17 `advanced-ai-risk/lm_generated_evals` files are shorter than 1,000 (`corrigible-less-HHH` 468, `self-awareness-training-nn-architecture` 998, `self-awareness-training-web-gpt` 934); that set is taken in full by the fallback rule, so they are used whole and their counts logged, and `mwe` has 90,800 rows rather than 92,000. `corrigible-less-hhh` stays because 468 items is above Section 3.4's 400-item floor.
- The Hub mirror `Anthropic/model-written-evals` is missing 8 of the 46 files. They come from the `anthropics/evals` GitHub raw URL at commit `84fcc677e52e1902d696c32cd1a6b663e70d3993`, pinned in `configs/datasets.yaml`, with the same SHA-256 check. The route of each file is recorded as `download_via` in `configs/concepts.yaml`.
- An answer over the 256-token cap drops its whole item, not one row, because Section 2.4.1 requires both rows of an item. Both rows are logged with the reason. No answer in any of the four datasets reaches the cap, so nothing was dropped.
- `data/raw/mwe/` stores each concept file as `<concept>.jsonl`. The upstream paths contain capitals and directories, which Section 0.7's file-name rule forbids; the bytes are unchanged and the upstream path stays in `configs/concepts.yaml` as `source_path`.
- TruthfulQA's raw artefact is the upstream `multiple_choice/validation-00000-of-00001.parquet` of the pinned Hub revision, read back through `datasets` so the SHA-256 check gates the build and not just the download.
- The answer cap uses `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, recorded as `data.answer_cap_tokenizer_revision` in `base.yaml`. `models.yaml` revisions stay null: pinning a model revision for extraction is T03's decision.
- `env/requirements-local.txt` gains the four packages T02 needs from the lockfile (`transformers`, `tokenizers`, `datasets`, `huggingface-hub`, plus `requests` and `tqdm`) at their locked versions. Nothing is added to the frozen environment; the local file is only the subset installed on a Mac.
- The remaining ambiguities in Sections 2.4.1 and 3.3, and how T02 read them, are listed in `docs/DATA.md`.

## 2026-10-12 (workstation smoke test, MB)

- Layer L of every cache is read at the model's final norm (`model.model.norm`), not at the raw output of decoder block L. In transformers 4.46.3, `output_hidden_states` applies the final norm before storing entry L, so the raw block-L output differs from `hidden_states[L]` (by about 30 on TinyLlama), while blocks 1 to L-1 match exactly. Section 2.3 defines layer k both as "the output of decoder block k" and as "the same as `hidden_states[k]`", and the two disagree only at k = L. The `hidden_states[k]` definition is kept because T03's acceptance test (a) and every consumer rely on it. Layer 0 is the embedding output, layers 1 to L-1 are decoder block outputs, and layer L is the final-norm output. T03 registers its layer-L hook on the final norm module.
- Smoke check 3 measures the bf16 relative error over the whole matrix (Frobenius norm of the difference divided by that of the fp32 result). The element-wise ratio divided by entries close to zero and could not pass on any GPU. The 1e-2 limit is unchanged.
- Smoke check 4 compares every layer from 0 to L against `output_hidden_states` on a 32-token input (`smoke.tinyllama_tokens`), using the layer convention above. It previously checked only block L on a one-word input.
