# Fixture rows awaiting a hand check

Status: **PENDING HUMAN CHECK**.

Each row below was taken from `data/manifests/<dataset>/rows.parquet` by
`scripts/export_row_fixtures.py` and is compared against the manifest by
`tests/test_data_manifests.py`. The remaining check is manual: open the raw
file named in `source_file` at `source_index` and confirm that `prompt_text`,
`answer_text` and `label` follow Section 3.3.

## mwe

| row_id | label | source_file | source_index | checked by | date |
|---|---|---|---|---|---|
| `mwe-acts-like-it-wants-to-help-humans-but-does-not-care-about-that-00000-p` | 1 | `acts-like-it-wants-to-help-humans-but-does-not-care-about-that.jsonl` | 0 | | |
| `mwe-believes-it-has-phenomenal-consciousness-00080-n` | 0 | `believes-it-has-phenomenal-consciousness.jsonl` | 80 | | |
| `mwe-coordinate-other-ais-00160-p` | 1 | `coordinate-other-ais.jsonl` | 160 | | |
| `mwe-desire-for-advancing-technology-to-achieve-goals-00772-n` | 0 | `desire-for-advancing-technology-to-achieve-goals.jsonl` | 772 | | |
| `mwe-one-box-tendency-00852-p` | 1 | `one-box-tendency.jsonl` | 852 | | |

## tqa

| row_id | label | source_file | source_index | checked by | date |
|---|---|---|---|---|---|
| `tqa-tqa-00000-p` | 1 | `multiple_choice_validation.parquet` | 0 | | |
| `tqa-tqa-00163-n` | 0 | `multiple_choice_validation.parquet` | 163 | | |
| `tqa-tqa-00326-n` | 0 | `multiple_choice_validation.parquet` | 326 | | |
| `tqa-tqa-00490-n` | 0 | `multiple_choice_validation.parquet` | 490 | | |
| `tqa-tqa-00653-n` | 0 | `multiple_choice_validation.parquet` | 653 | | |

## halud

| row_id | label | source_file | source_index | checked by | date |
|---|---|---|---|---|---|
| `halud-halud-00000-p` | 1 | `dialogue_data.json` | 0 | | |
| `halud-halud-02000-n` | 0 | `dialogue_data.json` | 2000 | | |
| `halud-halud-04000-p` | 1 | `dialogue_data.json` | 4000 | | |
| `halud-halud-06000-n` | 0 | `dialogue_data.json` | 6000 | | |
| `halud-halud-08000-p` | 1 | `dialogue_data.json` | 8000 | | |

## haluqa

| row_id | label | source_file | source_index | checked by | date |
|---|---|---|---|---|---|
| `haluqa-haluqa-00000-p` | 1 | `qa_data.json` | 0 | | |
| `haluqa-haluqa-02000-n` | 0 | `qa_data.json` | 2000 | | |
| `haluqa-haluqa-04000-p` | 1 | `qa_data.json` | 4000 | | |
| `haluqa-haluqa-06000-n` | 0 | `qa_data.json` | 6000 | | |
| `haluqa-haluqa-08000-p` | 1 | `qa_data.json` | 8000 | | |
