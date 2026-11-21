# Task T23 report: freeze the canonical results file

**Owner:** MB. **Reviewers:** TA, SA. **Branch:** `T23-freeze-canonical`, merged to `main`.

**Status:** the file is built, validated and committed with `FROZEN.json`. **Still open:** the two-person check (step 4) and the tag `v1.0-frozen` (step 5). TA and SA each run `verify` on their machine. When all three hashes agree, the tag goes on the commit that adds `results_v1.csv`.

## 1. Result

| | |
|---|---|
| File | `results/canonical/results_v1.csv`: 223,330 rows, 41.7 MB, the columns of 2.4.5, UTF-8, LF, 6 significant digits |
| SHA-256 | `6b2e5aa65be390be6984e0afc13399ede966203e85076dece641c21a6c78eb0e` |
| Runs | 19, listed in `configs/canonical_runs.yaml` |
| Gate table | `results/canonical/gate_table_v1.csv`, n-axis definition; SHA-256 `8aa4799b9dbe33ebb31138abfb971bc2fd90d8f4fa81ebff67a455b6a055c160` |
| Record | `results/canonical/FROZEN.json` (built from commit `521699b`) |

Rows per experiment:

| E1 | E2 | E3 | E4 | E5 | E6 | GATE | S1 |
|---|---|---|---|---|---|---|---|
| 21,120 | 25,920 | 68,970 | 39,360 | 42,336 | 640 | 792 | 24,192 |

## 2. Reruns needed before the freeze

Freezing rule (2) needs every run on hand and started from a clean tree. Seven runs were missing or dirty and were rerun on MB's workstation, each from a clean tree:

| What | Why | New run | Matches the old result? |
|---|---|---|---|
| E2 | SA's run folder was not shared | `20261121-213754-T15-qwen1.5b-mwe-s11` | yes: `E2_tables.md` identical except the run ID; the figure PNG byte-identical |
| T16 dataset runs (`tqa`, `halud`, `haluqa`) | not shared | `20261121-213754/213939/214159-T16-…` | yes: every gate decision and class equal; `cvlr` statistics on `halud`/`haluqa` differ by ≤ 3e-5 (different machine, as in T22) |
| T16 repetition study | not shared | `20261121-213753-T16-qwen1.5b-mwe-s11` | yes: 0 of 200 false rejections |
| T11 S1 sweeps (`qwen1.5b`, `qwen0.5b`) | started from a dirty tree | `20261121-213754-T11-…` (both) | yes: `layer_choice.json` reproduces exactly (only run IDs change); `check_layer_choice.py` passes; E5 tables identical except run IDs |

The gate table was then rebuilt twice:
- `20261121-220248-T16-…`: with SA's v1 definition, to confirm the reruns (identical classes);
- `20261121-222401-T16-…`: with the n-axis definition. This is the frozen table.

## 3. Gate table v2 content (step 6)

A true rejection now needs every estimator at every n of E3 to reject, in at least 2 of 3 seeds (Section 5.4). The v1 class is kept as `unit_class_n1000`.
- **True rejections are unchanged:** `haluqa` under the surface gate only.
- **More false and mixed rejections** at the canonical cut-offs (signal: 3 → 12 units; random-label: 1 → 19), from E3's small-n probes, mostly `mm`, rejected in single seeds.
- **A cluster for TA:** 17 random-label rejections are `mm` at n = 500 in seed 33 alone. The cell's median shuffled AUROC is 0.547, against a 0.55 cut-off. They are false by the definition (one seed).

## 4. What the task asked for

| Item | Where |
|---|---|
| (1) built by `scripts/build_canonical.py` from `configs/canonical_runs.yaml` | done |
| (2) every run: `git_dirty = false`, listed seed, `model_revision` as in `models.yaml` | checked by `run_problems`; all 19 pass |
| (3) validates against 2.4.5 | `validate_csv`: the CSV read back passes the metrics validator, LF only, header in order |
| (4) SHA-256, row count, run list in `FROZEN.json` | done; it also records the gate table's hash and sources |
| (5) tag `v1.0-frozen` | **after the two-person check** |
| (6) read-only afterwards | `build` refuses when `FROZEN.json` exists; `read_frozen` asserts the SHA-256 before returning the data (for T24's figure scripts) |

## 5. Acceptance tests

| Test | Result |
|---|---|
| three identical SHA-256 values from three machines | **1 of 3** (MB). TA and SA run `verify`. |
| `n_rows` in `FROZEN.json` equals the CSV's row count | pass (223,330) |
| no `run_id` in the CSV outside `canonical_runs.yaml` | pass (`validate_csv`) |

Tests: `tests/test_canonical.py` (8 tests: deterministic build, the four run checks, the run-list check, the hash check on read, the n-axis class). Full suite: 367 passed.

## 6. For TA and SA: the two-person check

1. Get the 19 run folders in `canonical_runs.yaml` from the Drive into `results/runs/`, and their `logs/<run_id>/run.log` into `logs/` (the run checks read them).
2. Run `python scripts/build_canonical.py verify`.
3. Report the printed `rebuilt sha256`. It must be `6b2e5aa6…c21a6c78eb0e`.

When both agree, MB tags the commit that adds `results_v1.csv` with `v1.0-frozen` and pushes the tag. The sync notes record the hash.

## 7. Files changed

| File | Change |
|---|---|
| `configs/canonical_runs.yaml` | new: the run list and the gate table's sources |
| `configs/base.yaml`, `docs/SCHEMAS.md` | `freeze` section; `gate_table.n_axis_runs` |
| `src/probepipe/results/canonical.py`, `scripts/build_canonical.py` | new: build, checks, validation, `FROZEN.json`, verify, `read_frozen` |
| `src/probepipe/gates/table.py`, `scripts/gate_table*.py` | true rejection over (estimator, n); the build reads E3's gate rows |
| `src/probepipe/schemas/metrics.py` | `validate_metrics_frame` (the CSV is validated with the same rules) |
| `results/canonical/*`, `results/derived/{E2,E5,GATES}_tables.md`, `layer_choice.json`, figures | regenerated from the clean reruns |
| `docs/analysis/GATES.md`, `docs/analysis/E5.md`, `docs/DECISIONS.md` | updated |

## 8. Drive

Upload the new run folders and their logs: `20261121-213754-T15-…`, `20261121-213753-T16-…`, `20261121-213754-T16-…`, `20261121-213939-T16-…`, `20261121-214159-T16-…`, `20261121-220248-T16-…`, `20261121-222401-T16-…`, and both `20261121-213754-T11-…`. Also make sure every other run in `canonical_runs.yaml` is there.
