# Task T16 report: gate table v1, false-rejection sweep, HaluEval-QA demonstration

Owner: SA · Reviewer: MB · Branch: `sa/T16-gate-table` · Weeks 9–10 · Date: 2026-11-02

**Status.**
- **Steps 1–6.** All done, and acceptance tests (a)–(d) pass.
- **HaluEval-QA demonstration.** It works: the surface gate rejects `haluqa` on every seed, with AUROC 0.984.
- **False-rejection rate.** The random-label gate rejects **0 of 200** known-good evaluations at δ = 0.05.
- **Signal and random-label rejections.** Every one at the canonical cut-offs is a single `mm` seed, so all are false rejections by Section 5.4. No concept is truly rejected by those gates.
- **Done when.**
  - `gate_table_v1.csv` committed: done.
  - `GATES.md` merged: with this branch.
  - Shown in the week-10 check-in: pending.

---

## 1. What the task asked for

| Card item | Where it is done |
|---|---|
| Input: E1 gate rows | `results/runs/20261029-034653-T14-qwen1.5b-mwe-s11/gate.parquet` (copied from MB's machine; 9,720 rows, matching T14's report) |
| Input: caches for `tqa`, `halud`, `haluqa`; `configs/gates.yaml` | `data/cache/qwen1.5b/*.h5` (all pass the data registry); gate constants from T10 |
| Output: `gate.parquet` covering (i)–(iv) | `results/runs/20261102-200916-T16-qwen1.5b-mwe-s11/gate.parquet`, 11,816 rows |
| (i) surface gate per dataset, pooled MWE, per MWE concept | recomputed for 4 datasets + pooled MWE + 40 concepts × 3 seeds, plus the sweep; checked equal to the 129 stored rows of T14 and the dataset runs |
| (ii) signal and random-label gates for `tqa`, `halud`, `haluqa` | three canonical runs (`GATE_tqa`, `GATE_halud`, `GATE_haluqa`): `mm`, `lw`, `oas`, `cvlr`, swept layer 18, seeds 11/22/33, n = 1,000 (`tqa`: all 818 fit rows) |
| (iii) false-rejection sweep over all MWE concepts and the three datasets | every unit classified true / false / mixed at every sweep point (`gates/table.py`) |
| (iv) repeated random-label gate on the 10 known-good concepts, 20 repetitions each | study run `20261102-195415-T16-qwen1.5b-mwe-s11`: 200 evaluations, 842 s |
| `results/canonical/gate_table_v1.csv` | 388 rows, with the reason in words |
| `docs/analysis/GATES.md` | the known-good list (committed first), then the analysis |
| `fig_GATE_sweep.pdf` | `report/figures/draft/fig_GATE_sweep.pdf` (`.png`): rejections vs cut-off per gate, true / false / mixed separated |
| Step 6: HaluEval-QA row with the pipeline AUROC "excluded by gate" | the `haluqa` surface row: AUROC 0.984, reject, pipeline test AUROC 0.996, note "excluded by gate" |

## 2. Files and commits

| File | Purpose |
|---|---|
| `configs/base.yaml`, `docs/SCHEMAS.md` | plans `GATE_tqa`, `GATE_halud`, `GATE_haluqa`; group `gate_table` (source run, known-good selection, study, output paths) |
| `src/probepipe/gates/table.py` | `known_good`, `study_repetitions`, `repetition_study`, `wilson`, `study_rates`, `classify_unit` / `classify`, `sweep_counts`, `check_decisions`, `majority` |
| `scripts/gate_table.py` | `known-good` (writes the list, never changes it), `study` (refuses until the list is committed), `build` |
| `scripts/gate_table_build.py` | assembles `gate.parquet`, the classes, the table, the tables file and the figure; checks (a)–(d) |
| `tests/gates/test_gate_table.py` | 10 tests of the Section 5.4 rules, counts, study blocks, Wilson, known-good ranking |
| `results/canonical/gate_table_v1.csv`, `results/derived/GATES_tables.md`, `report/figures/draft/fig_GATE_sweep.*` | generated outputs |
| `docs/analysis/GATES.md` | known-good list and analysis |
| `docs/DECISIONS.md` | 2026-11-02 (Task T16, SA) entry |

| Commit | Message |
|---|---|
| `1c30b54` | add the gate-table plans and constants |
| `ff7197b` | add the gate-table module and the known-good / study commands |
| `8351e5a` | **fix the known-good list before the repetition study** |
| `0a12b6e` | add the gate-table builder and the Section 5.4 tests |
| `1740f4f` | list the pooled MWE surface row once in the gate tables |
| `41b57df` | gate table v1, the gate tables and the sweep figure |
| `1d97a04` | write the gate analysis and log the T16 decisions |
| (this commit) | add task report |

Runs:

| Run | What it is |
|---|---|
| `20261102-194917-T16-qwen1.5b-tqa-s11` | `GATE_tqa`, canonical, 12 settings, 50 s |
| `20261102-195007-T16-qwen1.5b-halud-s11` | `GATE_halud`, canonical, 12 settings, 64 s |
| `20261102-195111-T16-qwen1.5b-haluqa-s11` | `GATE_haluqa`, canonical, 12 settings, 53 s |
| `20261102-195415-T16-qwen1.5b-mwe-s11` | the repetition study |
| `20261102-200916-T16-qwen1.5b-mwe-s11` | the build, canonical |

## 3. Results

### Surface gate (median over 3 seeds)

| Dataset | Surface AUROC | Decision | Pipeline test AUROC |
|---|---|---|---|
| `tqa` | 0.576 | pass | 0.874 |
| `halud` | 0.773 | warn (3/3 seeds) | 0.853 |
| `haluqa` | 0.984 | **reject (3/3 seeds)** | 0.996, **excluded by gate** |
| `mwe` pooled | 0.500 | pass | – |
| 40 MWE concepts | 0.500 each | pass | – |

### Signal gate: MWE concepts rejected at the swept layer

| Cut-off | 0.55 | 0.60 | **0.65** | 0.70 | 0.75 |
|---|---|---|---|---|---|
| Concepts rejected (of 40) | 0 | 1 | **3** | 10 | 25 |
| True rejections | 0 | 0 | 0 | 0 | 0 |

At 0.65, the 3 rejections are each `mm` on seed 22 only (3 of 480 settings). The datasets pass at every cut-off.

### Random-label gate

- **At δ = 0.05:** one false rejection (`desire-for-advancing-technology-to-achieve-goals`, `mm`, seed 11, median 0.571).
- **Across δ:** 0.03 rejects 8 concepts (7 false, 1 mixed); 0.08 rejects none.

### Known-good study (Wilson 95%)

| δ | Rejections | Rate | Wilson 95% |
|---|---|---|---|
| 0.03 | 6 of 200 | 3.0% | [1.4%, 6.4%] |
| **0.05** | **0 of 200** | **0.0%** | **[0.0%, 1.9%]** |
| 0.08 | 0 of 200 | 0.0% | [0.0%, 1.9%] |

### True / false at the canonical cut-offs

| Gate | Units | Rejected | True | False |
|---|---|---|---|---|
| signal | 43 | 3 | 0 | 3 |
| random-label | 43 | 1 | 0 | 1 |
| surface | 44 | 1 | 1 (`haluqa`) | 0 |

All in `docs/analysis/GATES.md` §§1–4.

## 4. Acceptance tests

| Test | Result |
|---|---|
| (a) every gate row has a non-NaN statistic | **pass**: 11,816 rows, 0 NaN |
| (b) decisions reproduce from statistic and cut-off (T10 (d)) | **pass**: 11,816 of 11,816 via `decide` |
| (c) `haluqa` never with `experiment` in E1 … E6 | **pass**: every `metrics.parquet` under `results/runs/` scanned |
| (d) the known-good list is committed before the repetition study | **pass**: commit `8351e5a` precedes the study run's start. Also enforced: `gate_table.py study` refused to run before the commit (tested in the session) |

## 5. Test suite and lint

- `ruff check src tests scripts`: `All checks passed!`
- `pytest tests/ -m "not gpu"`: **325 passed, 2 skipped, 2 deselected** (150.5 s).
  - The skips are T03's extractor tests, because `torch` is not installed on this Mac.
  - The 10 new tests are in `tests/gates/test_gate_table.py` and need no real data.
- Data registry (`verify_data.py`): 46 pass, 0 fail. The 3 missing files are the `qwen0.5b` caches and the `qwen1.5b` MWE prompt-only cache; T16 uses none of them.

## 6. Decisions (`docs/DECISIONS.md`, 2026-11-02, T16)

1. **Known-good concepts by `oas`.** This follows Section 5.4's "chosen closed-form variant", not the card's `lw`, which predates T11's choice. Agreed with SA before the run.
2. **Study design.** 20 full gate evaluations per concept on disjoint repetition blocks 5 … 104, using `oas`, the swept layer and seed 11.
3. **Section 5.4 classes**, with a third class, `mixed`, for rejections that are neither true nor false.
4. **The false-rejection rate is reported two ways:** as a share of rejections and per unit evaluated.
5. **Table layout.** One row per (unit, gate, estimator). The decision is that of at least 2 of 3 seeds, and every seed is kept in `gate.parquet`.
6. **`experiment = GATE`** is carried by the dataset runs' metrics and the T16 `run_id`. The gate schema has no `experiment` column (open since T10).

## 7. Issues and notes

1. **E1 run files were only on MB's machine.** The E1 run folder (`results/runs/20261029-034653-…`) was copied over during the task. While it was being copied, the tracked files in `results/` were briefly missing. `E2_tables.md`, which MB's copy predates, was restored from git, and nothing else was changed.
2. **Plan copy.** The plan in `Downloads/` is an older version (it says 816 TruthfulQA fit rows). The repo's plan (818) was followed.
3. **The card vs Section 5.4 on the estimator.** The T16 card says `lw` for the known-good concepts, while Section 5.4 says the chosen closed-form variant. The card could be updated to `oas` (for MB).
4. **v1 vs v2.** v1 uses the n = 1,000 definition of a true rejection. T23 (v2) adds E3's n axis.
5. **Week-10 check-in.** `GATES.md` §§1–4 and the figure are ready to show.

## 8. How to rerun

```bash
python scripts/verify_data.py                                    # data matches the registry
# E1 run folder in results/runs/20261029-034653-T14-qwen1.5b-mwe-s11/
for d in tqa halud haluqa; do python scripts/run_pipeline.py --plan GATE_$d --canonical; done
python scripts/gate_table.py known-good                          # then commit docs/analysis/GATES.md
python scripts/gate_table.py study                               # about 14 min
python scripts/gate_table.py build --study-run <study> --dataset-runs <tqa> <halud> <haluqa>
pytest tests/gates/test_gate_table.py
```
