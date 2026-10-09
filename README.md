# search-free-concept-probs

A Search-Free, Self-Rejecting Pipeline for Building Concept Probes on Language-Model Activations.

Mohammed Balkhair, Turki AlSuhaibani, and Saeed Asiri, KAUST.

## Abstract

A probe is a small linear classifier that reads a concept, such as deception or hallucination, directly from a language model's internal activations. Probes are now used in deployed systems as a cheap first-stage monitor: the probe screens all traffic, and only what it flags is passed to an expensive model-based judge, as in Gemini. What goes wrong today is how probes are built: the layer, the direction method with its regularization strength, and the decision threshold are copied from another paper, grid-searched, or assumed, and, as far as we are aware, no published pipeline states when a probe should be rejected rather than reported. Our goal is a probe that is as cheap to build as the copied one and more trustworthy than the tuned one: a pipeline in which every constant is measured from the data or fixed once and stated, no search is run per concept, and validity checks can reject a probe or a dataset. We will test three hypotheses, about where probe accuracy comes from, whether closed-form regularization suffices, and how thresholds and copied constants fail, on three public datasets and four model sizes, reporting recall at a low target false-positive rate together with the rate actually achieved. A fourth dataset, whose labels follow from text length alone, will demonstrate that the rejection gate fires, and we will also measure how often each gate wrongly rejects a valid probe.

## Plan

The implementation plan is [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md). Task T01 sets up the repository, configuration, logging, schema validators, and continuous integration.

## Layout

The Python package is `probepipe` under `src/probepipe/`. Every constant lives in `configs/`. Shared file formats are described in [docs/SCHEMAS.md](docs/SCHEMAS.md) and checked by the validators in `src/probepipe/schemas/`.

## Checks

On a workstation with the pinned environment:

```bash
python -m pip install -r env/requirements.lock.txt
python -m pip install -e ".[dev]"
ruff check src tests scripts
pytest tests/ -m "not gpu"
python scripts/dummy_run.py
python scripts/smoke_test.py
```

GPU checks in the smoke test run on the project workstation. GitHub Actions installs a CPU build of the same PyTorch version, then runs Ruff and `pytest tests/ -m "not gpu"`.

Workstation facts and environment variables are in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).
