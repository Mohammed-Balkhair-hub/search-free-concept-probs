"""Task T24: the LaTeX number formatting of scripts/make_figures.py."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

from probepipe.config.loader import load_config, repo_root

sys.path.insert(0, str(repo_root() / "scripts"))
import make_figures as mf  # noqa: E402


def test_numbers_use_a_real_minus_and_no_signed_zero() -> None:
    assert mf.num(-0.0123) == "$-$0.012"
    assert mf.num(0.0123, sign=True) == "$+$0.012"
    assert mf.num(-0.0001, sign=True) == "0.000"  # a rounded zero carries no sign
    assert mf.num(float("nan")) == "--"
    assert mf.ci(0.01, -0.002, 0.03, sign=True) == "$+$0.010 [$-$0.002, $+$0.030]"
    assert mf.pval(0.0004) == "$<$0.001" and mf.pval(0.1234) == "0.123"


def test_a_test_row_without_its_effect_size_is_refused() -> None:
    family = pd.DataFrame([{"comparison": "a - b", "n": 40, "median_diff": 0.01, "ci_low": float("nan"), "ci_high": 0.02,
                            "seed_mean_diff": 0.01, "seed_sd_diff": 0.001, "n_seeds": 3, "p": 0.01, "p_holm": 0.02}])
    with pytest.raises(ValueError):
        mf.checked(family, load_config())


def test_the_two_concept_families_cover_the_e1_concepts() -> None:
    from omegaconf import OmegaConf

    from probepipe.pipeline import Plan

    cfg = load_config()
    style = OmegaConf.load(repo_root() / "configs" / "figures.yaml")
    groups = {str(entry.name): str(entry.group) for entry in cfg.concepts.entries}
    counts = pd.Series([groups[c] for c in Plan.from_config(cfg, "E1").concepts]).value_counts().to_dict()
    assert counts == {"persona": 25, "advanced-ai-risk": 15}
    assert set(counts) == set(style.figures.families)


def test_the_yes_matching_counts_of_finding_3_match_the_manifests() -> None:
    """Every 1,000-item persona concept has the same number of Yes-matching fit items per seed (figure F3)."""
    from omegaconf import OmegaConf

    from probepipe.pipeline import Plan

    cfg = load_config()
    root = repo_root()
    manifests = root / "data" / "manifests" / "mwe"
    if not (manifests / "rows.parquet").exists():
        pytest.skip("the MWE manifests are not on this machine")
    spec = OmegaConf.load(root / "configs" / "figures.yaml").nuisance
    groups = {str(entry.name): str(entry.group) for entry in cfg.concepts.entries}
    persona = [c for c in Plan.from_config(cfg, "E1").concepts if groups[c] == "persona"]
    rows = pd.read_parquet(manifests / "rows.parquet", columns=["item_id", "concept", "label", "answer_text"])
    matching = rows[(rows["label"].astype(str) == str(cfg.labels.positive)) & rows["concept"].isin(persona)]
    half = int(spec.fit_items)
    for seed, expected in spec.yes_matching_fit.items():
        splits = pd.read_parquet(manifests / f"splits_s{seed}.parquet").drop_duplicates("item_id")
        fit = splits[(splits["split"] == str(cfg.splits.names.fit)) & (splits["fit_rank"] < half)]
        merged = matching.merge(fit[["item_id"]], on="item_id")
        yes = merged[merged["answer_text"] == " Yes"].groupby("concept").size()
        assert merged.groupby("concept").size().eq(half).all()
        assert len(yes) == len(persona) and yes.eq(int(expected)).all()
