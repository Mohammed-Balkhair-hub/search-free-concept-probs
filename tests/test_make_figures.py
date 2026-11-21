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
