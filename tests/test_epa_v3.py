"""Unit tests for EPA v3 physics road-load formula and asymmetric Rockets-and-Feathers Wald test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from epa_v3 import estimate_rockets_and_feathers_asymmetry


def test_rockets_and_feathers_detects_planted_asymmetry() -> None:
    rng = np.random.default_rng(7)
    n = 600
    d_wti = pd.Series(rng.normal(0.0, 2.5, size=n))
    # Plant strong rocket (0.030 $/gal per +$1/bbl) vs slow feather (0.010 $/gal per -$1/bbl)
    d_ret = 0.030 * d_wti.clip(lower=0.0) + 0.010 * d_wti.clip(upper=0.0) + rng.normal(0.0, 0.015, size=n)
    res = estimate_rockets_and_feathers_asymmetry(pd.Series(d_ret), d_wti, n_lags=4)
    assert res["fast_2w_pos_per_10bbl"] > res["fast_2w_neg_per_10bbl"] + 0.10
    assert res["fast_2w_wald_p"] < 0.01


def test_rockets_and_feathers_symmetric_null_does_not_false_trigger() -> None:
    rng = np.random.default_rng(19)
    n = 600
    d_wti = pd.Series(rng.normal(0.0, 2.5, size=n))
    d_ret = 0.020 * d_wti + rng.normal(0.0, 0.02, size=n)
    res = estimate_rockets_and_feathers_asymmetry(pd.Series(d_ret), d_wti, n_lags=4)
    assert abs(res["cum_4w_diff_usd_gal"]) < 0.06
    assert res["cum_4w_wald_p"] > 0.05
