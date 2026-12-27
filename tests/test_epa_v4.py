"""Unit tests for EPA v4 Conformalized Quantile Regression (CQR), Physical PDP & EV WTW Grid Carbon."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from epa_v3 import fit_and_evaluate_cqr
from ev_wtw_carbon import (
    EPA_KWH_PER_GAL_GAS,
    EPA_TTW_GCO2_PER_GAL_GAS,
    WTW_EV_CHARGING_TD_MULT,
    WTW_GAS_UPSTREAM_MULT,
    compute_wtw_breakeven_grid_gco2_kwh,
    mpge_to_kwh_per_100mi,
    run_ev_wtw_carbon_analysis,
)


def test_mpge_to_kwh_and_wtw_breakeven_exact_algebra() -> None:
    assert abs(float(mpge_to_kwh_per_100mi(100.0)) - EPA_KWH_PER_GAL_GAS) < 1e-9
    # Verify break-even: at grid = breakeven, BEV gCO2/mi == ICE gCO2/mi
    be = compute_wtw_breakeven_grid_gco2_kwh(30.0, 28.0, include_upstream=True)
    ice_wtw = (EPA_TTW_GCO2_PER_GAL_GAS * WTW_GAS_UPSTREAM_MULT) / 30.0
    bev_wtw = (28.0 / 100.0) * WTW_EV_CHARGING_TD_MULT * be
    assert abs(ice_wtw - bev_wtw) < 1e-6
    assert 900.0 < be < 1200.0


def test_cqr_adapts_interval_width_under_heteroscedasticity() -> None:
    rng = np.random.default_rng(123)
    n = 1500
    x = rng.uniform(1.0, 5.0, size=n)
    cyc = np.where(rng.random(n) < 0.5, "FTP_CITY", "HWFE")
    # Strong heteroscedasticity: noise scales linearly with x and is wider in FTP_CITY
    noise_sd = 0.05 * x * np.where(cyc == "FTP_CITY", 1.8, 0.7)
    y = 1.5 + 0.8 * x + rng.normal(0.0, noise_sd)
    df = pd.DataFrame({"x": x, "cyc": cyc})

    prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), ["x"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["cyc"]),
        ]
    )
    res = fit_and_evaluate_cqr(
        df.iloc[:800],
        y[:800],
        df.iloc[800:1150],
        y[800:1150],
        df.iloc[1150:],
        y[1150:],
        prep,
        cyc[800:1150],
        cyc[1150:],
        alpha=0.10,
    )
    # CQR must achieve calibrated ~90% coverage AND adapt width across heteroscedastic regimes
    assert 84.0 <= res["cqr_90_coverage_pct"] <= 96.0
    assert 84.0 <= res["mondrian_cqr_90_coverage_pct"] <= 96.0
    assert res["cqr_width_p90_over_p10"] > 2.0


def test_ev_wtw_analysis_synthetic_cold_penalty() -> None:
    ev_df = pd.DataFrame(
        [
            {"model_year": 2025, "make": "Rivian", "model": "R1S", "ev_cycle": "CD_CITY", "mpge": 100.0, "kwh_per_100mi": 33.705, "wh_per_mi": 337.05, "etw_lbs": 7000.0, "road_load_hp_60": 24.0},
            {"model_year": 2025, "make": "Rivian", "model": "R1S", "ev_cycle": "CD_20F_COLD", "mpge": 70.0, "kwh_per_100mi": 48.15, "wh_per_mi": 481.5, "etw_lbs": 7000.0, "road_load_hp_60": 24.0},
            {"model_year": 2025, "make": "Tesla", "model": "Model 3", "ev_cycle": "CD_CITY", "mpge": 140.0, "kwh_per_100mi": 24.075, "wh_per_mi": 240.75, "etw_lbs": 4000.0, "road_load_hp_60": 13.0},
            {"model_year": 2025, "make": "Tesla", "model": "Model 3", "ev_cycle": "CD_20F_COLD", "mpge": 100.0, "kwh_per_100mi": 33.705, "wh_per_mi": 337.05, "etw_lbs": 4000.0, "road_load_hp_60": 13.0},
            {"model_year": 2025, "make": "Hyundai", "model": "Ioniq 6", "ev_cycle": "CD_CITY", "mpge": 145.0, "kwh_per_100mi": 23.24, "wh_per_mi": 232.4, "etw_lbs": 4250.0, "road_load_hp_60": 12.5},
            {"model_year": 2025, "make": "Hyundai", "model": "Ioniq 6", "ev_cycle": "CD_20F_COLD", "mpge": 105.0, "kwh_per_100mi": 32.10, "wh_per_mi": 321.0, "etw_lbs": 4250.0, "road_load_hp_60": 12.5},
        ]
    )
    ice_df = pd.DataFrame(
        [
            {"model_year": 2025, "fe_mpg": 30.0},
            {"model_year": 2025, "fe_mpg": 32.0},
            {"model_year": 2025, "fe_mpg": 55.0},
        ]
    )
    res = run_ev_wtw_carbon_analysis(ev_df, ice_df)
    assert res["n_matched_20f_cold_models"] == 3
    assert res["cold_20f_energy_increase_pct"] > 30.0
    assert res["breakeven_grid_vs_ice_gco2_kwh"] > res["breakeven_grid_vs_hev_gco2_kwh"]
