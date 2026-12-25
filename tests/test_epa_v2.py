import numpy as np

from epa_v2 import (
    BANNED_LEAKAGE_COLS,
    build_clean_modeling_data,
    load_fe_guide_2025,
    run_non_tautological_benchmark,
    run_v1_tautology_audit,
    run_welch_transmission_inference,
)


def test_v1_tautology_empirically_proven() -> None:
    df = load_fe_guide_2025()
    res = run_v1_tautology_audit(df)
    assert res["n_rows"] == 868
    assert res["exact_formula_matches"] == 867
    assert res["formula_rmse_usd"] < 15.0
    assert res["formula_r2_trad"] > 0.999


def test_zero_leakage_features_and_carline_split() -> None:
    df = load_fe_guide_2025()
    X, _, _, y, groups = build_clean_modeling_data(df)
    assert BANNED_LEAKAGE_COLS.isdisjoint(X.columns)
    assert len(X) == 865  # 3 exact duplicate rows dropped
    assert np.all(np.isfinite(y))
    assert groups.nunique() > 100


def test_benchmark_and_welch_inference() -> None:
    df = load_fe_guide_2025()
    meta, sc, _ = run_non_tautological_benchmark(df)
    assert meta["best_gpm_r2_trad"] > 0.65
    assert meta["bayesian_ridge_r2_trad"] > 0.60  # fixed vs v1's -5.28!
    assert len(sc) == 6
    inf = run_welch_transmission_inference(df)
    assert inf["welch_p"] < 1e-6
    assert 0.30 < inf["omega_squared"] < 0.60
    assert inf["r2_with_hybrid_disp_class"] > inf["r2_trans_only"]
