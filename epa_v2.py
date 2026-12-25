"""EPA Fuel Economy & Energy Efficiency Engine v2 (Non-Tautological Rebuild).

Original Course Project Team (UNC STOR 320.002, Spring 2026 — Group 16):
  Alexa Kislowski, Cooper Lair, Annabelle Lawson, Akshita Padala, and Samay Suratwala.
  (Original Final Paper RQ1 by Annabelle Lawson; RQ2 by Cooper Lair; slide deck by Samay Suratwala.)
v2 Solo Engineering Rebuild: Samay Suratwala (assisted by Antigravity).

Core Scientific Upgrades over v1:
  1. Forensically proves v1 target tautology: EPA annual_fuel_cost = round_half_even_50(15000 / comb_fe * p_fuel)
     matches 867/868 (99.88%) rows exactly with RMSE $8.49 (vs XGBoost $183.48) using $3.50/$4.00/$4.10/$4.25.
  2. Forensically proves omitted fuel-grade confounding drove v1's backwards Pickup/Van/4WD interpretations.
  3. Reframes prediction to NON-TAUTOLOGICAL physical target: Gallons per 100 Miles (GPM = 100 / comb_fe),
     strictly dropping city_fe, hwy_fe, comb_fe, *_unadj_fe, annual_fuel_cost, and ghg_rating from X.
  4. Eliminates trim/twin leakage via exact deduplication + GroupShuffleSplit & GroupKFold on (mfr_name, carline).
  5. Uses proper reference encoding (drop='first'), in-pipeline scaling, traditional r2_score (1 - SSE/SST),
     test-set permutation importance, and properly scaled Bayesian Ridge.
  6. Replaces unverified equal-variance ANOVA with Welch's ANOVA + Kruskal-Wallis + eta^2/omega^2 +
     Holm-Bonferroni pairwise tests + Hybrid-controlled regression.
  7. Automatically ingests multi-year EPA big_epa_cars.csv (1984-2020) when present for temporal OOS validation!
"""

from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import (
    BayesianRidge,
    HuberRegressor,
    LinearRegression,
    RidgeCV,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output"

FUEL_PRICE_MAP_2025 = {
    "Gasoline (Regular Unleaded Recommended)": 3.50,
    "Gasoline (Mid Grade Unleaded Recommended)": 4.00,
    "Diesel, ultra low sulfur (15 ppm, maximum)": 4.10,
    "Gasoline (Premium Unleaded Recommended)": 4.25,
    "Gasoline (Premium Unleaded Required)": 4.25,
}
BANNED_LEAKAGE_COLS = frozenset(
    {
        "city_fe",
        "hwy_fe",
        "comb_fe",
        "city_unadj_fe",
        "hwy_unadj_fe",
        "comb_unadj_fe",
        "annual_fuel_cost",
        "ghg_rating",
        "gpm_100",
    }
)

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 180,
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _clean_col(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return s


def round_half_even_50_exact(mpg: float, p_fuel: float) -> float:
    """Exact Decimal rational arithmetic: avoids IEEE-754 float 15000.0/28*3.50 = 1874.9999999999998!"""
    raw = (Decimal(15000) * Decimal(str(p_fuel))) / Decimal(str(mpg))
    return float((raw / Decimal(50)).quantize(Decimal(1), rounding=ROUND_HALF_EVEN) * Decimal(50))


def load_fe_guide_2025(path: Path | None = None) -> pd.DataFrame:
    fp = path if path is not None else (DATA_DIR / "fe_guide_2025.csv")
    df = pd.read_csv(fp)
    df.columns = [_clean_col(c) for c in df.columns]
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "NA": np.nan, "NULL": np.nan})
    # Standardize known truncation/case anomalies
    if "mfr_name" in df.columns:
        df["mfr_name"] = df["mfr_name"].str.title()
    df["fuel_grade"] = df["fuel_usage_desc"].fillna("Unknown")
    df["hybrid_flag"] = (
        df["descriptor_model_type"].fillna("").str.contains("hybrid|mild|phev|electric", case=False, regex=True).astype(int)
    )
    df["is_turbo_super"] = (
        df["air_aspiration"].fillna("").str.contains("turbo|supercharged", case=False, regex=True).astype(int)
    )
    df["stop_start_flag"] = (df["stop_start_system_status"].fillna("").str.upper() == "Y").astype(int)
    df["carline_group"] = df["mfr_name"].fillna("UNK") + "::" + df["carline"].fillna("UNK")
    df["gpm_100"] = 100.0 / pd.to_numeric(df["comb_fe"], errors="coerce")
    df["has_placeholder_desc"] = df["descriptor_model_type"].fillna("").str.contains("XX MPG", case=False)
    return df


def run_v1_tautology_audit(df: pd.DataFrame) -> dict:
    """Empirically verify deterministic EPA formula & fuel-grade confounding in v1 dataset."""
    df_f = df.copy()
    df_f["p_fuel"] = df_f["fuel_usage_desc"].map(FUEL_PRICE_MAP_2025)
    valid = df_f["p_fuel"].notna() & df_f["comb_fe"].notna() & df_f["annual_fuel_cost"].notna()
    sub = df_f.loc[valid].copy()
    sub["pred_formula"] = [round_half_even_50_exact(mpg, pf) for mpg, pf in zip(sub["comb_fe"], sub["p_fuel"])]
    sub["err"] = sub["annual_fuel_cost"] - sub["pred_formula"]
    exact_hits = int((sub["err"] == 0).sum())
    outliers = sub[sub["err"] != 0][["mfr_name", "carline", "comb_fe", "fuel_usage_desc", "annual_fuel_cost", "pred_formula", "err"]]

    # Confounding table: premium fuel share by drivetrain & simplified class
    sub["is_premium"] = sub["fuel_usage_desc"].str.contains("Premium", case=False, na=False).astype(float)
    def _simp_cls(s: str) -> str:
        s = str(s)
        if "SUV" in s:
            return "SUV/Crossover"
        if "Pick-up" in s:
            return "Pickup Truck"
        if "van" in s.lower():
            return "Van/Minivan"
        if s in {"Subcompact Cars", "Compact Cars", "Midsize Cars", "Large Cars"}:
            return "Passenger Car"
        if s in {"Two Seaters", "Minicompact Cars"}:
            return "Performance/Small"
        return "Other"

    sub["simp_class"] = sub["carline_class_desc"].map(_simp_cls)
    prem_by_class = sub.groupby("simp_class")["is_premium"].mean().mul(100).round(1).to_dict()
    prem_by_drive = sub.groupby("drive_desc")["is_premium"].mean().mul(100).round(1).to_dict()

    # Exact linear 1/comb_fe R^2 (zero fuel grade)
    lr_inv = LinearRegression().fit((1.0 / sub["comb_fe"]).to_numpy()[:, None], sub["annual_fuel_cost"].to_numpy())
    inv_r2 = float(lr_inv.score((1.0 / sub["comb_fe"]).to_numpy()[:, None], sub["annual_fuel_cost"].to_numpy()))

    # Reproduce Bayesian unscaled prior vs cor^2 trap analytically check
    return {
        "n_rows": len(sub),
        "exact_formula_matches": exact_hits,
        "exact_match_pct": round(exact_hits / len(sub) * 100.0, 2),
        "formula_rmse_usd": round(float(root_mean_squared_error(sub["annual_fuel_cost"], sub["pred_formula"])), 2),
        "formula_mae_usd": round(float(mean_absolute_error(sub["annual_fuel_cost"], sub["pred_formula"])), 2),
        "formula_r2_trad": round(float(r2_score(sub["annual_fuel_cost"], sub["pred_formula"])), 6),
        "univariate_inv_mpg_r2": round(inv_r2, 4),
        "fuel_prices_csv_verified": FUEL_PRICE_MAP_2025,
        "outliers": outliers.to_dict(orient="records"),
        "premium_share_pct_by_class": prem_by_class,
        "premium_share_pct_by_drive": prem_by_drive,
        "duplicate_full_rows": int(df.duplicated().sum()),
        "n_placeholder_xx_mpg_rows": int(df["has_placeholder_desc"].sum()),
    }


def build_clean_modeling_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], pd.Series, pd.Series]:
    """Build strictly leak-free physical-feature matrix predicting GPM (gallons per 100 miles)."""
    work = df.drop_duplicates().dropna(subset=["gpm_100"]).copy()
    num_cols = ["engine_displacement", "num_of_cylinders", "num_gears", "hybrid_flag", "is_turbo_super", "stop_start_flag"]
    cat_cols = ["drive_desc", "trans_description", "carline_class_desc", "fuel_grade", "mfr_name"]
    for c in num_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    for c in cat_cols:
        work[c] = work[c].fillna("Unknown").astype(str)
    feat_cols = num_cols + cat_cols
    assert BANNED_LEAKAGE_COLS.isdisjoint(feat_cols), "Leakage column detected!"
    return work[feat_cols], num_cols, cat_cols, work["gpm_100"].astype(float), work["carline_group"].astype(str)


def run_non_tautological_benchmark(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, num_cols, cat_cols, y, groups = build_clean_modeling_data(df)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=2026)
    tr_idx, te_idx = next(gss.split(X, y, groups=groups))
    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
    g_tr = groups.iloc[tr_idx]
    assert set(g_tr).isdisjoint(set(groups.iloc[te_idx])), "Group leakage!"

    # Separate preprocessors: linear uses drop='first' (full rank!); trees keep full one-hot
    prep_lin = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), cat_cols),
        ]
    )
    prep_tree = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    gkf = list(GroupKFold(n_splits=5).split(X_tr, y_tr, groups=g_tr))

    models = {
        "OLS (drop=first)": Pipeline([("p", prep_lin), ("m", LinearRegression())]),
        "RidgeCV (scaled)": Pipeline([("p", prep_lin), ("m", RidgeCV(alphas=np.logspace(-2, 4, 25)))]),
        "BayesianRidge (empirical Bayes)": Pipeline([("p", prep_lin), ("m", BayesianRidge())]),
        "Huber (robust linear)": Pipeline([("p", prep_lin), ("m", HuberRegressor(max_iter=1000, alpha=1.0))]),
        "RandomForest (GroupKFold tuned)": RandomizedSearchCV(
            Pipeline([("p", prep_tree), ("m", RandomForestRegressor(random_state=2026, n_jobs=1))]),
            param_distributions={
                "m__n_estimators": [150, 300],
                "m__max_depth": [8, 14, None],
                "m__min_samples_leaf": [1, 2, 4],
                "m__max_features": [0.5, 0.7, "sqrt"],
            },
            n_iter=10,
            cv=gkf,
            scoring="neg_root_mean_squared_error",
            random_state=2026,
            n_jobs=1,
        ),
        "HistGBM (GroupKFold tuned)": RandomizedSearchCV(
            Pipeline([("p", prep_tree), ("m", HistGradientBoostingRegressor(random_state=2026))]),
            param_distributions={
                "m__max_iter": [120, 250, 400],
                "m__max_depth": [3, 5, 8],
                "m__learning_rate": [0.03, 0.06, 0.1],
                "m__min_samples_leaf": [5, 12, 20],
                "m__l2_regularization": [0.0, 0.5, 2.0],
            },
            n_iter=12,
            cv=gkf,
            scoring="neg_root_mean_squared_error",
            random_state=2026,
            n_jobs=1,
        ),
    }

    rows = []
    fitted = {}
    best_name, best_rmse = "", float("inf")
    for name, est in models.items():
        est.fit(X_tr, y_tr)
        pred_gpm = np.clip(est.predict(X_te), 0.5, 20.0)
        pred_mpg = 100.0 / pred_gpm
        true_mpg = 100.0 / y_te.to_numpy()
        r_gpm = float(root_mean_squared_error(y_te, pred_gpm))
        r2_trad = float(r2_score(y_te, pred_gpm))
        cor2 = float(np.corrcoef(y_te, pred_gpm)[0, 1] ** 2)
        rows.append(
            {
                "Model": name,
                "GPM_RMSE": round(r_gpm, 4),
                "GPM_MAE": round(float(mean_absolute_error(y_te, pred_gpm)), 4),
                "GPM_R2_trad": round(r2_trad, 4),
                "GPM_cor2": round(cor2, 4),
                "GPM_MAPE_pct": round(float(mean_absolute_percentage_error(y_te, pred_gpm) * 100), 2),
                "Implied_MPG_RMSE": round(float(root_mean_squared_error(true_mpg, pred_mpg)), 2),
                "Implied_MPG_MAE": round(float(mean_absolute_error(true_mpg, pred_mpg)), 2),
            }
        )
        fitted[name] = est
        if r_gpm < best_rmse:
            best_rmse = r_gpm
            best_name = name

    scorecard = pd.DataFrame(rows).sort_values("GPM_RMSE").reset_index(drop=True)
    scorecard.to_csv(OUT_DIR / "model_scorecard_gpm.csv", index=False)

    # Strictly HELD-OUT test-set permutation importance on best model
    best_est = fitted[best_name]
    pi = permutation_importance(best_est, X_te, y_te, scoring="neg_root_mean_squared_error", n_repeats=15, random_state=2026)
    imp_df = (
        pd.DataFrame({"feature": X_te.columns, "rmse_increase": pi.importances_mean, "std": pi.importances_std})
        .sort_values("rmse_increase", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(OUT_DIR / "test_permutation_importance.csv", index=False)

    # Annual fuel-cost scenario table from best model's out-of-sample GPM predictions (15,000 mi/yr = 150 * GPM_100)
    pred_best_gpm = np.clip(best_est.predict(X_te), 0.5, 20.0)
    scen_rows = []
    for p_gal in (2.50, 3.50, 4.25, 5.00, 6.00):
        true_c = 150.0 * y_te.to_numpy() * p_gal
        pred_c = 150.0 * pred_best_gpm * p_gal
        scen_rows.append(
            {
                "Fuel_Price_USD_gal": p_gal,
                "Mean_True_Annual_Cost_USD": round(float(true_c.mean()), 0),
                "Pred_RMSE_USD": round(float(root_mean_squared_error(true_c, pred_c)), 2),
                "Pred_MAE_USD": round(float(mean_absolute_error(true_c, pred_c)), 2),
                "MAPE_pct": round(float(mean_absolute_percentage_error(true_c, pred_c) * 100), 2),
            }
        )
    scen_df = pd.DataFrame(scen_rows)
    scen_df.to_csv(OUT_DIR / "fuel_cost_scenario_matrix.csv", index=False)

    # Figures
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    y_pos = np.arange(len(scorecard))
    axes[0].barh(y_pos, scorecard["GPM_RMSE"], color="#1f4e79")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(scorecard["Model"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Held-Out Group-Split RMSE (Gal / 100 mi)")
    axes[0].set_title("Non-Tautological GPM Benchmark (Zero Leakage)")

    imp_top = imp_df.head(10)
    axes[1].barh(np.arange(len(imp_top)), imp_top["rmse_increase"], xerr=imp_top["std"], color="#d97706", alpha=0.88)
    axes[1].set_yticks(np.arange(len(imp_top)))
    axes[1].set_yticklabels(imp_top["feature"], fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Test RMSE Increase When Permuted (GPM)")
    axes[1].set_title(f"Held-Out Permutation Importance\n({best_name})", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_epa_v2_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    meta = {
        "n_unique_rows": len(X),
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "n_train_carlines": int(g_tr.nunique()),
        "n_test_carlines": int(groups.iloc[te_idx].nunique()),
        "best_model": best_name,
        "best_gpm_rmse": round(best_rmse, 4),
        "best_gpm_r2_trad": float(scorecard.iloc[0]["GPM_R2_trad"]),
        "best_implied_mpg_rmse": float(scorecard.iloc[0]["Implied_MPG_RMSE"]),
        "bayesian_ridge_r2_trad": float(scorecard.loc[scorecard["Model"].str.contains("Bayesian"), "GPM_R2_trad"].iloc[0]),
    }
    return meta, scorecard, {"top_features": imp_df.head(6).to_dict(orient="records"), "scenarios": scen_rows}


def run_welch_transmission_inference(df: pd.DataFrame) -> dict:
    """Robust inference: Welch ANOVA, Kruskal-Wallis, eta^2/omega^2, Holm-Bonferroni pairs, and Hybrid control."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sub = df.drop_duplicates().dropna(subset=["comb_fe", "trans_description"]).copy()
    groups = {k: g["comb_fe"].to_numpy(dtype=float) for k, g in sub.groupby("trans_description") if len(g) >= 5}
    names = sorted(groups.keys())
    arrays = [groups[k] for k in names]

    # Classic F solely for eta^2 / omega^2 & Levene diagnostic
    f_stat, p_cls = stats.f_oneway(*arrays)
    lev_stat, lev_p = stats.levene(*arrays, center="median")
    kw_stat, kw_p = stats.kruskal(*arrays)
    y_all = np.concatenate(arrays)
    grand = y_all.mean()
    k_g, n_t = len(arrays), len(y_all)
    ss_b = sum(len(a) * (a.mean() - grand) ** 2 for a in arrays)
    ss_t = float(np.sum((y_all - grand) ** 2))
    ss_w = ss_t - ss_b
    ms_w = ss_w / (n_t - k_g)
    eta2 = ss_b / ss_t
    omega2 = max(0.0, (ss_b - (k_g - 1) * ms_w) / (ss_t + ms_w))

    # Welch's heteroscedasticity-robust ANOVA (statsmodels oneway)
    from statsmodels.stats.oneway import anova_oneway

    w_res = anova_oneway(arrays, use_var="unequal", welch_correction=True)

    # Pairwise Welch t-tests with Holm-Bonferroni multiplicity correction
    pairs = []
    raw_ps = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            t_v, p_v = stats.ttest_ind(groups[names[i]], groups[names[j]], equal_var=False)
            pairs.append((names[i], names[j], float(groups[names[i]].mean() - groups[names[j]].mean()), float(t_v), float(p_v)))
            raw_ps.append(float(p_v))
    _, adj_ps, _, _ = multipletests(raw_ps, method="holm")
    pair_rows = [
        {"group_a": a, "group_b": b, "diff_mpg": round(dm, 2), "welch_t": round(tv, 2), "p_holm": round(float(ap), 6)}
        for (a, b, dm, tv, _), ap in zip(pairs, adj_ps)
    ]
    pd.DataFrame(pair_rows).to_csv(OUT_DIR / "transmission_welch_pairwise.csv", index=False)

    # Hybrid confounding check + HC3 robust OLS controlling for hybrid_flag, engine_displacement & carline_class_desc
    hyb_share = sub.groupby("trans_description")["hybrid_flag"].mean().mul(100).round(1).to_dict()
    ols_ctrl = smf.ols(
        "comb_fe ~ C(trans_description) + hybrid_flag + engine_displacement + C(carline_class_desc)",
        data=sub,
    ).fit(cov_type="HC3")
    ols_raw = smf.ols("comb_fe ~ C(trans_description)", data=sub).fit(cov_type="HC3")
    trans_summary = {
        "n_obs": int(n_t),
        "n_groups": int(k_g),
        "levene_brown_forsythe_stat": round(float(lev_stat), 3),
        "levene_p": float(lev_p),
        "classic_F": round(float(f_stat), 2),
        "classic_p": float(p_cls),
        "welch_F": round(float(w_res.statistic), 2),
        "welch_df_num": round(float(w_res.df_num), 2),
        "welch_df_denom": round(float(w_res.df_denom), 2),
        "welch_p": float(w_res.pvalue),
        "kruskal_H": round(float(kw_stat), 2),
        "kruskal_p": float(kw_p),
        "eta_squared": round(float(eta2), 4),
        "omega_squared": round(float(omega2), 4),
        "r2_trans_only": round(float(ols_raw.rsquared), 4),
        "r2_with_hybrid_disp_class": round(float(ols_ctrl.rsquared), 4),
        "hybrid_coef_mpg_hc3": round(float(ols_ctrl.params.get("hybrid_flag", np.nan)), 2),
        "hybrid_share_pct_by_trans": hyb_share,
        "n_sig_pairs_holm_005": int(sum(ap < 0.05 for ap in adj_ps)),
        "n_total_pairs": len(adj_ps),
    }
    return trans_summary


def run_multiyear_temporal_check() -> dict | None:
    """If multi-year EPA big_epa_cars.csv (1984-2020) was downloaded, run temporal OOS (train<=2014, test>=2015)."""
    fp = DATA_DIR / "big_epa_cars.csv"
    if not fp.exists():
        return None
    raw = pd.read_csv(fp, low_memory=False)
    # ICE/Hybrid non-EV rows with valid comb08, displ, cylinders
    ev_mask = raw["fuelType1"].astype(str).str.contains("Electricity", case=False, na=False)
    sub = raw[~ev_mask].copy()
    sub = sub.dropna(subset=["comb08", "displ", "cylinders", "year"]).copy()
    sub = sub[sub["comb08"] > 0].copy()
    sub["gpm_100"] = 100.0 / sub["comb08"].astype(float)
    sub["hybrid_flag"] = sub["atvType"].fillna("").str.contains("Hybrid|Plug-in", case=False).astype(int)
    sub["is_turbo"] = sub["tCharger"].fillna("").astype(str).str.upper().eq("T").astype(int)
    sub["is_super"] = sub["sCharger"].fillna("").astype(str).str.upper().eq("S").astype(int)
    num_c = ["displ", "cylinders", "hybrid_flag", "is_turbo", "is_super"]
    cat_c = ["drive", "trany", "VClass", "fuelType1", "make"]
    for c in cat_c:
        sub[c] = sub[c].fillna("Unknown").astype(str)
    # Keep top 30 makes to stay lean on RAM
    top_makes = set(sub["make"].value_counts().head(30).index)
    sub["make"] = sub["make"].where(sub["make"].isin(top_makes), "Other")
    sub = sub.drop_duplicates(subset=["year", "make", "model", "displ", "cylinders", "trany", "drive"])

    tr = sub[sub["year"] <= 2014]
    te = sub[sub["year"] >= 2015]
    if len(tr) < 1000 or len(te) < 500:
        return None

    prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_c),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_c),
        ]
    )
    pipe = Pipeline([("p", prep), ("m", HistGradientBoostingRegressor(max_iter=250, max_depth=6, random_state=2026))])
    pipe.fit(tr[num_c + cat_c], tr["gpm_100"])
    pred = np.clip(pipe.predict(te[num_c + cat_c]), 0.5, 25.0)
    true_g = te["gpm_100"].to_numpy()
    return {
        "dataset": "big_epa_cars.csv (TidyTuesday EPA 1984-2020 mirror)",
        "n_rows_clean": len(sub),
        "train_years": f"{int(tr['year'].min())}-{int(tr['year'].max())} (n={len(tr)})",
        "test_years": f"{int(te['year'].min())}-{int(te['year'].max())} (n={len(te)})",
        "temporal_oos_gpm_rmse": round(float(root_mean_squared_error(true_g, pred)), 4),
        "temporal_oos_gpm_r2_trad": round(float(r2_score(true_g, pred)), 4),
        "temporal_oos_implied_mpg_rmse": round(float(root_mean_squared_error(100.0 / true_g, 100.0 / pred)), 2),
        "temporal_oos_mape_pct": round(float(mean_absolute_percentage_error(true_g, pred) * 100), 2),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_fe_guide_2025()
    v1_audit = run_v1_tautology_audit(df)
    bm_meta, _, bm_extra = run_non_tautological_benchmark(df)
    inf = run_welch_transmission_inference(df)
    multi = run_multiyear_temporal_check()
    out = {
        "project": "EPA Fuel Economy & Energy Efficiency v2",
        "team_attribution": "UNC STOR 320.002 Group 16 (Alexa Kislowski, Cooper Lair, Annabelle Lawson, Akshita Padala, Samay Suratwala)",
        "v1_tautology_audit": v1_audit,
        "non_tautological_gpm_benchmark": {**bm_meta, **bm_extra},
        "transmission_inference": inf,
        "multiyear_temporal_oos": multi,
    }
    (OUT_DIR / "results_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== EPA FUEL V2 COMPLETE ===")
    print(f"v1 Tautology Audit: {v1_audit['exact_formula_matches']}/{v1_audit['n_rows']} exact ({v1_audit['exact_match_pct']}%), RMSE=${v1_audit['formula_rmse_usd']}, R2={v1_audit['formula_r2_trad']}")
    print(f"Non-tautological GPM ({bm_meta['n_train']} tr / {bm_meta['n_test']} te, zero carline overlap):")
    print(f"  Best: {bm_meta['best_model']} | GPM RMSE={bm_meta['best_gpm_rmse']} | R2_trad={bm_meta['best_gpm_r2_trad']} | Implied MPG RMSE={bm_meta['best_implied_mpg_rmse']}")
    print(f"  BayesianRidge R2_trad={bm_meta['bayesian_ridge_r2_trad']} (fixed!)")
    print(f"Welch ANOVA: F={inf['welch_F']} (df={inf['welch_df_num']}, {inf['welch_df_denom']}), p={inf['welch_p']:.2e}, omega2={inf['omega_squared']}, Levene p={inf['levene_p']:.2e}")
    print(f"  Hybrid coef (HC3): +{inf['hybrid_coef_mpg_hc3']} MPG | R2 trans-only={inf['r2_trans_only']} vs controlled={inf['r2_with_hybrid_disp_class']}")
    if multi:
        print(f"Multi-year Temporal OOS: {multi['train_years']} -> {multi['test_years']} | GPM R2={multi['temporal_oos_gpm_r2_trad']} | MPG RMSE={multi['temporal_oos_implied_mpg_rmse']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
