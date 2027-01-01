# EPA Fuel Economy and Energy Physics Engine v4

Official EPA MY 2020-2027 ICE + BEV Federal Dynamometer ML, Physics-Residual Gradient Boosting, Adaptive Conformalized Quantile Regression (CQR), Mechanical Partial Dependence, EV Well-to-Wheels Grid Carbon (`UK NESO` + `US EIA-930`), Asymmetric WTI Crude-to-Pump Pass-Through (`1994-2026`), and Forensic Audit of v1.

**Author:** Samay Suratwala

---

## Core Empirical Findings

1. **v1 Fuel-Cost Target Was 99.88% Tautological:** Exact `Decimal` Banker's Rounding `round_half_even_50(15000 * p_fuel / comb_fe)` reproduces **867 / 868** rows of the 2025 EPA Guide (`RMSE = $8.49`, `MAE = $0.29`, `R2 = 0.999883`; sole outlier: Lotus Emira).
2. **Official EPA MY 2020-2027 ICE/Hybrid Federal Dyno Benchmark (`14,379` tests; train `MY 2020-24`, cal `MY 2025`, future test `MY 2026-27`, `n = 2,716`):** Using mechanical road-load power (`P_60 = (A + 60B + 3600C) * 60 / 375 HP` from official EPA coastdown coefficients `A, B, C`) with zero fuel-economy or emissions (`CO2/CO/THC/NOx`) leakage, **RandomForest (200 trees)** reaches **`R2_trad = 0.9523` (`GPM RMSE = 0.2555`, `MAPE = 4.27%`)**, virtually tied with **Physics-Residual HistGBM** (**`R2_trad = 0.9520`, `GPM RMSE = 0.2564`, best implied `MPG RMSE = 2.27`**), beating direct `HistGBM` (`0.9470`), `RidgeCV` (`0.8434`), `Huber` (`0.8311`), and 4-variable Physics Linear (`0.5523`). Held-out 1D partial dependence confirms `road_load_hp_60` (`+0.986 GPM` P5 to P95) and rolling resistance `coef_a` (`+0.337 GPM`) drive fuel burn directly.
3. **Conformal Uncertainty Progression (Global Split -> Mondrian Split -> Adaptive CQR, Calibrated Strictly on `MY 2025`, Evaluated on Unseen `MY 2026-27`):**
   - **Global Split-Conformal (`RF 200`, `+/-0.2236 GPM`, width `0.4472`):** `82.92%` overall, exposing an **18.95 pp** heteroscedastic gap (`92.32%` `HWFE` vs `73.37%` `FTP_CITY`).
   - **Mondrian Split-Conformal (`FTP +/-0.3182`, `HWFET +/-0.1423`, mean width `0.4592`):** cuts the cycle gap to **2.97 pp** (`83.23%` vs `80.26%`, overall `81.74%`).
   - **Global & Mondrian CQR (Romano et al., 2019 NeurIPS, quantile HistGBM `0.05/0.95`):** Mondrian CQR collapses the city-vs-highway coverage gap to **0.09 pp** (`FTP_CITY 83.68%` vs `HWFE 83.77%`, overall `83.73%`, P90/P10 adaptive width ratio **`5.42x`**), isolating the remaining ~`6.3 pp` gap below nominal 90% as genuine `MY 2026-27` fleet distribution shift rather than heteroscedasticity.
4. **Official EPA MY 2020-2027 BEV Dyno & Well-to-Wheels Grid-Carbon Module (`1,216` verified clean EV dyno rows):**
   - Median BEV dyno consumption is **`126.5 MPGe` (`26.64 kWh/100mi`, IQR `23.62-29.59`)** vs median standard ICE **`30.20 MPG` (`353.1 gCO2/mi` WTW)** and high-efficiency Hybrid **`50.90 MPG` (`209.5 gCO2/mi` WTW)**.
   - **3-Variable Chronological BEV Physics Model (`MY 2020-24` -> `MY 2025-27`, `n = 310`):** reaches **`OOS R2 = 0.6183` (`RMSE = 29.87 Wh/mi`)**, quantifying `+18.88 Wh/mi` per `+1,000 lbs` ETW, `+11.34 Wh/mi` per `+1 HP` 60-mph road load, and `+17.70 Wh/mi` highway aerodynamic penalty.
   - **20F Cold-Weather Dyno Penalty (`10` matched MY/Make/Model pairs):** **`+56.3%` energy consumption (`-36.0%` range loss)** on official EPA 20F cold FTP vs 75F UDDS.
   - **Regional WTW Break-Even Thresholds:** BEVs beat median ICE on any grid cleaner than **`1,123.2 gCO2/kWh`** and beat 51-MPG Hybrids on any grid cleaner than **`666.4 gCO2/kWh`**. Across real grids (`UK NESO 63 -> 19.8 g/mi`, `ERCOT 232.7 -> 73.2 g/mi`, `CAISO 264.7 -> 83.2 g/mi`, `PJM 289.1 -> 90.9 g/mi`, `US eGRID Avg 370 -> 116.3 g/mi`), BEVs cut WTW emissions by **`67.1%-94.4%` vs ICE** and **`44.5%-90.5%` vs Hybrids**.
5. **WTI Crude-to-Pump Pass-Through and Rockets-and-Feathers Asymmetry (`1994-2026`, `1,702` weekly EIA/FRED obs):**
   - Symmetric 4-week distributed-lag HAC estimates **`+$0.202/gal` Regular Gas** (`R2 = 0.4072`) and **`+$0.216/gal` ULSD Diesel** (`R2 = 0.3730`) per `+$10/bbl` WTI shock (vs `$0.238/gal` physical crude ceiling), with a `P95` 52-week gas spike equal to **`+$480/yr`** household fuel-cost VaR at `15,000 mi/yr`.
   - Borenstein-Cameron-Gilbert (1997) asymmetric HAC Wald tests confirm strong immediate 2-week **rockets-and-feathers** speed asymmetry: Regular Gas jumps **`+$0.169/gal`** on positive shocks vs **`-$0.111/gal`** on drops (`diff = $0.059/gal`, **Wald `p = 0.0013`**), and ULSD Diesel jumps **`+$0.209/gal`** vs **`-$0.107/gal`** (`diff = $0.102/gal`, **Wald `p = 0.0002`**), before converging symmetrically by week 4 (Gas `p = 0.7453`, Diesel `p = 0.4452`).
6. **Historical 40-Year Check (`big_epa_cars.csv`, `37,023` ICE/Hybrid cars):** Trained `1984-2014` -> future `2015-2020`: `GPM R2 = 0.8300`, `MPG RMSE = 2.47`. Verified Welch ANOVA (`F = 67.40`, `p = 5.42e-34`, `omega2 = 0.4309`), premium-fuel confounding (`97.2%` Perf / `8.5%` Pickup / `0.0%` Van), and hybrid confounding (`+4.29 MPG`, `R2` `0.4351 -> 0.7270`).

---

## Official EPA MY 2020-2027 Dyno Benchmark (`MY 2020-24` -> `MY 2026-27`, `n = 2,716`)

| Model | GPM RMSE (gal/100mi) | GPM MAE | Trad `R2` | MAPE (%) | Implied MPG RMSE |
|---|---:|---:|---:|---:|---:|
| **RandomForest (200 trees)** | **0.2555** | **0.1406** | **0.9523** | **4.27%** | 2.40 |
| **Physics-Residual HistGBM** | 0.2564 | 0.1449 | 0.9520 | 4.36% | **2.27** |
| HistGBM (direct) | 0.2694 | 0.1516 | 0.9470 | 4.60% | 2.51 |
| RidgeCV (scaled) | 0.4628 | 0.3268 | 0.8434 | 11.85% | 8.28 |
| Huber (robust linear) | 0.4807 | 0.3099 | 0.8311 | 11.02% | 6.97 |
| Physics Road-Load Linear (4 vars) | 0.7826 | 0.6855 | 0.5523 | 22.61% | 8.67 |

---

## Artifacts and Reproducibility

* **Multi-Page Vector PDF Report:** `output/EPA_v3_Technical_Report.pdf`
* **Interactive Zero-Dependency Motomachi HTML Explorer:** `output/interactive_ev_explorer.html` (generated via `python build_interactive_ui.py`; live cold-weather `0F-95F`, grid carbon & fuel-cost breakeven simulator)
* **Key Figures:** `fig_epa_v3_temporal_oos.png`, `fig_epa_v3_conformal.png`, `fig_epa_v4_cqr_pdp_ev_wtw.png`, `fig_epa_v3_wti_passthrough.png`, `fig_epa_v2_benchmark.png`
* **Key Outputs:** `output/results_summary_v3.json` is the current v4 master ledger (`output/results_summary.json` is retained from `epa_v2.py`).
* **Data Sources (official public government feeds):** `epa.gov` `20tstcar` through `27-testcar` `.xlsx` (MY 2020-2027 ICE & Electricity tests), `fe_guide_2025.csv`, FRED/EIA `GASREGW`, `GASDESW`, `GASPRMW`, `DCOILWTICO`, UK NESO (CC BY 4.0) & US EIA-930 (Public Domain) grid carbon snapshots. (`data/big_epa_cars.csv` is `.gitignore`d.)
* **Run:**
  ```bash
  pip install -r requirements.txt pytest ruff
  ruff check .
  pytest -v
  python -u epa_v3.py
  ```

## Cross-Platform Unification, Provenance, and License
* **Cross-Platform Unification:** Extended in [`phys-quant-engine`](https://github.com/SamaySuratwala/phys-quant-engine) **Gen 5.2 Fusion B** (7-grid winter CDS ERA5 + live EIA retail + FRED `GASREGW` matrix): BEVs beat the `50.9 MPG` HEV benchmark on winter CO2 across **`7/7`** grids, while beating winter operating cost in **`1/7`** (`UK_NESO_Live` only).
* **Provenance & License:** Independently rebuilt and extended solo from a Spring 2026 UNC `STOR 320.002` Group 16 prompt (the original v1 course PDF listed Alexa Kislowski, Cooper Lair, Annabelle Lawson, Akshita Padala, and Samay Suratwala; AI coding tools assisted the v2/v3/v4 engineering rebuild). MIT License: see [LICENSE](LICENSE).
