# EPA Fuel Economy and Energy Physics Engine v3

Official EPA MY 2020-2027 Federal Dynamometer ML, Physics-Residual Gradient Boosting, Mondrian Split-Conformal Calibration, Asymmetric WTI Crude-to-Pump Pass-Through (`1994-2026`), and Forensic Audit of v1.

**Author:** Samay Suratwala

---

## Core Empirical Findings

1. **v1 Fuel-Cost Target Was 99.88% Tautological:** Exact `Decimal` Banker's Rounding `round_half_even_50(15000 * p_fuel / comb_fe)` reproduces **867 / 868** rows of the 2025 EPA Guide (`RMSE = $8.49`, `MAE = $0.29`, `R2 = 0.999883`; sole outlier: Lotus Emira).
2. **Official EPA MY 2020-2027 Federal Dyno Benchmark (`14,379` tests; train `MY 2020-24`, cal `MY 2025`, future test `MY 2026-27`, `n = 2,716`):** Using mechanical road-load power (`P_60 = (A + 60B + 3600C) * 60 / 375 HP` from official EPA coastdown coefficients `A, B, C`) with zero fuel-economy or emissions (`CO2/CO/THC/NOx`) leakage, **RandomForest (200 trees)** reaches **`R2_trad = 0.9523` (`GPM RMSE = 0.2555`, `MAPE = 4.27%`)**, virtually tied with **Physics-Residual HistGBM** (**`R2_trad = 0.9520`, `GPM RMSE = 0.2564`, best implied `MPG RMSE = 2.27`**), beating direct `HistGBM` (`0.9470`), `RidgeCV` (`0.8434`), `Huber` (`0.8311`), and 4-variable Physics Linear (`0.5523`).
3. **Heteroscedastic Conformal Calibration and Mondrian Fix:** Global Split-Conformal 90% PI calibrated strictly on `MY 2025` (`n = 1,648`, half-width `+/-0.2236 GPM` on `RF 200`) gets **82.9%** marginal coverage on unseen `MY 2026-27`, exposing sharp cycle heteroscedasticity (`92.3%` highway `HWFE` vs `73.4%` city `FTP_CITY`, a **18.95 pp gap**). Mondrian cycle-conditional conformal PIs (`FTP +/-0.3182 GPM` -> `83.2%`, `HWFET +/-0.1423 GPM` -> `80.3%`) cut that gap from **18.95 pp to 2.97 pp**, isolating genuine MY 2026-27 distribution shift (~`82%` vs nominal `90%`).
4. **WTI Crude-to-Pump Pass-Through and Rockets-and-Feathers Asymmetry (`1994-2026`, `1,702` weekly EIA/FRED obs):**
   - Symmetric 4-week distributed-lag HAC estimates **`+$0.202/gal` Regular Gas** (`R2 = 0.4072`) and **`+$0.216/gal` ULSD Diesel** (`R2 = 0.3730`) per `+$10/bbl` WTI shock (vs `$0.238/gal` physical crude ceiling), with a `P95` 52-week gas spike equal to **`+$480/yr`** household fuel-cost VaR at `15,000 mi/yr`.
   - Borenstein-Cameron-Gilbert (1997) asymmetric HAC Wald tests confirm strong immediate 2-week **rockets-and-feathers** speed asymmetry: Regular Gas jumps **`+$0.169/gal`** on positive shocks vs **`-$0.111/gal`** on drops (`diff = $0.059/gal`, **Wald `p = 0.0013`**), and ULSD Diesel jumps **`+$0.209/gal`** vs **`-$0.107/gal`** (`diff = $0.102/gal`, **Wald `p = 0.0002`**), before converging symmetrically by week 4 (Gas `p = 0.7453`, Diesel `p = 0.4452`).
5. **Historical 40-Year Check (`big_epa_cars.csv`, `37,023` ICE/Hybrid cars):** Trained `1984-2014` -> future `2015-2020`: `GPM R2 = 0.8300`, `MPG RMSE = 2.47`. Verified Welch ANOVA (`F = 67.40`, `p = 5.42e-34`, `omega2 = 0.4309`), premium-fuel confounding (`97.2%` Perf / `8.5%` Pickup / `0.0%` Van), and hybrid confounding (`+4.29 MPG`, `R2` `0.4351 -> 0.7270`).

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
* **Key Figures:** `fig_epa_v3_temporal_oos.png`, `fig_epa_v3_conformal.png`, `fig_epa_v3_wti_passthrough.png`, `fig_epa_v2_benchmark.png`
* **Data Sources (official public government feeds):** `epa.gov` `20tstcar` through `27-testcar` `.xlsx` (MY 2020-2027), `fe_guide_2025.csv`, FRED/EIA `GASREGW`, `GASDESW`, `GASPRMW`, `DCOILWTICO`. (`data/big_epa_cars.csv` is `.gitignore`d.)
* **Run:**
  ```bash
  pip install -r requirements.txt pytest ruff
  ruff check .
  pytest -v
  python -u epa_v3.py
  ```

## Provenance and License
Independently rebuilt and extended solo from a Spring 2026 UNC `STOR 320.002` Group 16 prompt (the original v1 course PDF listed Alexa Kislowski, Cooper Lair, Annabelle Lawson, Akshita Padala, and Samay Suratwala; AI coding tools assisted the v2/v3 engineering rebuild). MIT License: see [LICENSE](LICENSE).
