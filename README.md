# EPA Fuel Economy & Energy Physics Engine v3

**Official EPA MY 2020–2027 Federal Dynamometer ML, Physics-Residual Gradient Boosting, Split-Conformal Calibration, WTI Crude-to-Pump Pass-Through (`1994–2026`), and Forensic Audit of v1**

* **Author (Solo v2/v3 Engineering Rebuild):** Samay Suratwala *(assisted by Antigravity)*
* **Origin Note:** Independently rebuilt and vastly extended from scratch from a Spring 2026 UNC `STOR 320.002` Group 16 course prompt (original v1 course PDF included Alexa Kislowski, Cooper Lair [RQ2], Annabelle Lawson [RQ1], Akshita Padala, and Samay Suratwala).

---

## Executive Verdict (Brutal Scientific Honesty)

1. **v1 Fuel-Cost Target Was 99.88% Tautological:** Exact `Decimal` Banker's Rounding `round_half_even_50(15000 * p_fuel / comb_fe)` reproduces **`867 / 868`** rows of the 2025 EPA Guide (`RMSE = $8.49`, `MAE = $0.29`, `R² = 0.999883`; sole outlier: `Lotus Emira`).
2. **Official EPA `MY 2020–2027` Federal Dyno Benchmark (`14,379` tests; train `MY 2020–24`, cal `MY 2025`, future test `MY 2026–27`, `n = 2,716`):** Using mechanical road-load power (`P_60 = (A + 60B + 3600C) * 60 / 375 HP` from official EPA coastdown coefficients `A, B, C`) with zero fuel-economy or emissions (`CO₂/CO/THC/NOx`) leakage, **`RandomForest (200 trees)`** hits **`R²_trad = 0.9523` (`GPM RMSE = 0.2555`, `MAPE = 4.27%`)**, virtually tied with **`Physics-Residual HistGBM`** (**`R²_trad = 0.9520`, `GPM RMSE = 0.2564`, best implied `MPG RMSE = 2.27`**) — beating direct `HistGBM` (`0.9470`), `RidgeCV` (`0.8434`), `Huber` (`0.8311`), and pure 4-variable Physics Linear (`0.5523`).
3. **Heteroscedastic Conformal Calibration & Mondrian Solution:** Global Split-Conformal 90% PI calibrated strictly on `MY 2025` (`n = 1,648`, half-width `±0.2236 GPM` on `RF 200`) achieves **`82.9%`** marginal coverage on unseen `MY 2026–27`, exposing **sharp cycle heteroscedasticity** (`92.3%` highway `HWFE` vs `73.4%` city `FTP_CITY`, **`18.95 pp` gap**). Adding **Mondrian cycle-conditional conformal PIs** (`FTP ±0.3182 GPM` → **`83.2%`**, `HWFET ±0.1423 GPM` → **`80.3%`**) collapses the cycle gap from **`18.95 pp → 2.97 pp`**, honestly exposing true **MY 2026–27 distribution shift** (~`82%` vs nominal `90%`).
4. **Energy-Desk WTI Pass-Through (`1994–2026`, weekly EIA/FRED):** Distributed-lag HAC regression estimates **`+$0.202/gal` Regular Gas** (`R² = 0.4072`) and **`+$0.216/gal` ULSD Diesel** (`R² = 0.3730`) within 4 weeks per **`+$10/bbl` WTI crude shock** (vs `$0.238/gal` physical crude ceiling). A `P95` 52-week retail gasoline spike equals **`+$480/yr` household fuel-cost VaR** across the `MY 2026–2027` fleet at `15,000 mi/yr`.
5. **Historical 40-Year Check (`big_epa_cars.csv`, `37,023` ICE/Hybrid cars):** Trained `1984–2014` → future `2015–2020`: **`GPM R² = 0.8300`**, **`MPG RMSE = 2.47`**. Also verified Welch ANOVA (`F = 67.40`, `p = 5.42e-34`, `ω² = 0.4309`), Premium-fuel confounding (`97.2%` Perf / `8.5%` Pickup / `0.0%` Van), and hybrid confounding (`+4.29 MPG`, `R²` `0.4351 → 0.7270`).

---

## Official EPA `MY 2020–2027` Dyno Benchmark (`MY 2020–24` → `MY 2026–27`, `n = 2,716`)

| Model | GPM RMSE (gal/100mi) | GPM MAE | Trad `R²` | MAPE (%) | Implied MPG RMSE |
|---|---:|---:|---:|---:|---:|
| **RandomForest (`200` trees)** | **`0.2555`** | **`0.1406`** | **`0.9523`** | **`4.27%`** | `2.40` |
| **Physics-Residual HistGBM** | `0.2564` | `0.1449` | `0.9520` | `4.36%` | **`2.27`** |
| HistGBM (direct) | `0.2694` | `0.1516` | `0.9470` | `4.60%` | `2.51` |
| RidgeCV (scaled) | `0.4628` | `0.3268` | `0.8434` | `11.85%` | `8.28` |
| Huber (robust linear) | `0.4807` | `0.3099` | `0.8311` | `11.02%` | `6.97` |
| Physics Road-Load Linear (4 vars) | `0.7826` | `0.6855` | `0.5523` | `22.61%` | `8.67` |

---

## Artifacts & Reproducibility

* **Multi-Page Vector PDF Report:** `output/EPA_v3_Technical_Report.pdf`
* **Key Figures:** `fig_epa_v3_temporal_oos.png`, `fig_epa_v3_conformal.png`, `fig_epa_v3_wti_passthrough.png`, `fig_epa_v2_benchmark.png`
* **Data Sources (all official public gov):** `epa.gov` `20tstcar`–`27-testcar` `.xlsx` (MY 2020–2027), `fe_guide_2025.csv`, FRED/EIA `GASREGW`, `GASDESW`, `GASPRMW`, `DCOILWTICO`. (`data/big_epa_cars.csv` is `.gitignore`d.)
* **Run:**
  ```bash
  pip install -r requirements.txt pytest ruff
  ruff check .
  pytest -v
  python -u epa_v3.py
  ```

**License:** MIT — see [LICENSE](LICENSE).
