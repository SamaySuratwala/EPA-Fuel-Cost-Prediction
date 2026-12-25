# EPA Fuel Economy & Energy Efficiency Engine v2

**Non-Tautological Physical Fuel-Consumption Modeling, Multi-Year Temporal Validation (`1984–2020`), and Forensic Audit of v1**

* **v2 Solo Engineering Rebuild:** Samay Suratwala (assisted by Antigravity)
* **Original Course Team (UNC STOR 320.002, Spring 2026, Group 16):** Alexa Kislowski, Cooper Lair, Annabelle Lawson, Akshita Padala, and Samay Suratwala *(Original Final Paper RQ1 by Annabelle Lawson; RQ2 by Cooper Lair; slide deck by Samay Suratwala.)*

---

## Executive Verdict: Why v2 Exists

Our forensic audit proved that the v1 project's headline ML target (`annual_fuel_cost` given `comb_fe` as a predictor) was **99.88% deterministically recoverable with zero machine learning**:

$$\text{annual\_fuel\_cost} = \operatorname{round\_half\_even}_{50}\!\left(\frac{15000 \times p_{\text{fuel}}}{\text{comb\_fe}}\right)$$

Using exact rational `Decimal` arithmetic (`ROUND_HALF_EVEN`) and the **CSV-verified** 2025 EPA fuel prices (`$3.50` Regular, `$4.00` Mid-Grade, `$4.10` Diesel, `$4.25` Premium), this 1-line identity matches **`867 / 868` (`99.88%`)** vehicles exactly with **`RMSE = $8.49`**, **`MAE = $0.29`**, and **`R² = 0.999883`** (the sole discrepancy is `Lotus Emira`, listed `$2,500` vs formula `$2,750`). Even `1 / comb_fe` alone achieves `R² = 0.8991`.

**v2 fixes the scientific framing completely** by banning every fuel-economy/cost/GHG target derivative from `X` and predicting **physical fuel intensity (`GPM = 100 / comb_fe`, gallons per 100 miles)** strictly from pre-test vehicle engineering attributes, with zero carline leakage across splits and folds, plus **multi-year future OOS validation (`1984–2014` → `2015–2020`, `37,023` vehicles)**.

---

## Verified v2 Results

### 1. Non-Tautological 2025 GPM Benchmark (`865` unique rows; `602` train / `263` test; `0` carline overlap)
Banned leakage columns: `city_fe`, `hwy_fe`, `comb_fe`, `*_unadj_fe`, `annual_fuel_cost`, `ghg_rating`, `gpm_100`.

| Model | GPM RMSE (gal/100mi) | GPM MAE | Traditional `R²` | `cor²` | MAPE (%) | Implied MPG RMSE |
|---|---:|---:|---:|---:|---:|---:|
| **HistGBM (GroupKFold tuned)** | **`0.3254`** | **`0.2322`** | **`0.9182`** | `0.9187` | **`4.95%`** | **`1.48`** |
| RandomForest (GroupKFold tuned) | `0.3345` | `0.2415` | `0.9136` | `0.9136` | `5.29%` | `1.65` |
| OLS (`drop="first"`) | `0.4216` | `0.3195` | `0.8627` | `0.8633` | `7.06%` | `2.31` |
| RidgeCV (scaled) | `0.4243` | `0.3206` | `0.8609` | `0.8613` | `7.08%` | `2.30` |
| Huber (robust linear) | `0.4263` | `0.3081` | `0.8596` | `0.8620` | `6.71%` | `2.25` |
| BayesianRidge (empirical Bayes) | `0.4356` | `0.3286` | **`0.8534`**\* | `0.8538` | `7.23%` | `2.32` |

*\*In v1, unscaled `prior_intercept = normal(0, 50)` collapsed `rsq_trad` to `≈ -5.28` while `yardstick::rsq()` (`cor²`) masked the failure as `0.7866`.*

**Top Held-Out Test Permutation Drivers (`HistGBM`):** `engine_displacement` (`+0.782` GPM RMSE), `is_turbo_super` (`+0.312`), `num_of_cylinders` (`+0.142`), `hybrid_flag` (`+0.117`), `mfr_name` (`+0.100`), `fuel_grade` (`+0.095`).

### 2. Multi-Year Temporal Out-of-Sample (`big_epa_cars.csv`, `1984–2020`, `37,023` ICE/Hybrid rows)
* **Train:** `1984–2014` (`n = 30,168`) → **Strictly Future Test:** `2015–2020` (`n = 6,855`)
* **Results:** **`GPM RMSE = 0.4406`**, **`GPM R² = 0.8300`**, **`MAPE = 7.94%`**, **Implied `MPG RMSE = 2.47`**

### 3. Fuel-Cost Scenario Matrix (`15,000 mi/yr`, downstream from held-out `GPM` predictions)

| Fuel Price (`$/gal`) | Mean True Annual Cost | Predicted RMSE | Predicted MAE | MAPE |
|---:|---:|---:|---:|---:|
| `$2.50` | `$1,717` | `$122.01` | `$87.08` | `4.95%` |
| `$3.50` | `$2,403` | `$170.81` | `$121.91` | `4.95%` |
| `$4.25` | `$2,918` | `$207.42` | `$148.03` | `4.95%` |
| `$5.00` | `$3,433` | `$244.02` | `$174.15` | `4.95%` |
| `$6.00` | `$4,120` | `$292.82` | `$208.98` | `4.95%` |

### 4. Confounding & Heteroscedasticity-Robust Transmission Inference
* **Why v1's "Pickups/Vans cost less holding MPG constant" claim was backwards:** `Performance/Small` cars require **`97.2%` Premium** fuel, `AWD` = **`67.7%`**, `Passenger Car` = **`67.2%`**, vs `Pickup Truck` = **`8.5%`**, `Part-time 4WD` = **`2.0%`**, and `Van/Minivan` = **`0.0%`**.
* **Welch's ANOVA (replacing equal-variance ANOVA after Levene `p = 1.89e-14`):** `F = 67.40 (df = 6.0, 106.38)`, `p = 5.42e-34`, Kruskal-Wallis `H = 302.12 (p = 2.87e-62)`, `η² = 0.4351`, `ω² = 0.4309`, `15 / 21` Holm-Bonferroni pairwise differences significant at `p < 0.05`.
* **Hybrid Confounding:** `Automated Manual` (`69.2%` hybrid) and `CVT` (`46.0%` hybrid) vs `Manual` (`0.0%` hybrid). Controlling for `hybrid_flag`, `engine_displacement`, and `carline_class_desc` lifts HC3 OLS `R²` from `0.4351` → **`0.7270`** (`+4.29 MPG` hybrid coefficient).

---

## Reproducibility

```bash
pip install -r requirements.txt pytest ruff
ruff check .
pytest -v
python -u epa_v2.py
```

*`data/big_epa_cars.csv` (16.3 MB TidyTuesday EPA 1984–2020 mirror) is `.gitignore`d to keep the repo lean; `epa_v2.py` runs multi-year temporal OOS automatically when present.*
