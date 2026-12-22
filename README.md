# Austin Spatiotemporal Crime Analytics: Probabilistic Forecasting & Statistical Computing

Forecast weekly (Monday–Sunday) counts of **Theft, Burglary, Auto Theft, and Robbery** across **603 Austin Census Block Groups (CBGs)** using strictly prior `as_of` information.

> **Project Evolution:** Originally developed as a baseline coursework comparison of point-forecast models over 2020–2024 ([Foundational Report](reports/final_project_report.md)), this repository has been comprehensively upgraded through **Phases 7.5–13** into an end-to-end **spatiotemporal probabilistic forecasting and statistical computing study**—featuring custom double-precision numerical solvers with CUDA batching, heteroscedastic Negative Binomial (NB2) modeling, Gamma-Poisson Empirical Bayes nowcasting, Beta-Binomial reporting-delay likelihoods, an adaptive gated Spatiotemporal GNN, and a **pre-registered 2024–2026 out-of-time blind validation** ([Final Blind Validation Report](research_extension/phase13/final_blind_validation_report.md)).

---

## Executive Summary

### Data & Validation Scale
- **Source Corpus:** **2,689,561 (~2.69M)** Austin Police Department (APD) incident records spanning `2003-01-01` through `2026-11-28` (zero daily gaps), mapped to **603** fixed 2020 U.S. Census TIGER/Line CBGs (`Scenario A`).
- **Leakage-Free Backtesting Architecture:** Strict `occurred <= reported < forecast_origin` (`as_of`) feature reconstruction and **180-day reporting-maturity gating** (`Scenario A/180`) with quarterly expanding-window refits:
  - **Validation Era (`2017–2019`):** 12 quarters / 157 weeks / `94,671` CBG-week observations.
  - **Historical Bridge (`2020–2024H1`):** 234 contiguous weeks / `141,102` rows bridging the COVID/post-COVID transition without gaps.
  - **Pre-Registered Out-of-Time Blind Test (`2024-07-01` to `2026-05-25`):** **8 quarters / 100 weeks / `60,300` samples** (7 complete quarters `2024Q3–2026Q1` + 8-week fully mature `2026Q2`), frozen prior to unsealing (`preregistration_p13.json`) with **zero post-freeze tuning**.
- **Real-World Non-Stationary Regime Shift:** Weekly mean crime intensity fell **−11.3%** from `2017–2019` (`1.0383`) to `2024–2026` (`0.9210`, stepping down to `0.819–0.839` in `2026Q1–Q2`), while the observed zero rate rose **+3.46 pp** (`52.13% → 55.59%`). Despite this shift, model rankings transferred robustly across eras (NLL Spearman $\rho = +0.79$).
- **Automated Verification:** **230 / 230** tests pass (0 failed, 0 skipped) across **12 stages / 13 isolated test suites** (`research_extension/phase13/regress_p13.py`).

### Four Methodological Breakthroughs
1. **Custom Double-Precision Solvers & CUDA Batch Acceleration (Phases 8B & 10A)**
   - Built from-scratch `float64` Poisson IRLS/Newton solvers with PyTorch CUDA batching, achieving an **86.7× speedup over `statsmodels`** (at 100-fit batch scale) and executing **75,000 bootstrap calibration fits** with zero solver failures.
   - Built custom `float64` NB2 **Observed Newton-Raphson** and **Fisher Scoring (IRLS)** Profile MLE solvers with exact $\theta = \log\alpha$ derivatives and Poisson-boundary handling, matching `statsmodels.NegativeBinomial` within **$10^{-10}\text{–}10^{-15}$** while beating it in wall-clock runtime on 456k-row real panels.
2. **Dynamic Heteroscedastic NB2 (`XGBoost-E3` / `R2`, Phase 10B)**
   - Demonstrated that in-sample tree residuals systematically underestimate global overdispersion $\hat{\alpha}_q$ in 12/12 quarters (mean −6.65% on identical 52-week windows), motivating strict trailing 52-week OOF calibration.
   - Replaced unstable 32-feature linear dispersion (`R1`, prone to variance blowups under macro drift) with a compact 10-feature, 16-unit SiLU MLP dispersion head (`R2`), winning **8/8 blind quarters** in both NLL and Discrete RPS over `R0` and `R1` while maintaining the lowest RMSE (`1.1358`) and near-zero mean bias (`−0.0018`).
3. **Gamma-Poisson Empirical Bayes Nowcasting & Beta-Binomial Delay-Aware Likelihood (`F4` + `B5` / `R4`, Phases 11A–11B)**
   - Modeled stratified reporting-delay CDFs (`D1_strat`) and closed-form Gamma-Poisson EB nowcasting—resolving the Bayes-optimal $L_1$ vs. $L_2$ trade-off (posterior median vs. posterior mean)—and introduced 26-week immature-label training with closed-form **Beta-Binomial moment-matching** variance inflation ($\alpha_{\text{eff}} = \alpha + (1+\alpha)\rho(1-p)/p$; cross-checked against 32-point Golub-Welsch Gauss-Jacobi quadrature `B6` accurate to `5.15×10⁻¹³` max abs error on the 144-point benchmark grid).
   - Under the `2024–2026` downward drift, `R4` (`XGB F4 + B5`) reversed from neutral in `2017–2019` to significantly outperforming mature-only `R3` (**$\Delta\text{NLL} = -0.00202$**, 7/8 quarters) by mitigating 27-week maturity lag.
4. **Adaptive Gated ST-GNN (`G4` / `R5`, Phase 12) & Frozen-Weight Exact Probability Mixture (`R6`, Phase 13)**
   - Designed a pure-PyTorch Queen-graph ST-GNN combining GRU temporal encoding, Haversine distance and 52-week similarity attention, adaptive node gating, and an anti-drift NB2 dual head—significantly outperforming an equal-parameter temporal baseline (`G6`) and a spectrum-preserving rewired graph control (`G5`).
   - Combined `R2` and `R5` via an **exact 6-component NB2 probability mixture** ($P_{\text{mix}}(y) = w^* P_{R2}(y) + (1-w^*) P_{R5}(y)$, preserving the between-component variance term with no single-NB2 collapse) using validation-frozen weight $w^* = 0.505523$, achieving **#1 Mean NLL (`1.07217`) and #1 Discrete RPS (`0.46142`)** on the `2024–2026` blind test.

---

## 2024–2026 Independent Blind Test Scorecard

Exact metrics from [`research_extension/phase13/probabilistic_metrics_p13_blind.csv`](research_extension/phase13/probabilistic_metrics_p13_blind.csv) evaluated over **`2024-07-01` to `2026-05-25`** (**8 quarters / 100 weeks / `n = 60,300`**, observed mean $\bar{y} = 0.9210$, observed zero rate $= 55.59\%$):

| Model | Frozen Specification | Mean NLL ↓ | Discrete RPS ↓ | RMSE ↓ | MAE ↓ | Poisson Dev ↓ | Mean Bias ($\mu - y$) | Zero Bias | PIT KS ↓ | Right-Tail PIT | Cov90% | Hit@10% ↑ | Lift@10% ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`R6`** | **R2 + R5 Fixed Exact Mixture ($w^*=0.505523$)** | **1.07217** | **0.46142** | 1.1502 | 0.7378 | 1.0815 | +0.0102 | +0.0042 | 0.0081 | 0.883 | 97.56% | 39.79% | 3.933× |
| `R5` | ST-GNN G4 (3-seed exact mixture) | 1.07311 | 0.46281 | 1.1819 | 0.7390 | 1.0887 | +0.0223 | +0.0060 | 0.0085 | 0.878 | 97.58% | **39.80%** | **3.935×** |
| **`R2`** | **XGB-Dynamic NB E3 (3-seed exact mixture)** | 1.07318 | 0.46175 | **1.1358** | **0.7378** | 1.0831 | **−0.0018** | +0.0024 | 0.0078 | 0.903 | 97.44% | 39.68% | 3.923× |
| `R4` | XGB F4 + B5 (26w immature moment-matching) | 1.07447 | 0.46294 | 1.1558 | 0.7410 | **1.0814** | +0.0296 | −0.0114 | 0.0174 | 0.932 | 97.37% | 39.68% | 3.923× |
| `R1` | XGB-Linear NB (Phase 10B D) | 1.07553 | 0.46261 | **1.1358** | **0.7378** | 1.0831 | **−0.0018** | **+0.0020** | **0.0075** | 0.914 | 97.37% | 39.68% | 3.923× |
| `R0` | XGB-Poisson + Global NB (B0_Global) | 1.07614 | 0.46275 | **1.1358** | **0.7378** | 1.0831 | **−0.0018** | −0.0079 | 0.0116 | **0.962** | 97.28% | 39.68% | 3.923× |
| `R3` | XGB F4 + B0_NB2 (mature rows only) | 1.07649 | 0.46444 | 1.1608 | 0.7456 | 1.0865 | +0.0368 | −0.0162 | 0.0217 | 0.909 | 97.43% | 39.53% | 3.907× |
| `FourWeekMean` | Four-week Mean (Point Anchor) | — | — | 1.2885 | 0.7461 | 2.9414 | −0.1594 | — | — | — | — | 37.10% | 3.668× |

*Notes:* 3-seed single-model arithmetic means are `NLL = 1.07322 / RPS = 0.46176` for `R2` and `NLL = 1.07365 / RPS = 0.46317` for `R5`. Excluding the 8-week partial quarter `2026Q2` (leaving 7 complete quarters / 92 weeks / `n = 55,476`) preserves **100% identical** NLL and RPS model rankings (`R6` first in both).

**Key Pre-Registered Paired Contrasts (5,000 whole-week moving-block bootstrap draws across 4w / 13w / 26w blocks):**
- **`R2 vs R1` (Nonlinear vs. Linear Dispersion):** $\Delta\text{NLL} = -0.00235$, $\Delta\text{RPS} = -0.00087$ (95% CIs exclude 0 across all 3 block lengths; **8/8** quarters won in both NLL and RPS).
- **`R4 vs R3` (Delay-Aware B5 vs. Mature-Only NB2):** $\Delta\text{NLL} = -0.00202$, $\Delta\text{RPS} = -0.00150$ (NLL excludes 0 across all 3 block lengths; **7/8** quarters won in NLL; `R4` achieves best single-quarter NLL `1.0176` during the `2026Q2` drop).
- **`R5 vs R0` (ST-GNN Extrapolation):** $\Delta\text{NLL} = -0.00303$ (all 3 block lengths exclude 0; **8/8** quarters won; top hotspot `Hit@10% = 39.80%`), while retaining higher RMSE (`1.1819 vs 1.1358`) and neutral RPS (`+0.00006`).
- **`R6 vs R2 / R5` (Frozen Exact Mixture):** Beats `R2` in NLL ($\Delta\text{NLL} = -0.00101$, all 3 block lengths exclude 0, **8/8** quarters) and beats `R5` simultaneously in NLL ($\Delta = -0.00094$, 7/8), RPS ($\Delta = -0.00139$, **8/8**), RMSE (`−2.68%`), and Poisson Deviance (all 3 block lengths exclude 0).

![Cross-Era Scorecard and Pre-Registered Paired Bootstrap Forest Plot](research_extension/phase13/figures/fig1_cross_era_scorecard.png)

![Quarterly Regime Drift and Probabilistic Calibration Diagnostics (2024–2026 Blind Era)](research_extension/phase13/figures/fig2_blind_drift_and_calibration.png)

### Statistical Boundaries & Methodological Caveats
- **Frozen Weight Extrapolation (`R6`):** The mixture weight $w^* = 0.505523$ was estimated on `2017–2019` (`n = 94,671`). Historical `2017–2019` paired intervals for `R6` are in-sample references only; true out-of-sample generalization rests exclusively on its zero-refit extrapolation in `2024–2026`.
- **Finite-Block Bootstrap Resolution:** Over a 100-week blind horizon, `13w` and `26w` moving blocks correspond to only **~7.7** and **~3.8** effective independent blocks. All headline conclusions therefore require joint confirmation across `4w` (**25 blocks**), `13w`, `26w`, and quarter-by-quarter win rates ($\ge 7/8$, plus the 7-complete-quarter sensitivity check).
- **Predictive Value vs. Causal Proof:** The advantage of the real geographic graph (`G4 vs G5` in Phase 12) and the cross-era stability of `R5` attention parameters establish the **statistical predictive value** of neighborhood adjacency—not causal proof of spatial crime contagion or diffusion. Likewise, degree-0 isolated CBGs maintaining adaptive gate $g \equiv 1.0$ is a deterministic `has_nbr` fallback correctness property rather than empirically learned behavior.
- **Measurement Scope:** Targets reflect *reported* crime subject to reporting behavior, record revisions, and CBG assignment; results cover one municipality and evaluation protocol ([Limitations & Future Work](reports/09_limitations_and_future_work.md)).

---

## Research Evolution (Phases 7.5–13) & Foundational Study

| Phase | Core Research Focus | Key Technical & Empirical Milestone | Report |
| :--- | :--- | :--- | :--- |
| **Phases 1–6** | Foundational point-forecast benchmark & R EDA | 2020–2024 cohort (125,424 forecasts), TreeSHAP, feature ablation, spatial/delay R diagnostics | [Final Project Report](reports/final_project_report.md) |
| **Phase 7.5 / 8A** | Leakage audit & quarterly expanding backtest | Strict `as_of` clock, 180-day maturity gate (`Scenario A/180`), 12-quarter `2017–2019` protocol | [Project Audit](research_extension/project_audit.md) · [Backtesting Report](research_extension/phase8a/backtesting_report.md) |
| **Phase 8B–8D** | Statistical, spatial & training diagnostics | Overdispersion & zero-gap audit, CUDA batch IRLS (**86.7× vs. `statsmodels`**, 75k fits), Moran's $I$, loss/early-stopping mismatch | [8B](research_extension/phase8b/statistical_diagnostics.md) · [8C](research_extension/phase8c/spatiotemporal_diagnostics.md) · [8D](research_extension/phase8d/loss_es_mismatch_report.md) |
| **Phase 9** | Spatial lags (`S1`) & city macro momentum (`M1`) | Established 75-feature `F0 = S0+S1+M1` tabular backbone (`XGB-Pois` RMSE `1.3948` val / `1.1358` blind) | [Spatial Features Report](research_extension/phase9/spatial_features_report.md) |
| **Phase 10A** | Custom `float64` NB2 MLE & probabilistic scoring | Observed Newton vs. Fisher Scoring (`10⁻¹⁰`–`10⁻¹⁵` parity with `statsmodels`), OOF 52w `R0` (`NLL −0.0172`) | [NB MLE & Baselines Report](research_extension/phase10a/nb_mle_and_baselines_report.md) |
| **Phase 10B** | Heteroscedastic dynamic NB2 (`E3` / `R2`) | Compact 10-feature MLP dispersion head eliminates macro-drift variance blowups; best single model | [Dynamic NB Report](research_extension/phase10b/dynamic_nb_report.md) |
| **Phase 11A–11B** | Reporting delay, EB nowcasting & Beta-NB2 likelihood | `D1_strat`, Gamma-Poisson EB (`F4`), $L_1$ median closure, 32-pt Gauss-Jacobi (`B6`) vs. closed-form `B5` (`R4`) | [11A](research_extension/phase11a/reporting_delay_nowcasting.md) · [11B](research_extension/phase11b/delay_aware_likelihood_report.md) |
| **Phase 12** | Adaptive gated ST-GNN (`G4` / `R5`) | Queen-graph GRU + dist/sim attention + adaptive gate; beats `G0`, `G5` (rewired), `G6` (iso-param) | [Adaptive ST-GNN Report](research_extension/phase12/adaptive_stgnn_report.md) |
| **Phase 13** | Pre-registered 2024–2026 blind test & exact mixture | Frozen $w^*=0.505523$ 6-component mixture `R6` wins NLL (`1.07217`) & RPS (`0.46142`) on 60,300 blind rows | [Final Blind Validation Report](research_extension/phase13/final_blind_validation_report.md) |

![End-to-End Project Evolution (Phase 7.5–13) and Cross-Era Rank Transfer](research_extension/phase13/figures/fig3_project_evolution_p75_to_p13.png)

<details>
<summary><strong>Foundational Baseline Study (Phases 1–6) &amp; R Exploratory Module</strong></summary>

- **Original Cohort (`2020-07-06` to `2024-06-24`, 603 CBGs × 208 weeks = 125,424 forecasts):** Compared historical anchors (Zero, Last Week, Four-Week Mean, Seasonal Naive), regularized Poisson GLM, Random Forest, XGBoost, Tabular MLP, and Causal 1D CNN. XGBoost achieved the lowest RMSE (`1.2925`) and Poisson deviance (`1.1641`), reducing MAE by `2.4%` (`0.8134` vs. `0.8331` four-week mean), while MLP–MSE recorded `0.8113` MAE (paired difference `−0.00212`, 95% CI `[−0.00622, +0.00179]`). See [`results/metrics/final_model_comparison.csv`](results/metrics/final_model_comparison.csv) and [`reports/final_project_report.md`](reports/final_project_report.md).
- **R Exploratory & Spatial Visualization Module:** Complements the Python pipeline with reporting-delay ECDFs, occurrence hour/weekday heatmaps, and CBG choropleths via `Rscript --vanilla r/run_all.R`. See [`r/README.md`](r/README.md) and [`reports/r_visualization_appendix.md`](reports/r_visualization_appendix.md).

</details>

---

## Data Provenance & Acquisition

- **Austin Police Department Crime Reports:** Full unfiltered CSV export from the [City of Austin Crime Reports Portal](https://data.austintexas.gov/Public-Safety/Crime-Reports/fdj4-gpfu) ([Data.gov entry](https://catalog.data.gov/dataset/crime-reports)). Place the archived extract in the repository root as `Crime_Reports_20261203.csv` (`2,689,561` rows × 19 columns; SHA-256 documented in [`data/README.md`](data/README.md)). A newer portal export can be used for replication but will differ in exact incident counts due to APD record revisions.
- **U.S. Census TIGER/Line Geography:** Place the four zipped 2010/2020 Texas Block Group and Place archives (`tl_2020_48_bg.zip`, `tl_2020_48_place.zip`, `tl_2010_48_bg10.zip`, `tl_2010_48_place10.zip`) in `data/geography/` (leave zipped; exact URLs and SHA-256 checksums in [`data/README.md`](data/README.md)).
- **Excluded Large Artifacts (`.gitignore`):** Raw APD CSVs, Census ZIPs/shapefiles, row-level `.parquet` panels, `.npz`/`.npy` caches, `.ubj` boosted trees, and `.pt`/`.pth` checkpoints are excluded from Git tracking. All summary CSVs, publication figures, frozen JSON configs, code, and Markdown reports are included directly in this repository.

---

## Repository Structure

```text
Austin-Crime-Analytics-release/
├── data/                         # Data provenance, URLs, and SHA-256 checksums (data/README.md)
├── scripts/                      # Foundational audit, panel, modeling, inference & figure pipeline (Phases 1–6)
├── models/                       # Frozen traditional-model hyperparameter configs (JSON)
├── r/                            # R exploratory analysis & spatial choropleth module
├── results/                      # Foundational aggregate metrics, bootstrap CIs & figures
├── reports/                      # Foundational research, reproduction & limitations reports
├── tests/                        # Read-only foundational release verification checks
└── research_extension/           # Full probabilistic & statistical computing study (Phases 7.5–13)
    ├── project_audit.md          # Phase 7.5 audit & leakage tests (test_time.py, test_deep.py)
    ├── phase8a/                  # 12-quarter expanding-window backtest & block-bootstrap indices
    ├── phase8b/                  # Overdispersion diagnostics & custom CUDA batch IRLS/Newton solver
    ├── phase8c/                  # Global/local Moran's I, temporal ACF & hotspot concentration
    ├── phase8d/                  # Loss vs. early-stopping mismatch factorial experiment
    ├── phase9/                   # Distance-decay spatial lags (S1) & city macro momentum (M1)
    ├── phase10a/                 # Custom float64 NB2 Profile MLE solver & unified prob_metrics engine
    ├── phase10b/                 # Dynamic heteroscedastic NB2 (Linear D / MLP E3) & drift audit
    ├── phase11a/                 # Stratified reporting-delay CDFs & Gamma-Poisson EB nowcasting
    ├── phase11b/                 # Beta-Binomial moment-matching (B5) & 32-pt Gauss-Jacobi (B6)
    ├── phase12/                  # Adaptive gated ST-GNN (G0–G6, G4-Unc/Resid/Plus/B5)
    └── phase13/                  # Pre-registered 2024–2026 blind test, R6 exact mixture & final figures
        ├── preregistration_p13.json
        ├── probabilistic_metrics_p13_blind.csv
        ├── final_blind_validation_report.md
        ├── run_p13.py            # --freeze (Phase 13A) and --unseal [--resume] (Phase 13B)
        ├── regress_p13.py        # 12-stage / 13-suite isolated automated regression runner
        └── figures/              # Final 300 DPI publication figures (fig1–fig3)
```

---

## Installation & Reproduction

### 1. Environment Setup (Python `3.13.9`)
Create the Conda environment from [`environment.yml`](environment.yml) (or install pinned packages from [`requirements.txt`](requirements.txt) in a virtual environment; GPU acceleration uses PyTorch CUDA 12.8+):

```bash
conda env create -f environment.yml
conda activate austin-crime-prediction
```

### 2. Run Automated Regression & Verification Suites
- **Foundational read-only release checks** (works on a clean public checkout without raw data; local-artifact checks skip automatically if raw inputs are absent):
  ```bash
  python -B -m unittest discover -s tests -v
  ```
- **Full 12-stage, 13-suite isolated research regression (`230 / 230` passed, 0 failed, 0 skipped)** (requires raw `Crime_Reports_20261203.csv` + Census ZIPs and rebuilt local artifacts; enforces dual-date `< 2024-07-01` holdout quarantine for historical stages `7.5–12` and isolates CSV outputs to `research_extension/phase13/regression/`):
  ```bash
  python -B research_extension/phase13/regress_p13.py
  ```

### 3. Reproducing Phase 13 Blind Validation & Figures
After placing `Crime_Reports_20261203.csv` and Census ZIPs per [`data/README.md`](data/README.md) and building the foundational processed panel ([`reports/reproduction.md`](reports/reproduction.md)):

```bash
# Phase 13A: Audit metadata, freeze R6 weight w* on 2017–2019 validation, write preregistration_p13.json
python -B research_extension/phase13/run_p13.py --freeze

# Phase 13B: Execute frozen R0–R6 + FourWeekMean on 2024-07-01..2026-05-25 blind window
python -B research_extension/phase13/run_p13.py --unseal --resume

# Regenerate the three 300 DPI Phase 13 figures
python -B research_extension/phase13/plots_p13.py
```
