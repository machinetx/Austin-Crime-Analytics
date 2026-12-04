# Weekly Spatiotemporal Forecasting of Selected Crime Categories in Austin

## Abstract

This study forecasts weekly reported incident counts for four selected crime categories: Theft, Burglary, Auto Theft and Robbery. Forecasts are made at the Census Block Group (CBG) level in Austin. An archived Austin Police Department extract contains 2,689,561 incident rows. The study selects occurrences from January 2003 through June 2024, validates 2020 Census geography, reconstructs predictors using reporting dates and gates training labels by a 180-day maturity policy. An expanding quarterly design compares historical baselines, Poisson regression, Random Forest, XGBoost, a multilayer perceptron and a temporal 1D CNN. The common primary test contains 125,424 CBG-weeks. MLP–MSE reaches MAE 0.8113 and XGBoost reaches MAE 0.8134, RMSE 1.2925 and Poisson deviance 1.1641. The paired 95% block-bootstrap interval for their MAE difference includes zero. Longer historical windows improve performance in frozen-setting XGBoost experiments.

## 1. Introduction

Weekly forecasts can describe the near-term distribution of reported incidents and help evaluate the stability of crime patterns across a city. Census Block Groups offer a consistent spatial unit for comparing local histories. Weekly aggregation balances the operational forecast horizon against the sparsity of daily local counts. The target is the combined count of the four specified labels during the week starting at the Monday forecast origin.

The research asks whether trained models improve on historical benchmarks, whether deep learning outperforms XGBoost on the same observations, which feature groups contribute materially, and how findings change under alternative geographic and label maturity rules.

![Research pipeline](../results/figures/figure_01_research_pipeline.png)

## 2. Data and preprocessing

The source is the City of Austin Crime Reports table, attributed to the Austin Police Department. The full extract has 2,689,561 rows. The study period contains 2,480,138 rows, of which 855,075 have one of the four exact labels. The filename suffix suggests a December 2026 extraction, while occurrence dates define the historical study period. [City of Austin Crime Reports](https://data.austintexas.gov/Public-Safety/Crime-Reports/fdj4-gpfu) · [Data acquisition and checksums](../data/README.md)

Prefixing the raw 10-digit identifier with Texas state code 48 matches all 884 distinct nonblank extract IDs to official 2020 Texas block groups. The comparable 2010 reference matches 292. The study has 15,080 target rows with missing CBG identifiers and zero unmatched nonblank IDs under the 2020 join. Scenario A includes 603 CBGs whose representative points lie inside the Austin place boundary. Scenario B includes 692 CBGs whose polygons intersect the boundary by positive area. These filters retain 816,244 and 839,653 target rows, respectively, before the model history and maturity filters. [TIGER/Line Texas block group metadata](https://catalog.data.gov/dataset/tiger-line-shapefile-2020-state-texas-block-groups) · [Geographic and reporting audit](02_preprocessing_decisions.md)

### Weekly coverage, zero counts and exclusions

Weekly keys combine a string GEOID with the Monday start date in America/Chicago. The occurrence panel crosses the union of geographically eligible CBGs with the 1,122 weeks that overlap the study period. A CBG enters Scenario A when its representative point lies strictly inside the Austin place polygon. Scenario B requires positive-area polygon overlap, so a boundary touch alone does not qualify. Both rules use repaired 2020 Census polygons projected to EPSG:3083. Candidate selection is independent of observed crime counts.

The occurrence-panel coverage flag passes only when **every in-study day** in the week has at least one parsed Occurred Date and at least one parsed Report Date in the full imported extract. These are separate daily counts across all source rows, before target-category or geographic filtering. They can come from different records. The same weekly flag applies to every eligible CBG. For the opening week of December 30, 2002 through January 5, 2003, the coverage check considers January 1–5 only.

For a geographically eligible CBG-week that passes coverage, an absent category count is stored as zero. The combined count is zero if all four categories lack qualifying incidents. If coverage fails, the occurrence panel retains the row and any observed positive counts, while zero entries are set to missing. A CBG outside a scenario's geography is outside that scenario's sample. Incidents missing a valid CBG assignment do not create a panel row.

The label and feature stages apply additional eligibility rules. A target label requires a complete seven-day week, a passing occurrence-panel coverage flag and a maturity cutoff within the observed follow-up period. Phase 3 ends follow-up the day before the first gap in daily Report Date activity from the study start, capped at the earlier of the last observed Report Date and Occurred Date. The archived follow-up ends November 28, 2026. For eligible rows the label is zero if no qualifying reports arrived by the maturity cutoff. Other labels are missing. As-of historical features use a separate check requiring report activity on each day of a complete prior week. This check avoids using later occurrence backfills to establish past coverage. The common modeling sample excludes the opening partial week and rows lacking required lag or rolling history.

| Scenario | Eligible CBGs | Occurrence-panel CBG-weeks | Zero-count complete CBG-weeks | CBG-weeks failing coverage | Partial-week rows excluded | Complete rows excluded for insufficient history | Common modeling rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 603 | 676,566 | 319,488 | 0 | 603 | 31,356 | 644,607 |
| B | 692 | 776,424 | 405,107 | 0 | 692 | 35,984 | 739,748 |

All 1,122 weeks passed the occurrence coverage proxy. The proxy detects gaps in citywide source activity, but it cannot establish continuous reporting in each CBG or crime category. Local outages, missing CBG assignments and delayed or unreported incidents can remain even when the proxy passes. A recorded zero describes the eligible records observed under these rules. [Geographic and panel counts](../results/eda/geographic_rule_comparison.csv) · [Weekly panel construction](03_weekly_panel_report.md) · [Modeling exclusions](04_modeling_data_validation.md)

Reporting delay creates a gap between an incident's occurrence and its potential use in a forecast. In the delay audit, 98.76% of usable nonnegative target delays fell within 90 days. The primary label counts incidents reported through Sunday plus 180 days and becomes trainable at the following local midnight. The 365-day sensitivity measures the effects of longer follow-up and fewer mature training weeks. [Weekly panel and label maturity](03_weekly_panel_report.md)

![Annual target count distribution, with 2024 partial](../results/figures/figure_02_annual_crime_distribution.png)

## 3. Feature engineering

Historical totals and category-specific counts are available at lags 1, 2, 4, 8, 13, 26 and 52. Rolling population means and standard deviations summarize preceding 4-, 8-, 13- and 52-week windows. Calendar variables describe the known forecast week. Numeric spatial attributes include representative-point coordinates, block group area, containment and overlap. Poisson regression uses one-hot CBG identities, and the MLP learns a CBG embedding.

For each origin, the historical count assigned to an occurrence week uses only records with Report Date strictly before that Monday. The CNN snapshots 52 chronologically ordered weeks of four category counts for the same CBG. Past weeks can gain late-reported events at later forecast origins. Forecast features exclude clearance data, target-week counts and realized coverage. Scaling fits use only the mature training data available at the corresponding fit date. The archived raw-date check reconstructs the Phase 3 feature values independently at four forecast origins.

## 4. Methodology

Let $Y_{g,t}$ be the matured count for geography $g$ in test week $t$, and let $\mu_{g,t}\geq 0$ be its predicted mean. The benchmarks forecast zero, the as-of count for week $t-1$, the as-of mean for weeks $t-4$ through $t-1$, or the as-of count for week $t-52$.

**Poisson regression.** The model uses the log link $\log(\mu)=\beta_0+x^\top\beta$. Its regularized objective is the mean of $\mu-y\log\mu$ plus a squared-coefficient penalty. Predictors include scaled numeric features, log1p transformations of count histories and one-hot CBG indicators.

**Random forest.** Each regression tree is fit on a bootstrap sample. Splits use the Poisson criterion. Predictions average the leaf-level means across trees, $\hat{\mu}(x)=B^{-1}\sum_{b=1}^B T_b(x)$. The selected validation configuration uses 24 trees, depth 12, minimum leaf size 90 and a 0.75 feature fraction.

**XGBoost.** The model adds regularized tree updates, $f_m(x)=f_{m-1}(x)+\eta T_m(x)$. Squared error and Poisson objectives were compared on validation. The selected squared-error model uses 185 trees of maximum depth six and learning rate 0.055. Nonnegative clipping applies when scoring the squared-error forecasts.

**MLP and 1D CNN.** The MLP concatenates standardized historical and calendar inputs with a learned CBG embedding. The CNN takes a 52-week by four-category sequence, applies causal convolutions and combines pooled histories with final-position features. Both use batch normalization, dropout, AdamW, mini-batches, a cosine learning-rate schedule and validation-based early stopping. Both parameterize the predictive mean as $\mu=\operatorname{softplus}(z)+10^{-6}$.

MSE minimizes $n^{-1}\sum_i(y_i-\mu_i)^2$. Poisson negative log-likelihood minimizes $n^{-1}\sum_i(\mu_i-y_i\log\mu_i+\log(y_i!))$. Training omits the response-only constant. MSE weights squared count errors on the original scale. Poisson NLL uses a count likelihood in which variance equals the mean, although the empirical process may be overdispersed.

## 5. Experimental design

The common sample requires 52 covered historical weeks. The initial fit at January 2, 2017 uses mature data from January 5, 2004 through the week beginning June 27, 2016. Validation forecast origins run from January 2, 2017 through December 30, 2019. The first half of 2020 is a forecast evaluation gap. The final test starts on July 6, 2020 and ends with the forecast origin on June 24, 2024.

Every quarterly model refits using all earlier eligible labels whose maturity timestamp has passed at the fit origin. Validation MAE selects configuration and, where applicable, tree count or neural epoch count. Held-out test outcomes never select settings. Models are compared on the same 125,424 CBG-weeks in the primary scenario. The experiment uses seed 42, and the bootstrap uses 20260424. [Modeling data validation](04_modeling_data_validation.md) · [Reproduction guide](reproduction.md)

The evaluation metrics are MAE $=n^{-1}\sum_i|y_i-\mu_i|$, RMSE $=\sqrt{n^{-1}\sum_i(y_i-\mu_i)^2}$, and mean Poisson deviance $=2n^{-1}\sum_i[y_i\log(y_i/\mu_i)-y_i+\mu_i]$. The log term is zero when $y_i=0$. For deviance only, predictions are floored at $10^{-6}$, which matters for zero-valued baselines when outcomes are positive.

## 6. Results

### 6.1 Common test performance

| Model | MAE | RMSE | Poisson deviance |
| --- | ---: | ---: | ---: |
| MLP · MSE | 0.8113 | 1.3418 | 1.2343 |
| 1D CNN · Poisson NLL | 0.8121 | 1.3428 | 1.1926 |
| MLP · Poisson NLL | 0.8132 | 1.3158 | 1.1750 |
| XGBoost | 0.8134 | 1.2925 | 1.1641 |
| Random forest | 0.8139 | 1.3265 | 1.1729 |
| 1D CNN · MSE | 0.8207 | 1.3386 | 1.1872 |
| Poisson regression | 0.8288 | 1.3413 | 1.1939 |
| Four-week mean | 0.8331 | 1.4420 | 2.9523 |
| Last week | 0.9218 | 1.6515 | 11.5558 |
| Seasonal naive | 1.0476 | 1.8949 | 8.8225 |
| Zero prediction | 1.0583 | 2.0625 | 29.3188 |

The four-week mean is the strongest historical baseline by MAE. XGBoost reduces this MAE by 2.4%, and MLP–MSE reduces it by 2.6%. The test outcome mean is 1.0583 and the median is zero. There are 63,947 zero-count and 61,477 nonzero observations. MLP–MSE has lower MAE on zero weeks (0.4919 versus 0.5947 for XGBoost), while XGBoost has lower MAE on positive weeks (1.0409 versus 1.1435). [Final comparison](../results/metrics/final_model_comparison.csv) · [Zero and nonzero results](../results/metrics/zero_nonzero_comparison.csv)

![Common-model test metrics](../results/figures/figure_03_model_comparison.png)

### 6.2 Annual and geographic performance

| Forecast year | XGBoost MAE | MLP–MSE MAE |
| --- | ---: | ---: |
| 2020, July onward | 0.8667 | 0.8733 |
| 2021 | 0.8193 | 0.8057 |
| 2022 | 0.8083 | 0.8090 |
| 2023 | 0.8009 | 0.8006 |
| 2024, January–June | 0.7833 | 0.7862 |

The relative MAE ranking changes across years and CBGs. The annual CSV includes RMSE and Poisson deviance for all methods. Count-range and CBG summaries identify where observed differences concentrate and use realized outcomes for descriptive stratification. [Annual results](../results/metrics/yearly_comparison.csv) · [CBG results](../results/metrics/cbg_comparison.csv) · [Count-range results](../results/metrics/target_range_comparison.csv)

![Annual test performance by metric](../results/figures/figure_04_annual_test_performance.png)

### 6.3 Interpretation and ablation

The final-quarter XGBoost TreeSHAP summary, based on 1,024 held-out rows, ranks the 52-week mean first. Group permutation tests also place long historical windows ahead of short history, calendar and spatial blocks. These procedures diagnose predictive reliance in fitted models. The fixed-setting history-only maximum lookback comparison shows MAE decreasing from 0.8857 at four weeks to 0.8130 at 52 weeks. [SHAP summary](../results/shap/xgboost_shap_summary.csv) · [Permutation importance](../results/feature_importance/permutation_importance.csv) · [Lookback sensitivity](../results/metrics/historical_window_sensitivity.csv)

![XGBoost final-quarter SHAP feature importance](../results/figures/figure_05_xgboost_shap.png)

| XGBoost feature set | MAE | RMSE | Poisson deviance |
| --- | ---: | ---: | ---: |
| History only | 0.81301 | 1.29487 | 1.16555 |
| History and calendar | 0.81309 | 1.29258 | 1.16457 |
| History and spatial | 0.81317 | 1.29430 | 1.16473 |
| History, calendar and spatial | 0.81339 | 1.29250 | 1.16408 |

The full feature set reduces RMSE and deviance slightly relative to history alone. The estimated MAE rises by 0.00038. [Fixed-setting ablation results](../results/metrics/final_feature_ablation.csv)

![Effect of adding calendar and spatial features](../results/figures/figure_06_feature_ablation.png)

### 6.4 Geographic and maturity sensitivity

With Scenario B and 180-day labels, CNN–Poisson achieves MAE 0.7415 and XGBoost achieves 0.7471 over 143,936 CBG-weeks. With Scenario A and 365-day labels, MLP–MSE achieves MAE 0.8125 and XGBoost achieves 0.8151 over 125,424 CBG-weeks. These comparisons change the scored population or target. The robustness table also holds the Scenario A keys and 180-day outcomes fixed across fit policies. All sensitivity fits reuse validation-selected configurations. [Sensitivity results](../results/metrics/final_robustness_comparison.csv)

![Observed count and forecast mean distributions](../results/figures/figure_08_prediction_distribution.png)

## 7. Statistical significance

The primary procedure samples circular 13-week blocks until it reconstructs a 208-week replicate, taking every CBG in each sampled week. The same blocks apply to each pair. A 10,000-replicate percentile interval summarizes the difference of mean absolute errors or the difference between the two resampled RMSEs. Sensitivity checks use 4-, 8- and 26-week blocks and a joint resampling of weeks and approximate 5 km geographic cells. A Bonferroni assessment covers the six primary comparisons.

| Neural model minus XGBoost | MAE difference (95% CI) | RMSE difference (95% CI) |
| --- | --- | --- |
| MLP–MSE | −0.00212 [−0.00622, +0.00179] | +0.04931 [+0.02759, +0.07642] |
| MLP–Poisson | −0.00016 [−0.00204, +0.00170] | +0.02333 [+0.00171, +0.05103] |
| CNN–Poisson | −0.00124 [−0.00404, +0.00155] | +0.05026 [+0.01344, +0.09521] |

All MAE intervals span zero. The positive RMSE differences favor XGBoost. For MLP–MSE and CNN–Poisson the RMSE differences remain distinguishable under the multiplicity and geographic checks. The MLP–Poisson RMSE interval spans zero once geographic clustering is included. [Complete bootstrap intervals](../results/metrics/bootstrap_significance.csv) · [Replicate-level draws](../results/metrics/bootstrap_distributions.csv.gz)

![Paired 13-week MAE and RMSE confidence intervals](../results/figures/figure_07_bootstrap_intervals.png)

## 8. Discussion

The neural models provide competitive point forecasts, while the observed MAE gains over XGBoost are small and uncertain. XGBoost can capture nonlinear thresholds and interactions in rolling counts, which already encode the sustained local differences important for this target. The model has lower RMSE and deviance on the primary test, consistent with stronger performance on nonzero weeks and fewer costly misses.

MSE produces the lower MAE among MLP configurations. Poisson NLL produces the lower MAE among CNN configurations. The comparison also reflects differences in selected architecture settings and training epochs. Longer history matters more than the measured incremental calendar and spatial feature contribution. Across years and CBGs, observed ranking varies. This supports reporting conditional performance and uncertainty alongside aggregate scores.

## 9. Limitations

Reporting delay and record revisions limit what a retrospective extract can reveal about historical availability. The research forecasts recorded counts, which depend on reporting behavior and administrative classification. Highest-offense records provide partial visibility into multi-offense incidents. The 2020 CBG system is held fixed over a period with changing city boundaries. Missing CBG identifiers are excluded from spatial modeling, and the city position of an incident in a boundary-crossing polygon is unresolved. The 180-day target excludes later reports, and daily citywide activity is only an empirical coverage proxy.

Predictive attribution and ablation do not establish causal relationships. Bootstrap intervals are conditional on saved forecasts and the Austin evaluation period. They omit the uncertainty associated with selecting research configurations or applying them to another city. [Expanded limitations](09_limitations_and_future_work.md)

### Reproducibility status

Seven local archival checks passed, including loading 224 saved models and reconciling saved predictions and aggregate metrics. The earlier local pre-training rebuild matched the archived weekly occurrence panel, features and labels. The public files support viewing the rendered figures, checking links and verifying the reported tables. A complete environment installation and end-to-end retraining remain unverified.

Exact historical reproduction requires the archived APD CSV and matching Census files. The planned public repository excludes raw data, Census ZIPs, row-level artifacts, sequence arrays and model weights. A current APD export with a different hash supports a new replication study. [Data checksums](../data/README.md) · [Verification scope and reproduction commands](final_completion_checklist.md)

## 10. Conclusion and future work

Historical count features and maturity-aware evaluation make traditional and neural models competitive against simple forecasts. XGBoost is a strong comparator across error measures. The study provides insufficient evidence for a reliable neural MAE advantage on the primary test. Future work should obtain versioned incident snapshots, validate within-CBG historical location and coverage, evaluate uncertainty calibration, and repeat the protocol in later periods and other cities.

[Complete research analysis](08_final_research_analysis.md) · [Publication checks](final_completion_checklist.md)
