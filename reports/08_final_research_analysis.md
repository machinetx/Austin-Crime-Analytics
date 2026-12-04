# Final Austin weekly crime forecasting analysis

## Held-out comparison

The primary sample contains 125,424 Scenario A CBG-week observations across 603 CBGs and 208 Monday forecast origins, July 6, 2020 through June 24, 2024. All eleven forecasts were reconciled to the exact same keys and 180-day labels. Comparisons use saved forecasts and prespecified frozen-setting robustness reruns. None of the reported test results determine model settings.

| model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- |
| mlp_mse | 125424 | 0.81127 | 1.34181 | 1.2343 |
| cnn_poisson_nll | 125424 | 0.81214 | 1.34276 | 1.19257 |
| mlp_poisson_nll | 125424 | 0.81323 | 1.31583 | 1.175 |
| xgboost | 125424 | 0.81339 | 1.2925 | 1.16408 |
| random_forest | 125424 | 0.81394 | 1.32646 | 1.17288 |
| cnn_mse | 125424 | 0.82073 | 1.33862 | 1.18716 |
| poisson | 125424 | 0.82878 | 1.34129 | 1.19388 |
| rolling_4w_average | 125424 | 0.83309 | 1.44201 | 2.95227 |
| last_week_naive | 125424 | 0.92181 | 1.65146 | 11.55581 |
| seasonal_naive | 125424 | 1.04761 | 1.89486 | 8.82248 |
| zero_prediction | 125424 | 1.05827 | 2.06248 | 29.31875 |

The four-week mean is the strongest historical baseline by MAE. Positive percentages below are reductions from that baseline. Deviance uses a 1e-6 prediction floor; large baseline deviance partly reflects exact zero forecasts on positive outcomes.

| model | mae_gain_vs_best_baseline_pct |
| --- | --- |
| rolling_4w_average | 0.0 |
| poisson | 0.51655 |
| random_forest | 2.29866 |
| xgboost | 2.36438 |
| mlp_mse | 2.61839 |
| mlp_poisson_nll | 2.38381 |
| cnn_poisson_nll | 2.51375 |
| cnn_mse | 1.48275 |

## Paired statistical comparisons

Each circular moving-block replicate draws contiguous forecast-week blocks and keeps all CBGs within each sampled week together. The primary block spans 13 weeks, roughly one quarterly refit cycle. There are 10,000 seeded replicates per design. Each replicate uses the same sampled rows for the paired models. For RMSE, take the square root of each model's resampled mean squared loss before subtracting. Negative differences favor the comparison model. The 95% intervals are nominal percentile intervals. The supplemental 99.167% intervals provide a Bonferroni check across the six primary pair-metric comparisons.

| model | metric | observed_difference | ci95_lower | ci95_upper | distinguishable_from_zero_95 | distinguishable_from_zero_bonferroni6 |
| --- | --- | --- | --- | --- | --- | --- |
| mlp_mse | mae | -0.00212 | -0.00622 | 0.00179 | False | False |
| mlp_mse | rmse | 0.04931 | 0.02759 | 0.07642 | True | True |
| mlp_poisson_nll | mae | -0.00016 | -0.00204 | 0.0017 | False | False |
| mlp_poisson_nll | rmse | 0.02333 | 0.00171 | 0.05102 | True | False |
| cnn_poisson_nll | mae | -0.00124 | -0.00404 | 0.00155 | False | False |
| cnn_poisson_nll | rmse | 0.05026 | 0.01344 | 0.09521 | True | True |

The lowest observed deep learning MAE was 0.81127, versus 0.81339 for XGBoost. The paired difference was -0.00212 with 95% interval [-0.00622, +0.00179]. The nominal 95% interval includes zero. The six-comparison Bonferroni interval includes zero. The primary nominal RMSE intervals are above zero for mlp_mse, mlp_poisson_nll, cnn_poisson_nll.

Geographic sensitivity independently resamples 50 occupied approximate 5 km grid cells along with the 13-week blocks. CBGs within each sampled cell remain together, and unequal cell size is handled by the sampled row-count denominator. Grid boundaries and the approximate projection are sensitivity assumptions.

| model | metric | observed_difference | ci95_lower | ci95_upper | distinguishable_from_zero_95 | distinguishable_from_zero_bonferroni6 |
| --- | --- | --- | --- | --- | --- | --- |
| mlp_mse | mae | -0.00212 | -0.00772 | 0.00407 | False | False |
| mlp_mse | rmse | 0.04931 | 0.02213 | 0.10583 | True | True |
| mlp_poisson_nll | mae | -0.00016 | -0.00293 | 0.00307 | False | False |
| mlp_poisson_nll | rmse | 0.02333 | -0.00112 | 0.07985 | False | False |
| cnn_poisson_nll | mae | -0.00124 | -0.00636 | 0.00469 | False | False |
| cnn_poisson_nll | rmse | 0.05026 | 0.00775 | 0.14614 | True | True |

With geographic clustering, the nominal RMSE intervals are above zero for mlp_mse, cnn_poisson_nll.

Nominal interval sensitivity across circular blocks of 4, 8, 13, and 26 weeks.

| model | metric | of_four_block_lengths_excluding_zero |
| --- | --- | --- |
| mlp_mse | mae | 0 |
| mlp_mse | rmse | 4 |
| mlp_poisson_nll | mae | 0 |
| mlp_poisson_nll | rmse | 4 |
| cnn_poisson_nll | mae | 0 |
| cnn_poisson_nll | rmse | 4 |

[Bootstrap distributions](../results/figures/paired_bootstrap_distributions.png) · [All interval estimates](../results/metrics/bootstrap_significance.csv) · [Replicate-level draws](../results/metrics/bootstrap_distributions.csv.gz)

## Year, geography, and count-level errors

The first and last test calendar years are partial. The table gives the model with the lowest MAE among the three paired challengers and XGBoost in each year.

| year | model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- | --- |
| 2024 | cnn_poisson_nll | 15678 | 0.7807 | 1.23591 | 1.16949 |
| 2023 | cnn_poisson_nll | 31356 | 0.79923 | 1.33416 | 1.18671 |
| 2021 | mlp_mse | 31356 | 0.80572 | 1.41435 | 1.24766 |
| 2022 | xgboost | 31356 | 0.80827 | 1.28506 | 1.14194 |
| 2020 | xgboost | 15678 | 0.8667 | 1.29025 | 1.19828 |

| group | n | mae_minus_xgboost | rmse_minus_xgboost | poisson_deviance_minus_xgboost |
| --- | --- | --- | --- | --- |
| 2020 | 15678 | 0.00663 | 0.03057 | 0.09967 |
| 2021 | 31356 | -0.0136 | 0.0271 | 0.0628 |
| 2022 | 31356 | 0.00074 | 0.06167 | 0.07159 |
| 2023 | 31356 | -0.00035 | 0.0755 | 0.06622 |
| 2024 | 15678 | 0.00286 | 0.03916 | 0.06089 |

MLP-MSE had lower observed MAE than XGBoost in 356 of 603 CBGs. The extremes below are descriptive comparisons on individual CBG test samples. They do not establish local statistical significance.

| group | n | target_mean | mae | mae_minus_xgboost |
| --- | --- | --- | --- | --- |
| 484530019101 | 208 | 1.74519 | 1.35732 | -0.07945 |
| 484530019102 | 208 | 0.40865 | 0.52868 | -0.06397 |
| 484530001021 | 208 | 5.53365 | 3.37998 | -0.0623 |
| 484530019113 | 208 | 5.62981 | 4.64622 | 0.67182 |
| 484530024111 | 208 | 4.28846 | 2.06214 | 0.13315 |
| 484910204081 | 208 | 2.91346 | 1.78407 | 0.1261 |

| zero_status | model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- | --- |
| nonzero | cnn_poisson_nll | 61477 | 1.08649 | 1.7717 | 1.2922 |
| zero | cnn_poisson_nll | 63947 | 0.5484 | 0.72019 | 1.0968 |
| nonzero | mlp_mse | 61477 | 1.1435 | 1.7969 | 1.4949 |
| zero | mlp_mse | 63947 | 0.49188 | 0.65364 | 0.98377 |
| nonzero | mlp_poisson_nll | 61477 | 1.05595 | 1.7186 | 1.19085 |
| zero | mlp_poisson_nll | 63947 | 0.57988 | 0.74594 | 1.15977 |
| nonzero | xgboost | 61477 | 1.04087 | 1.67157 | 1.13775 |
| zero | xgboost | 63947 | 0.59469 | 0.76835 | 1.18939 |

MLP-MSE minus XGBoost MAE is -0.10281 on zero weeks and +0.10263 on positive weeks. The largest absolute count-band difference is in the 8+ band (+0.38787 MAE over 1,366 weeks).

Positive count ranges are defined as low (1–2), medium (3–7), and high (8+). These strata condition on the realized outcome and describe errors, rather than forecast-time categories.

| count_range | model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- | --- |
| 0 | cnn_poisson_nll | 63947 | 0.5484 | 0.72019 | 1.0968 |
| 1–2 | cnn_poisson_nll | 45330 | 0.67285 | 0.86902 | 0.7167 |
| 3–7 | cnn_poisson_nll | 14781 | 1.98181 | 2.28309 | 2.51291 |
| 8+ | cnn_poisson_nll | 1366 | 5.12494 | 7.73335 | 7.18091 |
| 0 | mlp_mse | 63947 | 0.49188 | 0.65364 | 0.98377 |
| 1–2 | mlp_mse | 45330 | 0.72111 | 0.90527 | 0.86077 |
| 3–7 | mlp_mse | 14781 | 2.06752 | 2.38033 | 2.93395 |
| 8+ | mlp_mse | 1366 | 5.16163 | 7.53728 | 6.96698 |
| 0 | mlp_poisson_nll | 63947 | 0.57988 | 0.74594 | 1.15977 |
| 1–2 | mlp_poisson_nll | 45330 | 0.65379 | 0.85215 | 0.65779 |
| 3–7 | mlp_poisson_nll | 14781 | 1.93085 | 2.25125 | 2.34893 |
| 8+ | mlp_poisson_nll | 1366 | 4.93436 | 7.34776 | 6.34932 |
| 0 | xgboost | 63947 | 0.59469 | 0.76835 | 1.18939 |
| 1–2 | xgboost | 45330 | 0.6528 | 0.86573 | 0.63929 |
| 3–7 | xgboost | 14781 | 1.88602 | 2.22654 | 2.23566 |
| 8+ | xgboost | 1366 | 4.77376 | 6.87292 | 5.79868 |

[Yearly MAE figure](../results/figures/yearly_mae_comparison.png) · [CBG differences figure](../results/figures/cbg_mae_differences.png) · [All paired strata](../results/metrics/mlp_xgboost_error_differences.csv)

## Feature contribution and history length

The XGBoost ablations use the same training dates, mature labels, observations and frozen hyperparameters. The historical-window experiment limits the eligible lag and rolling features to the named maximum, keeping the common 52-week sample even for short-window fits.

| ablation | predictors | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- | --- |
| A | History | 125424 | 0.81301 | 1.29487 | 1.16555 |
| B | History + temporal | 125424 | 0.81309 | 1.29258 | 1.16457 |
| C | History + spatial | 125424 | 0.81317 | 1.2943 | 1.16473 |
| D | All three | 125424 | 0.81339 | 1.2925 | 1.16408 |

| max_lookback_weeks | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- |
| 4 | 125424 | 0.88573 | 1.39467 | 1.34341 |
| 13 | 125424 | 0.83382 | 1.33582 | 1.21688 |
| 26 | 125424 | 0.83109 | 1.33189 | 1.21135 |
| 52 | 125424 | 0.81301 | 1.29487 | 1.16555 |

At these fixed settings, extending the history from 4 to 52 weeks changes MAE by -0.07272. The historical-window ablation changes the set of predictors, so it complements the final-quarter permutation and SHAP results without identifying causal effects.

[Observation-window figure](../results/figures/historical_lookback_sensitivity.png)

## Geographic and maturity robustness

The full-scenario comparison changes geography or label definition. The second table evaluates alternative-fit forecasts on the original Scenario A keys and 180-day targets, holding the scoring population and outcomes fixed across fit policies. With 365-day policy, both the learning targets and the mature training sets change. Hyperparameters and epoch counts were inherited from the original validation and held fixed. Deep learning sensitivity refits include both losses for both architectures.

| scenario | maturity_days | model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- | --- | --- |
| A | 180 | cnn_mse | 125424 | 0.82073 | 1.33862 | 1.18716 |
| A | 180 | cnn_poisson_nll | 125424 | 0.81214 | 1.34276 | 1.19257 |
| A | 180 | mlp_mse | 125424 | 0.81127 | 1.34181 | 1.2343 |
| A | 180 | mlp_poisson_nll | 125424 | 0.81323 | 1.31583 | 1.175 |
| A | 180 | rolling_4w_average | 125424 | 0.83309 | 1.44201 | 2.95227 |
| A | 180 | xgboost | 125424 | 0.81339 | 1.2925 | 1.16408 |
| B | 180 | cnn_mse | 143936 | 0.75935 | 1.26879 | 1.11083 |
| B | 180 | cnn_poisson_nll | 143936 | 0.74154 | 1.26931 | 1.10955 |
| B | 180 | mlp_mse | 143936 | 0.75546 | 1.26247 | 1.13099 |
| B | 180 | mlp_poisson_nll | 143936 | 0.74854 | 1.24956 | 1.09437 |
| B | 180 | rolling_4w_average | 143936 | 0.76287 | 1.36773 | 2.77438 |
| B | 180 | xgboost | 143936 | 0.74706 | 1.23138 | 1.08495 |
| A | 365 | cnn_mse | 125424 | 0.82079 | 1.34184 | 1.18942 |
| A | 365 | cnn_poisson_nll | 125424 | 0.81436 | 1.34748 | 1.19566 |
| A | 365 | mlp_mse | 125424 | 0.81249 | 1.35082 | 1.24634 |
| A | 365 | mlp_poisson_nll | 125424 | 0.81523 | 1.31809 | 1.17649 |
| A | 365 | rolling_4w_average | 125424 | 0.83531 | 1.44605 | 2.96707 |
| A | 365 | xgboost | 125424 | 0.81515 | 1.29551 | 1.16621 |

Lowest observed MAE among the models listed above within each configuration.

| scenario | maturity_days | model | mae |
| --- | --- | --- | --- |
| B | 180 | cnn_poisson_nll | 0.74154 |
| A | 180 | mlp_mse | 0.81127 |
| A | 365 | mlp_mse | 0.81249 |

| scenario | maturity_days | model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- | --- | --- |
| B | 180 | cnn_poisson_nll | 125424 | 0.80454 | 1.33799 | 1.18847 |
| B | 180 | mlp_mse | 125424 | 0.81452 | 1.32998 | 1.20441 |
| B | 180 | mlp_poisson_nll | 125424 | 0.81337 | 1.31666 | 1.1746 |
| B | 180 | xgboost | 125424 | 0.81322 | 1.29695 | 1.1653 |
| A | 365 | cnn_poisson_nll | 125424 | 0.81265 | 1.3438 | 1.19312 |
| A | 365 | mlp_mse | 125424 | 0.81032 | 1.34668 | 1.24262 |
| A | 365 | mlp_poisson_nll | 125424 | 0.81368 | 1.31463 | 1.17443 |
| A | 365 | xgboost | 125424 | 0.81371 | 1.2922 | 1.16445 |

## Conclusions

All five trained traditional/deep model families have at least one configuration with lower observed MAE than the four-week baseline (0.83309). The observed neural differences from XGBoost are small in MAE, and the paired RMSE intervals provide separate evidence about larger errors.

For the MLP, MSE gives MAE 0.81127 and Poisson NLL gives 0.81323. For the CNN these are 0.82073 and 0.81214. The observed MAE difference between the loss configurations is 0.00195 for the MLP and 0.00859 for the CNN. This is a comparison of the validation-selected configurations for each loss. Architecture configuration and training duration can differ, so it does not isolate the loss function.

History provides the largest observed predictive contribution. The ablation shows a small rise in MAE when calendar and spatial variables are added together. The ranking varies across years, CBGs and outcome ranges. [Limitations and future work](09_limitations_and_future_work.md)
