# Traditional ML final evaluation audit

The primary test contains **125,424** CBG-weeks across 603 CBGs. All seven forecasts have identical keys and observed targets. Every pre-existing primary metric was reproduced, including the year, CBG, count-range and zero-status strata.

Target mean **1.0583**, median **0**, zero share **50.98%**, maximum **104**.

| target | rows | pct |
| --- | --- | --- |
| 0 | 63947 | 50.98466 |
| 1 | 30656 | 24.44189 |
| 2–3 | 21839 | 17.41214 |
| 4–7 | 7616 | 6.0722 |
| 8+ | 1366 | 1.08911 |

## Overall test including the zero benchmark

| model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- |
| xgboost | 125424 | 0.81339 | 1.2925 | 1.16408 |
| random_forest | 125424 | 0.81394 | 1.32646 | 1.17288 |
| poisson | 125424 | 0.82878 | 1.34129 | 1.19388 |
| rolling_4w_average | 125424 | 0.83309 | 1.44201 | 2.95227 |
| last_week_naive | 125424 | 0.92181 | 1.65146 | 11.55581 |
| seasonal_naive | 125424 | 1.04761 | 1.89486 | 8.82248 |
| zero_prediction | 125424 | 1.05827 | 2.06248 | 29.31875 |

Poisson deviance is the mean of 2 × [y log(y/μ) − y + μ], with the logarithmic term defined as zero for y = 0. The audit verified the zero-predictor value independently with scikit-learn. A true zero mean gives infinite deviance wherever the outcome is positive. The finite reported value uses the shared 1e-6 floor only for deviance. MAE and RMSE use exact zeros.

## Test performance by year

| year | model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- | --- |
| 2020 | last_week_naive | 15678 | 1.01237 | 1.63014 | 11.42968 |
| 2021 | last_week_naive | 31356 | 0.92387 | 1.68478 | 11.86691 |
| 2022 | last_week_naive | 31356 | 0.90799 | 1.66581 | 11.72987 |
| 2023 | last_week_naive | 31356 | 0.90273 | 1.65175 | 11.35418 |
| 2024 | last_week_naive | 15678 | 0.89291 | 1.57414 | 11.11489 |
| 2020 | poisson | 15678 | 0.87463 | 1.26733 | 1.2225 |
| 2021 | poisson | 31356 | 0.82615 | 1.41091 | 1.20587 |
| 2022 | poisson | 31356 | 0.82996 | 1.35521 | 1.18026 |
| 2023 | poisson | 31356 | 0.82117 | 1.34133 | 1.19056 |
| 2024 | poisson | 15678 | 0.80109 | 1.23831 | 1.1752 |
| 2020 | random_forest | 15678 | 0.86337 | 1.24738 | 1.19603 |
| 2021 | random_forest | 31356 | 0.81907 | 1.397 | 1.18878 |
| 2022 | random_forest | 31356 | 0.81268 | 1.33813 | 1.15446 |
| 2023 | random_forest | 31356 | 0.80152 | 1.32954 | 1.17318 |
| 2024 | random_forest | 15678 | 0.78157 | 1.22488 | 1.15417 |
| 2020 | rolling_4w_average | 15678 | 0.90066 | 1.34693 | 2.73686 |
| 2021 | rolling_4w_average | 31356 | 0.83509 | 1.52105 | 2.93523 |
| 2022 | rolling_4w_average | 31356 | 0.82558 | 1.45146 | 3.00253 |
| 2023 | rolling_4w_average | 31356 | 0.8178 | 1.45335 | 3.02673 |
| 2024 | rolling_4w_average | 15678 | 0.80709 | 1.32508 | 2.95232 |
| 2020 | seasonal_naive | 15678 | 1.13777 | 2.53056 | 10.10664 |
| 2021 | seasonal_naive | 31356 | 1.06911 | 1.87854 | 8.65642 |
| 2022 | seasonal_naive | 31356 | 1.0243 | 1.7876 | 8.51594 |
| 2023 | seasonal_naive | 31356 | 1.02819 | 1.73104 | 8.8197 |
| 2024 | seasonal_naive | 15678 | 0.99994 | 1.69657 | 8.48905 |
| 2020 | xgboost | 15678 | 0.8667 | 1.29025 | 1.19828 |
| 2021 | xgboost | 31356 | 0.81932 | 1.38725 | 1.18486 |
| 2022 | xgboost | 31356 | 0.80827 | 1.28506 | 1.14194 |
| 2023 | xgboost | 31356 | 0.80095 | 1.24364 | 1.15871 |
| 2024 | xgboost | 15678 | 0.78333 | 1.20613 | 1.14332 |
| 2020 | zero_prediction | 15678 | 1.18574 | 2.08598 | 32.85216 |
| 2021 | zero_prediction | 31356 | 1.04876 | 2.06883 | 28.99675 |
| 2022 | zero_prediction | 31356 | 1.05884 | 2.10927 | 29.40853 |
| 2023 | zero_prediction | 31356 | 1.02813 | 2.04536 | 28.47951 |
| 2024 | zero_prediction | 15678 | 1.00893 | 1.96321 | 27.92829 |

## CBG and target-count performance

| stratum | model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- | --- |
| 0 | last_week_naive | 63947 | 0.3459 | 0.7894 | 0.69179 |
| 1 | last_week_naive | 30656 | 0.82721 | 1.04256 | 15.73997 |
| 2–3 | last_week_naive | 21839 | 1.62498 | 1.86695 | 28.3566 |
| 4–7 | last_week_naive | 7616 | 3.12579 | 3.50996 | 34.31917 |
| 8+ | last_week_naive | 1366 | 6.47511 | 8.51125 | 30.7167 |
| 0 | poisson | 63947 | 0.60887 | 0.75007 | 1.21774 |
| 1 | poisson | 30656 | 0.47092 | 0.66907 | 0.36418 |
| 2–3 | poisson | 21839 | 1.14903 | 1.3614 | 1.30567 |
| 4–7 | poisson | 7616 | 2.47059 | 2.77793 | 3.03249 |
| 8+ | poisson | 1366 | 4.881 | 7.49307 | 6.65918 |
| 0 | random_forest | 63947 | 0.59265 | 0.76899 | 1.18529 |
| 1 | random_forest | 30656 | 0.50879 | 0.70762 | 0.45042 |
| 2–3 | random_forest | 21839 | 1.11821 | 1.32001 | 1.28125 |
| 4–7 | random_forest | 7616 | 2.30493 | 2.6108 | 2.71824 |
| 8+ | random_forest | 1366 | 4.84402 | 7.53484 | 6.45667 |
| 0 | rolling_4w_average | 63947 | 0.46213 | 0.73161 | 0.92427 |
| 1 | rolling_4w_average | 30656 | 0.64105 | 0.86155 | 4.41222 |
| 2–3 | rolling_4w_average | 21839 | 1.30054 | 1.55102 | 5.56585 |
| 4–7 | rolling_4w_average | 7616 | 2.5755 | 2.99947 | 5.51324 |
| 8+ | rolling_4w_average | 1366 | 5.32028 | 7.78398 | 9.06243 |
| 0 | seasonal_naive | 63947 | 0.60045 | 1.18564 | 1.2009 |
| 1 | seasonal_naive | 30656 | 0.95534 | 1.40794 | 12.41882 |
| 2–3 | seasonal_naive | 21839 | 1.58405 | 2.44653 | 20.39238 |
| 4–7 | seasonal_naive | 7616 | 2.84756 | 3.52964 | 22.55773 |
| 8+ | seasonal_naive | 1366 | 5.43997 | 7.36375 | 23.34983 |
| 0 | xgboost | 63947 | 0.59469 | 0.76835 | 1.18939 |
| 1 | xgboost | 30656 | 0.51015 | 0.71672 | 0.44685 |
| 2–3 | xgboost | 21839 | 1.11423 | 1.33386 | 1.27321 |
| 4–7 | xgboost | 7616 | 2.29724 | 2.62921 | 2.69435 |
| 8+ | xgboost | 1366 | 4.77376 | 6.87292 | 5.79868 |
| 0 | zero_prediction | 63947 | 0.0 | 0.0 | 0.0 |
| 1 | zero_prediction | 30656 | 1.0 | 1.0 | 25.63102 |
| 2–3 | zero_prediction | 21839 | 2.32808 | 2.37496 | 63.69671 |
| 4–7 | zero_prediction | 7616 | 4.85347 | 4.95505 | 139.92955 |
| 8+ | zero_prediction | 1366 | 10.44583 | 11.87733 | 318.26844 |

[All CBG and stratified metrics](../results/metrics/traditional_audit_breakdown.csv) · [Exact count distribution](../results/metrics/test_target_distribution.csv)

## XGBoost ablation review

| experiment | model | n | mae | rmse | poisson_deviance |
| --- | --- | --- | --- | --- | --- |
| ablation_a | xgboost | 125424 | 0.81301 | 1.29487 | 1.16555 |
| ablation_b | xgboost | 125424 | 0.81309 | 1.29258 | 1.16457 |
| ablation_c | xgboost | 125424 | 0.81317 | 1.2943 | 1.16473 |
| ablation_d | xgboost | 125424 | 0.81339 | 1.2925 | 1.16408 |

History-only had the lowest MAE. The full model had the lowest RMSE and deviance. The ablation reuses a single frozen hyperparameter configuration across predictor sets.

## SHAP verification

Exact contributions and the saved summary were reproduced using the final XGBoost model fit on 2024-04-01. The 1,024 held-out rows match the deterministic final-quarter sample and cover 505 CBGs and 13 origins. Sample target mean and zero share were 1.019 and 50.88%, versus 1.018 and 52.34% for the full quarter. This supports interpretation for that quarter and fitted model.
