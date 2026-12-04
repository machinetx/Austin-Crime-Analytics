# Modeling data validation and frozen evaluation design

## Keys, dates and as-of audit

All 776,424 distinct GEOID–Monday keys reconcile one-to-one between the Phase 3 files. The target is the week beginning at the Monday midnight forecast origin in America/Chicago. The predictor allowlist contains only historical count features, known calendar values and fixed spatial attributes. It excludes mature counts, maturity dates, target-week coverage, and clearance fields.

Raw-data reconciliation independently rebuilt every lag and rolling mean and standard deviation for all 692 CBGs at these origins: 2004-01-05, 2017-01-02, 2020-07-06, 2024-06-24. Each reconstruction required occurrence before Monday and Report Date strictly before Monday. The Phase 3 feature build applies this cutoff at each origin and rejects missing, unparseable and negative report delays. The date is a proxy for availability in a later extract and cannot reconstruct revisions.

| Scenario | Missing Report Date | Unparseable Report Date | Negative delay |
| --- | --- | --- | --- |
| A | 0 | 0 | 1 |
| B | 0 | 0 | 1 |

## Common sample and schedule

The opening partial week and the following 52 complete weeks lack the full history and are excluded. The first complete-history forecast origin is January 5, 2004. Missing lag values are left untouched.

| Scenario | Maturity days | Panel rows | Partial excluded | Complete rows without full history | Common sample | Initial mature training rows | Last initial training week | Validation | Test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 180 | 676566 | 603 | 31356 | 644607 | 393156 | 2016-06-27 | 94671 | 125424 |
| B | 180 | 776424 | 692 | 35984 | 739748 | 451184 | 2016-06-27 | 108644 | 143936 |
| A | 365 | 676566 | 603 | 31356 | 644607 | 376875 | 2015-12-21 | 94671 | 125424 |

Validation forecasts run from January 2, 2017 through December 30, 2019. We fit each validation model once on January 2, 2017, using only labels available at that local midnight. This maturity gate shortens the nominal 2004–2016 training period. The December 30, 2019 origin forecasts an entire Monday–Sunday week. The January–June 2020 forecast gap is held out of scoring. Final test origins run July 6, 2020 through June 24, 2024 because July 1, 2020 falls midweek.

At each test quarter's first Monday, models refit from scratch on the expanding set of labels available by local midnight. Data from the gap and prior test quarters may enter later fits after maturity. No test outcome is used for tuning. The 365-day and Scenario B experiments reuse hyperparameters selected on Scenario A at 180 days.

Tune using mean validation MAE and compare 2017–2019 labels only if available by July 6, 2020. The three baselines use the same Phase 3 as-of reporting cutoff and the same rows as trained models. Poisson deviance uses a positive floor of 1e-6 for zero predictions. MAE and RMSE use the original nonnegative predictions. No outcome rounding is used.

Frozen seed 42. Runtime packages: pandas 2.3.3, numpy 2.4.6, pyarrow 21.0.0, scikit-learn 1.7.2, xgboost 3.3.0.

## Test fitting dates

| Scenario | Maturity days | Fit date | Mature training rows | Last training week | Test rows |
| --- | --- | --- | --- | --- | --- |
| A | 180 | 2020-07-06 | 503505 | 2019-12-30 | 7839 |
| A | 180 | 2020-10-05 | 511344 | 2020-03-30 | 7839 |
| A | 180 | 2021-01-04 | 519183 | 2020-06-29 | 7839 |
| A | 180 | 2021-04-05 | 527022 | 2020-09-28 | 7839 |
| A | 180 | 2021-07-05 | 534861 | 2020-12-28 | 7839 |
| A | 180 | 2021-10-04 | 542700 | 2021-03-29 | 7839 |
| A | 180 | 2022-01-03 | 550539 | 2021-06-28 | 7839 |
| A | 180 | 2022-04-04 | 558378 | 2021-09-27 | 7839 |
| A | 180 | 2022-07-04 | 566217 | 2021-12-27 | 7839 |
| A | 180 | 2022-10-03 | 574056 | 2022-03-28 | 7839 |
| A | 180 | 2023-01-02 | 581895 | 2022-06-27 | 7839 |
| A | 180 | 2023-04-03 | 589734 | 2022-09-26 | 7839 |
| A | 180 | 2023-07-03 | 597573 | 2022-12-26 | 7839 |
| A | 180 | 2023-10-02 | 605412 | 2023-03-27 | 7839 |
| A | 180 | 2024-01-01 | 613251 | 2023-06-26 | 7839 |
| A | 180 | 2024-04-01 | 621090 | 2023-09-25 | 7839 |
| B | 180 | 2020-07-06 | 577820 | 2019-12-30 | 8996 |
| B | 180 | 2020-10-05 | 586816 | 2020-03-30 | 8996 |
| B | 180 | 2021-01-04 | 595812 | 2020-06-29 | 8996 |
| B | 180 | 2021-04-05 | 604808 | 2020-09-28 | 8996 |
| B | 180 | 2021-07-05 | 613804 | 2020-12-28 | 8996 |
| B | 180 | 2021-10-04 | 622800 | 2021-03-29 | 8996 |
| B | 180 | 2022-01-03 | 631796 | 2021-06-28 | 8996 |
| B | 180 | 2022-04-04 | 640792 | 2021-09-27 | 8996 |
| B | 180 | 2022-07-04 | 649788 | 2021-12-27 | 8996 |
| B | 180 | 2022-10-03 | 658784 | 2022-03-28 | 8996 |
| B | 180 | 2023-01-02 | 667780 | 2022-06-27 | 8996 |
| B | 180 | 2023-04-03 | 676776 | 2022-09-26 | 8996 |
| B | 180 | 2023-07-03 | 685772 | 2022-12-26 | 8996 |
| B | 180 | 2023-10-02 | 694768 | 2023-03-27 | 8996 |
| B | 180 | 2024-01-01 | 703764 | 2023-06-26 | 8996 |
| B | 180 | 2024-04-01 | 712760 | 2023-09-25 | 8996 |
| A | 365 | 2020-07-06 | 487224 | 2019-06-24 | 7839 |
| A | 365 | 2020-10-05 | 495063 | 2019-09-23 | 7839 |
| A | 365 | 2021-01-04 | 502902 | 2019-12-23 | 7839 |
| A | 365 | 2021-04-05 | 510741 | 2020-03-23 | 7839 |
| A | 365 | 2021-07-05 | 518580 | 2020-06-22 | 7839 |
| A | 365 | 2021-10-04 | 526419 | 2020-09-21 | 7839 |
| A | 365 | 2022-01-03 | 534258 | 2020-12-21 | 7839 |
| A | 365 | 2022-04-04 | 542097 | 2021-03-22 | 7839 |
| A | 365 | 2022-07-04 | 549936 | 2021-06-21 | 7839 |
| A | 365 | 2022-10-03 | 557775 | 2021-09-20 | 7839 |
| A | 365 | 2023-01-02 | 565614 | 2021-12-20 | 7839 |
| A | 365 | 2023-04-03 | 573453 | 2022-03-21 | 7839 |
| A | 365 | 2023-07-03 | 581292 | 2022-06-20 | 7839 |
| A | 365 | 2023-10-02 | 589131 | 2022-09-19 | 7839 |
| A | 365 | 2024-01-01 | 596970 | 2022-12-19 | 7839 |
| A | 365 | 2024-04-01 | 604809 | 2023-03-20 | 7839 |

## Saved input schemas

### occurrence_panel.parquet

| Column | Arrow type |
| --- | --- |
| geoid | large_string |
| week_start | timestamp[us] |
| theft_count | int32 |
| burglary_count | int32 |
| auto_theft_count | int32 |
| robbery_count | int32 |
| total_count | int32 |
| county_fips | large_string |
| eligible_a | bool |
| eligible_b | bool |
| within_austin | bool |
| austin_area_share | double |
| cbg_area_km2 | double |
| representative_latitude | double |
| representative_longitude | double |
| raw_cbg | large_string |
| study_days | int64 |
| coverage_proxy | bool |
| week_end | timestamp[us] |
| complete_week | bool |

### asof_features.parquet

| Column | Arrow type |
| --- | --- |
| geoid | large_string |
| week_start | timestamp[us] |
| county_fips | large_string |
| eligible_a | bool |
| eligible_b | bool |
| within_austin | bool |
| austin_area_share | double |
| cbg_area_km2 | double |
| representative_latitude | double |
| representative_longitude | double |
| raw_cbg | large_string |
| week_end | timestamp[us] |
| complete_week | bool |
| total_lag_1 | float |
| theft_lag_1 | float |
| burglary_lag_1 | float |
| auto_theft_lag_1 | float |
| robbery_lag_1 | float |
| total_lag_2 | float |
| theft_lag_2 | float |
| burglary_lag_2 | float |
| auto_theft_lag_2 | float |
| robbery_lag_2 | float |
| total_lag_4 | float |
| theft_lag_4 | float |
| burglary_lag_4 | float |
| auto_theft_lag_4 | float |
| robbery_lag_4 | float |
| total_lag_8 | float |
| theft_lag_8 | float |
| burglary_lag_8 | float |
| auto_theft_lag_8 | float |
| robbery_lag_8 | float |
| total_lag_13 | float |
| theft_lag_13 | float |
| burglary_lag_13 | float |
| auto_theft_lag_13 | float |
| robbery_lag_13 | float |
| total_lag_26 | float |
| theft_lag_26 | float |
| burglary_lag_26 | float |
| auto_theft_lag_26 | float |
| robbery_lag_26 | float |
| total_lag_52 | float |
| theft_lag_52 | float |
| burglary_lag_52 | float |
| auto_theft_lag_52 | float |
| robbery_lag_52 | float |
| total_rolling_mean_4 | float |
| total_rolling_std_4 | float |
| total_rolling_mean_8 | float |
| total_rolling_std_8 | float |
| total_rolling_mean_13 | float |
| total_rolling_std_13 | float |
| total_rolling_mean_52 | float |
| total_rolling_std_52 | float |
| forecast_origin_local | timestamp[us, tz=America/Chicago] |
| history_available_through_date | timestamp[us] |
| calendar_year | int16 |
| calendar_month | int8 |
| iso_week | int8 |
| iso_year | int16 |
| week_of_year_sin | float |
| week_of_year_cos | float |

### label_targets.parquet

| Column | Arrow type |
| --- | --- |
| geoid | large_string |
| week_start | timestamp[us] |
| week_end | timestamp[us] |
| complete_week | bool |
| coverage_proxy | bool |
| maturity_end_90d | timestamp[us] |
| usable_from_local_90d | timestamp[us, tz=America/Chicago] |
| target_count_90d | int32 |
| maturity_end_180d | timestamp[us] |
| usable_from_local_180d | timestamp[us, tz=America/Chicago] |
| target_count_180d | int32 |
| maturity_end_365d | timestamp[us] |
| usable_from_local_365d | timestamp[us, tz=America/Chicago] |
| target_count_365d | int32 |
