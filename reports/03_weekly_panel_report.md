# Austin weekly panel and as-of feature report

## Geographic scenarios and weekly occurrence counts

The panel uses the official 2020 Texas TIGER/Line block groups and the Austin incorporated place (GEOID 4805000). Scenario A uses a polygon representative point strictly inside the city. Scenario B uses any positive-area polygon intersection. Both calculations use projected, valid geometries in EPSG:3083. The panel stores the union once, with scenario flags. A is a subset of B.

| scenario | eligible_cbgs | cbg_week_rows | complete_cbg_week_rows | zero_count_rows | complete_zero_count_rows | eligible_cbgs_without_target_events | target_records | cross_boundary_target_records | initial_partial_week_records |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 603 | 676566 | 675963 | 319825 | 319488 | 0 | 816244 | 58662 | 555 |
| B | 692 | 776424 | 775732 | 405528 | 405107 | 9 | 839653 | 82071 | 561 |

Representative points determine CBG eligibility. Incident coordinates are absent, so the city membership of individual incidents in cross-boundary polygons remains unverified. These counts are scenario-based proxies for city-wide crime. Neither geographic scenario has been finalized.

## Count reconciliation

| scenario | temporal_target_records | target_records | missing_cbg_records | unmatched_cbg_records | matched_outside_rule_records |
| --- | --- | --- | --- | --- | --- |
| A | 855075 | 816244 | 15080 | 0 | 23751 |
| B | 855075 | 839653 | 15080 | 0 | 342 |

The source scope and weekly assignment use Occurred Date, treated as a local Austin calendar date. The four exact Category Description labels are retained. Blank and unmatched CBGs remain in temporal totals outside the spatial panel. Valid dates are retained when the occurrence timestamp is missing. Each panel key is a string GEOID and local Monday, with an inclusive Sunday end.

## Coverage and zero counts

The independent Census universe includes eligible CBGs even if they have no target events. All 1,122 in-scope weeks are represented, including the opening partial week (December 30, 2002 through January 5, 2003, observed January 1–5). It is excluded from training, label comparisons and lag history. Of these weeks, 1,122 pass the coverage proxy. The proxy requires every in-scope day to show both occurrence and report activity across all records in the imported file. A zero means zero qualifying observed reports for an eligible, covered CBG-week. Unqualified zero cells are null. Citywide activity is an empirical coverage check and does not independently establish continuous collection in each CBG.

## Reproduction

Run scripts/03_build_weekly_panel.py and then scripts/04_build_asof_features.py from the Austin project. Required packages are pandas, NumPy, GeoPandas with Pyogrio, and PyArrow. The Census ZIP inputs come from data/geography/ and their official links and hashes are in the Phase 2 report. The raw CSV SHA-256 is ead3d7468e226fe900b30a88d3f7a076baf7f1cbaed3c8c4f4a39212bfaaaf8d.

## As-of feature and label construction

Each feature row forecasts the week beginning at that Monday midnight in America/Chicago. Lag 1 is the immediately preceding occurrence week. Report Date has day precision, so only events with a report date before the forecast Monday can contribute. This is a report-date availability proxy. It does not recover later record revisions or the exact time an incident entered the source system. Calendar features describe the target week and are known at the forecast origin.

Features include total and category-specific lags at 1, 2, 4, 8, 13, 26 and 52 weeks, plus total-count means and population standard deviations over 4, 8, 13 and 52 prior weeks. A window requires complete prior weeks with citywide report activity on each prior day. Missing history is null. Static spatial attributes come from the approved reference vintage and form a retrospective common geography. No clearance fields, target counts, maturity values, or realized target-week coverage are in the feature file.

The feature file contains 776,424 union CBG-week rows, including 739,748 with usable 52-week rolling history. The first partial week is flagged, has no usable lag history, and is excluded from labels and from histories. Of 839,653 scenario B occurrence records, 839,652 have a usable report date. There are 0 missing or unparseable report dates and 1 report dates preceding Occurred Date. Those records remain in occurrence counts and are excluded from as-of histories and labels.

## Label maturity comparison

Each window counts events in the target week reported through the inclusive Sunday-plus-window cutoff. The label is usable starting the next local midnight. Comparison uses the same complete, covered CBG-weeks across all three windows. The continuous citywide report-activity proxy, capped at the last observed occurrence date, extends through 2026-11-28. This supports follow-up in the extract and is not an official historical completeness statement.

| scenario | cohort | maturity_days | eligible_cbgs | common_cbg_weeks | occurrence_count | mature_count | zero_label_cbg_weeks | rows_different_from_365d | pct_of_occurrence | pct_of_365d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | all_complete_weeks | 90 | 603 | 675963 | 815689 | 806148 | 322227 | 7278 | 98.83 | 99.084 |
| A | all_complete_weeks | 180 | 603 | 675963 | 815689 | 810629 | 320973 | 2933 | 99.38 | 99.635 |
| A | all_complete_weeks | 365 | 603 | 675963 | 815689 | 813601 | 320095 | 0 | 99.744 | 100.0 |
| A | 2024_complete_weeks | 90 | 603 | 15678 | 16065 | 15615 | 8292 | 352 | 97.199 | 97.698 |
| A | 2024_complete_weeks | 180 | 603 | 15678 | 16065 | 15818 | 8249 | 163 | 98.462 | 98.968 |
| A | 2024_complete_weeks | 365 | 603 | 15678 | 16065 | 15983 | 8203 | 0 | 99.49 | 100.0 |
| B | all_complete_weeks | 90 | 692 | 775732 | 839092 | 829186 | 408028 | 7551 | 98.819 | 99.076 |
| B | all_complete_weeks | 180 | 692 | 775732 | 839092 | 833835 | 406694 | 3040 | 99.373 | 99.632 |
| B | all_complete_weeks | 365 | 692 | 775732 | 839092 | 836916 | 405760 | 0 | 99.741 | 100.0 |
| B | 2024_complete_weeks | 90 | 692 | 17992 | 16724 | 16250 | 10233 | 370 | 97.166 | 97.68 |
| B | 2024_complete_weeks | 180 | 692 | 17992 | 16724 | 16462 | 10185 | 172 | 98.433 | 98.954 |
| B | 2024_complete_weeks | 365 | 692 | 17992 | 16724 | 16636 | 10136 | 0 | 99.474 | 100.0 |

Recommend **180 days** as the primary maturity setting. In scenario A it retains 99.63% of the 365-day count overall and 98.97% for complete 2024 weeks. Use 365 days as a sensitivity check, particularly for recent cohorts. Keep 90 days as a shorter-window benchmark.

Labels live in label_targets.parquet. At each simulated training date, call labels_available_at in 04_build_asof_features.py with the date and chosen window, then join the returned keys and target to the feature file. This gate requires an observed label and a maturity timestamp at or before that training date. For evaluation, keep the label file outside the predictor matrix and filter the chosen geographic scenario using its eligibility flag. Keep both geographic rules pending review.

[Geographic comparison](../results/eda/geographic_rule_comparison.csv) · [Label maturity comparison](../results/eda/label_maturity_comparison.csv)
