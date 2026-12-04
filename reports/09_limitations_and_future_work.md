# Limitations and future work

## Observation and availability

APD reports measure recorded incidents. Underreporting, reporting delays, code changes and administrative practices can change the observed counts. The December 2026 filename is a provenance clue. Occurrence filtering does not recreate a June 2024 historical snapshot. Report Date is a day-level proxy for availability and cannot reproduce edits, backfilled geographies, or the exact time a report became visible. The study counts four exact labels and leaves blank categories unassigned.

## Geography and coverage

A 2020 CBG is a common reference throughout the study. Earlier boundaries and annexations can differ. Incident coordinates are unavailable for cross-boundary allocation, and a representative point or any-overlap screen cannot verify that an incident was inside Austin. Incidents with missing geography stay outside the spatial sample. Zero filling relies on eligible polygons and an observed citywide coverage proxy; local outages could still affect counts.

## Evaluation and inference

The 180-day definition omits later reports. A 365-day sensitivity changes both labels and how much mature training history is available. The retrospective holdout covers one city and one period. One seed and a limited validation search were used for each deep learning variant. Quarterly refits follow the study protocol; another operational cadence could perform differently.

Bootstrap intervals are conditional on the saved forecasts and evaluation window. They do not include uncertainty from choosing models, measurement revision or generalization to other cities. A finite set of overlapping blocks approximates dependence. Geographic resampling depends on the chosen grid; correlation can extend across cell boundaries. No per-CBG significance is inferred.

Heavy zero prevalence makes average error sensitive to how rare, high-count weeks are weighted. Poisson deviance for zero predictions depends on the numerical floor, and point forecasts do not provide calibrated uncertainty. Historical counts, spatial features, permutation results and SHAP values are predictive associations and cannot identify mechanisms.

## Future work

Use versioned incident snapshots with field-level availability timestamps. Validate city membership with secured coordinates and matched boundaries, and evaluate coverage by CBG and period. Repeat rolling-origin evaluations on later periods or other jurisdictions. Compare uncertainty calibration by count range and geographic coverage. Validate conclusions across seeds, blocked-validation schedules and geographic block definitions.
