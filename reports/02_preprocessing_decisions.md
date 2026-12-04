# Austin preprocessing decision audit

## Scope and reproducibility

The audit reads Crime_Reports_20261203.csv. It uses the Phase 1 occurrence-date field to define January 1, 2003 through June 30, 2024, then uses the local calendar date from Occurred Date Time for reporting delays and occurrence-year grouping. Only Theft, Burglary, Auto Theft and Robbery rows with those exact recorded Category Description labels enter target counts. Whitespace trimming is the only label cleanup. Blank categories remain unassigned.

Using the timestamp date instead of Occurred Date would add 0 target rows and leave 8 outside the timestamp-defined cohort. Within the audit cohort, 55 target rows have differing occurrence calendar dates between the two fields.

Run **python scripts/02_preprocessing_decision_audit.py** from the Austin project folder with pandas 3.1.2, NumPy 2.5.5 and GeoPandas 1.2.1 with the Pyogrio reader. The default geography directory is data/geography/. The optional --input and --geography-dir arguments select alternative local inputs. The Census archives are read directly without extracting their contents.

| Vintage | Role | Official Census archive | SHA-256 |
| --- | --- | --- | --- |
| 2010 | Block groups | [tl_2010_48_bg10.zip](https://www2.census.gov/geo/tiger/TIGER2010/BG/2010/tl_2010_48_bg10.zip) | 9aa8d5f26651fd45e3d04766bfd0077fd29444fae67661a1f82a693e901bab1d |
| 2010 | Places | [tl_2010_48_place10.zip](https://www2.census.gov/geo/tiger/TIGER2010/PLACE/2010/tl_2010_48_place10.zip) | f6a05009163b8d8515cb5e37b9f15486c9c64f082fe1d28298a7dab62eecbd2e |
| 2020 | Block groups | [tl_2020_48_bg.zip](https://www2.census.gov/geo/tiger/TIGER2020/BG/tl_2020_48_bg.zip) | c41e2e1da261d381fe87385640afc1230cbc7fb17e9e1d2a585c2e642ae23acb |
| 2020 | Places | [tl_2020_48_place.zip](https://www2.census.gov/geo/tiger/TIGER2020/PLACE/tl_2020_48_place.zip) | 52dd19aef521cac977c3093d68267e4b1128448f002938a225550e84cd14ff6b |

## A. CBG geography

The crosswalk retains the exact raw string. A nonblank value must be exactly 10 ASCII digits to form a candidate by prepending 48. The joined Census GEOID confirms existence for that vintage. Unmatched rows receive no assigned GEOID. County FIPS is the three-digit portion of the candidate, and the joined county field verifies it for matches.

| Vintage | Scope | Distinct nonblank raw CBGs | Valid-format candidates | Matched | Unmatched | Unmatched % |
| --- | --- | --- | --- | --- | --- | --- |
| 2010 | extract_rows | 884 | 884 | 292 | 592 | 66.97% |
| 2010 | study_rows | 879 | 879 | 291 | 588 | 66.89% |
| 2010 | study_target_rows | 757 | 757 | 270 | 487 | 64.33% |
| 2020 | extract_rows | 884 | 884 | 884 | 0 | 0.00% |
| 2020 | study_rows | 879 | 879 | 879 | 0 | 0.00% |
| 2020 | study_target_rows | 757 | 757 | 757 | 0 | 0.00% |

County FIPS counts use distinct source IDs for each scope. Target rows in the last column include all nonblank candidates in that county, including unmatched candidates.

| Vintage | County FIPS | Extract IDs | Extract IDs matched | Target IDs | Target IDs matched | Target rows |
| --- | --- | --- | --- | --- | --- | --- |
| 2010 | 021 | 6 | 0 | 1 | 0 | 2 |
| 2010 | 209 | 15 | 1 | 3 | 0 | 28 |
| 2010 | 453 | 732 | 233 | 683 | 233 | 812,323 |
| 2010 | 491 | 131 | 58 | 70 | 37 | 27,642 |
| 2020 | 021 | 6 | 6 | 1 | 1 | 2 |
| 2020 | 209 | 15 | 15 | 3 | 3 | 28 |
| 2020 | 453 | 732 | 732 | 683 | 683 | 812,323 |
| 2020 | 491 | 131 | 131 | 70 | 70 | 27,642 |

For spatial screening, each matched polygon is compared with the same-vintage Census Austin city place (GEOID 4805000). Within means the city covers the entire polygon. Overlaps means positive shared area with part of the polygon outside. Touching alone remains separate. Near means within 5 km of the city without overlap, an exploratory distance threshold. Distances are measured in EPSG:3083. A block group intersecting Austin does not establish where within that block group an incident occurred. The same-vintage place boundaries are reference geographies, and historical annexations may change eligibility.

| Vintage | Austin relation | Extract IDs | Target IDs | Target rows |
| --- | --- | --- | --- | --- |
| 2010 | beyond_5km | 6 | 0 | 0 |
| 2010 | near_within_5km | 29 | 15 | 302 |
| 2010 | overlaps | 38 | 37 | 27,796 |
| 2010 | touches_only | 7 | 6 | 1,611 |
| 2010 | unmatched | 592 | 487 | 501,111 |
| 2010 | within | 212 | 212 | 309,175 |
| 2020 | beyond_5km | 25 | 5 | 12 |
| 2020 | near_within_5km | 141 | 50 | 200 |
| 2020 | overlaps | 165 | 157 | 82,071 |
| 2020 | touches_only | 27 | 19 | 130 |
| 2020 | within | 526 | 526 | 757,582 |

## B. Reporting delays

Delay is Report Date minus the calendar date of Occurred Date Time, in local calendar days. The same-day rate and cumulative rates use nonnegative known delays as the denominator. Within N days includes day N. Missing, unparseable and negative observations are counted separately. Percentiles use observed days with higher interpolation. Reports after cutoff include any usable report date later than June 30, 2024. The CSV may omit incidents reported after extraction, and delays describe the reports observed in this extract.

| Metric | All target rows |
| --- | --- |
| target_rows | 855,075 |
| missing_report_date | 0 |
| unparseable_report_date | 0 |
| missing_occurrence_timestamp | 8 |
| unparseable_occurrence_timestamp | 0 |
| negative_delay | 1 |
| nonnegative_known_delay | 855,066 |
| reported_after_cutoff | 1,329 |
| max_delay_days | 8,412 |
| p50_days | 0 |
| p90_days | 7 |
| p95_days | 17 |
| p99_days | 114 |
| same_day_count | 460,960 |
| same_day_pct | 53.91% |
| within_1d_count | 663,285 |
| within_1d_pct | 77.57% |
| within_7d_count | 776,620 |
| within_7d_pct | 90.83% |
| within_30d_count | 827,820 |
| within_30d_pct | 96.81% |
| within_90d_count | 844,495 |
| within_90d_pct | 98.76% |
| within_180d_count | 849,521 |
| within_180d_pct | 99.35% |
| within_365d_count | 852,342 |
| within_365d_pct | 99.68% |

### By crime category

| Group | Rows | Negative | Known ≥0 | Same day % | ≤1d % | ≤7d % | ≤30d % | ≤90d % | P50 days | P90 days | P95 days | P99 days | Max days | After cutoff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Theft | 638,350 | 1 | 638,342 | 50.34 | 75.63 | 89.73 | 96.35 | 98.57 | 0 | 8 | 20 | 132 | 8,412 | 1,068 |
| Burglary | 131,121 | 0 | 131,121 | 61.71 | 79.59 | 92.61 | 97.81 | 99.21 | 0 | 5 | 13 | 70 | 7,340 | 201 |
| Auto Theft | 62,434 | 0 | 62,433 | 59.94 | 85.97 | 95.23 | 98.33 | 99.40 | 0 | 3 | 7 | 53 | 7,306 | 58 |
| Robbery | 23,170 | 0 | 23,170 | 91.81 | 97.03 | 99.21 | 99.78 | 99.89 | 0 | 0 | 1 | 6 | 1,827 | 2 |

### By occurrence year

| Group | Rows | Negative | Known ≥0 | Same day % | ≤1d % | ≤7d % | ≤30d % | ≤90d % | P50 days | P90 days | P95 days | P99 days | Max days | After cutoff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2003 | 43,002 | 1 | 43,001 | 52.00 | 81.71 | 92.74 | 96.96 | 98.74 | 0 | 4 | 14 | 115 | 8,412 | 3 |
| 2004 | 42,391 | 0 | 42,391 | 56.72 | 82.74 | 93.32 | 97.16 | 98.88 | 0 | 4 | 13 | 101 | 8,036 | 3 |
| 2005 | 42,553 | 0 | 42,553 | 56.39 | 82.93 | 93.20 | 97.14 | 98.72 | 0 | 4 | 13 | 124 | 7,309 | 1 |
| 2006 | 42,689 | 0 | 42,689 | 56.09 | 81.44 | 92.92 | 97.14 | 98.81 | 0 | 4 | 14 | 112 | 7,305 | 2 |
| 2007 | 46,582 | 0 | 46,582 | 56.24 | 82.22 | 92.97 | 97.01 | 98.75 | 0 | 4 | 14 | 117 | 5,854 | 0 |
| 2008 | 45,549 | 0 | 45,549 | 56.66 | 81.88 | 93.03 | 97.10 | 98.80 | 0 | 4 | 14 | 114 | 6,575 | 1 |
| 2009 | 48,851 | 0 | 48,851 | 57.79 | 83.32 | 93.81 | 97.50 | 99.02 | 0 | 4 | 11 | 90 | 6,368 | 2 |
| 2010 | 46,647 | 0 | 46,647 | 59.52 | 82.57 | 93.44 | 97.31 | 98.92 | 0 | 4 | 12 | 96 | 5,855 | 3 |
| 2011 | 42,756 | 0 | 42,756 | 59.11 | 82.04 | 93.00 | 97.10 | 98.98 | 0 | 4 | 14 | 91 | 4,750 | 0 |
| 2012 | 43,847 | 0 | 43,847 | 60.30 | 83.08 | 93.74 | 97.37 | 98.88 | 0 | 4 | 11 | 102 | 5,136 | 5 |
| 2013 | 41,766 | 0 | 41,766 | 59.12 | 82.34 | 93.57 | 97.49 | 98.94 | 0 | 4 | 11 | 97 | 4,995 | 1 |
| 2014 | 37,751 | 0 | 37,751 | 57.78 | 80.83 | 92.69 | 97.09 | 98.82 | 0 | 5 | 14 | 106 | 3,653 | 1 |
| 2015 | 35,851 | 0 | 35,851 | 57.52 | 80.20 | 92.60 | 97.12 | 98.91 | 0 | 5 | 14 | 97 | 3,656 | 3 |
| 2016 | 34,103 | 0 | 34,103 | 56.44 | 79.26 | 92.07 | 96.92 | 98.83 | 0 | 5 | 15 | 103 | 3,674 | 3 |
| 2017 | 31,621 | 0 | 31,621 | 55.34 | 78.77 | 91.96 | 96.98 | 98.92 | 0 | 5 | 16 | 97 | 2,799 | 1 |
| 2018 | 33,937 | 0 | 33,937 | 52.66 | 77.56 | 91.61 | 96.85 | 98.79 | 0 | 6 | 16 | 115 | 3,219 | 5 |
| 2019 | 37,402 | 0 | 37,402 | 51.51 | 77.72 | 91.97 | 97.08 | 98.94 | 0 | 6 | 15 | 95 | 2,851 | 9 |
| 2020 | 37,165 | 0 | 37,165 | 44.93 | 70.95 | 90.33 | 96.61 | 98.73 | 1 | 7 | 19 | 116 | 2,399 | 11 |
| 2021 | 34,545 | 0 | 34,545 | 38.26 | 55.64 | 83.84 | 96.30 | 98.77 | 1 | 13 | 23 | 105 | 2,109 | 20 |
| 2022 | 35,085 | 0 | 35,085 | 40.77 | 55.07 | 74.92 | 94.54 | 98.36 | 1 | 18 | 32 | 148 | 1,724 | 38 |
| 2023 | 34,198 | 0 | 34,198 | 43.44 | 60.73 | 78.00 | 94.60 | 98.06 | 1 | 17 | 33 | 188 | 1,284 | 131 |
| 2024 | 16,776 | 0 | 16,776 | 40.66 | 59.82 | 78.46 | 93.68 | 97.08 | 1 | 18 | 43 | 306 | 1,001 | 1,086 |
| <NA> | 8 | 0 | 0 | — | — | — | — | — | — | — | — | — | — | 0 |

A historical lag feature built from the final extract can include reports submitted after the forecast was issued. For a Monday-start forecast, a proposed cutoff is to use only reports dated through the prior Sunday in Austin local time, subject to report date being an adequate availability proxy. Later revisions and backfilled geography can also differ from what was available at forecast time. Historical label eligibility should use a separate maturity cutoff so recent target weeks have adequate follow-up.

Proposed maturity is **90 calendar days after the target week ends**. The known nonnegative delay distribution reaches 98.76% by day 90 and 99.68% by day 365. For January through June 2024, coverage was 97.08% at 90 days and 99.19% at 365 days. Check 180- and 365-day sensitivity before adopting a freeze, especially for recent years. Under a 90-day freeze, count reports available by week end plus 90 days and use only evaluation weeks with verified follow-up through that date. No maturity filter is applied in this audit.

## C. Geographic missingness

Temporal rows include every exact-label target incident in scope. Valid CBG means an official GEOID match for the vintage. Austin-overlap candidate rows are a subset that could enter a city-wide panel after incident eligibility is confirmed. Blank CBGs and unmatched IDs stay in temporal counts and receive no spatial assignment.

| Vintage | Category | Temporal rows | Valid CBG | Missing CBG | Unmatched CBG | Austin-overlap candidates | Matched without overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2010 | All | 855,075 | 338,884 | 15,080 | 501,111 | 336,971 | 1,913 |
| 2010 | Theft | 638,350 | 246,550 | 11,722 | 380,078 | 245,188 | 1,362 |
| 2010 | Burglary | 131,121 | 57,528 | 1,974 | 71,619 | 57,191 | 337 |
| 2010 | Auto Theft | 62,434 | 24,906 | 876 | 36,652 | 24,718 | 188 |
| 2010 | Robbery | 23,170 | 9,900 | 508 | 12,762 | 9,874 | 26 |
| 2020 | All | 855,075 | 839,995 | 15,080 | 0 | 839,653 | 342 |
| 2020 | Theft | 638,350 | 626,628 | 11,722 | 0 | 626,364 | 264 |
| 2020 | Burglary | 131,121 | 129,147 | 1,974 | 0 | 129,105 | 42 |
| 2020 | Auto Theft | 62,434 | 61,558 | 876 | 0 | 61,524 | 34 |
| 2020 | Robbery | 23,170 | 22,662 | 508 | 0 | 22,660 | 2 |

## D. Proposed weekly panel

Use Monday through Sunday in America/Chicago based on local occurrence calendar dates. Treat source timestamps as local wall times for week assignment. The first week begins December 30, 2002 and includes only January 1–5 of the study period. Exclude that incomplete week from training. June 30, 2024 is a Sunday. The week ending that day can supply a target for the preceding week. Its own next-week outcome lies beyond the study period.

Define the CBG universe from the approved official vintage, Austin boundary and positive-area overlap rule, then verify data coverage and eligibility over time. Include eligible CBGs with zero observed target events even if they never occur in the extract. For CBGs that straddle the city boundary, require a documented incident-level city or jurisdiction rule. Historical changes in geography or coverage may require an eligibility interval or a harmonization method.

Build one row per eligible CBG and complete week. Fill zero only for eligible, covered CBG-weeks with no assignable events. Weeks without verified coverage remain unobserved. Missing or unmatched incidents must never create a synthetic CBG or justify a zero. The regression target is the combined count of the four categories in the next calendar week for the same eligible CBG.

## Recommendation and approvals

Prefer the **2020 Census vintage** for review because it has the highest number of study target rows in CBGs overlapping its Austin place boundary, using matched target rows as the next criterion. Accept the 48 prefix only for verified vintage matches. Approve the vintage and boundary policy, including unmatched and cross-boundary records, before adopting a spatial universe. Approve the 90-day maturity rule, the availability cutoff used for lagged features, and the handling of calendar-date disagreements before building a panel.

[CBG validation](../results/eda/cbg_vintage_validation.csv) · [Delay summary](../results/eda/reporting_delay_summary.csv) · [CBG missingness](../results/eda/cbg_missingness.csv)
