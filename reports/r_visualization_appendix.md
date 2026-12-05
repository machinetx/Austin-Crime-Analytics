# R exploratory analysis and spatial visualization appendix

The supplementary R module analyzes the same archived APD extract, four target categories and January 2003 through June 2024 occurrence window as the Python study. The delay and time plots describe eligible APD records across the extract. The maps restrict records to the 603 canonical 2020 Census Block Groups in Scenario A. [Reproduction instructions](../r/README.md)

## Reporting delay

The study cohort contained 855,075 target incidents. The archive had no missing or unparseable `Occurred Date` or `Report Date` among the four categories. One Theft record had a report date one day before occurrence. Its occurrence date and the timestamp's calendar date agree, so switching between those fields does not resolve the anomaly. It was excluded from both delay distributions and retained in occurrence-count analyses.

| Days from occurrence | Reports by threshold | Share of 855,074 usable delays |
| ---: | ---: | ---: |
| 30 | 827,828 | 96.81% |
| 60 | 839,680 | 98.20% |
| 90 | 844,503 | 98.76% |
| 180 | 849,529 | 99.35% |
| 365 | 852,350 | 99.68% |

The legacy audit measured delay from the timestamp's calendar date and required `Occurred Date` to be in the study window. Reapplying those rules gave **844,495 of 855,066**, or **98.763721%** by day 90, matching the published audit. Using `Occurred Date` yielded **98.763733%** because the eight records without a timestamp all had usable delays within 90 days. Same-day reporting was most common for Robbery (91.81%) and least common for Theft (50.34%). Burglary and Auto Theft were at 61.71% and 59.93%.

The individual 180-day share describes how quickly reports arrive. The modeling policy measures from the **end of the occurrence week**, includes reports through Sunday plus 180 days and admits the completed label at the following local midnight. The two percentages have different denominators and cutoff dates. [Legacy delay audit](02_preprocessing_decisions.md) · [Weekly label rules](03_weekly_panel_report.md)

[Histogram](../results/r_figures/delay_histogram.png) · [Category density](../results/r_figures/delay_density.png) · [ECDF](../results/r_figures/delay_ecdf.png) · [Threshold table](../results/r_tables/delay_thresholds.csv) · [Audit reconciliation](../results/r_tables/delay_audit_reconciliation.csv)

## Occurrence patterns

Friday recorded the most incidents overall (130,177), followed by Monday (124,473) and Saturday (123,063). Sunday had the fewest (114,540) overall and the most Robbery records (3,951). Friday led for Theft and Burglary, while Saturday led for Auto Theft.

The hourly heatmap uses **855,012** timestamps. Eight were missing, none were unparseable and 55 disagreed with `Occurred Date`. Noon was the most recorded clock hour overall (61,838) and led for Theft and Burglary. The highest count for Auto Theft and Robbery was at 22:00. Hour patterns can reflect recorded-time conventions.

The complete-year monthly averages show different peak months across categories. October led for Theft, December for Burglary and August for Auto Theft and Robbery. Summer had the highest pooled seasonal mean for Theft and Robbery, while autumn led for Burglary and Auto Theft. Summer led for Theft in 10 of the 21 complete years and for Robbery in 8. For Auto Theft, summer led in 9 years and autumn in 6, while their pooled totals differed by only 95 reports. The year-over-year plot uses January–June for every year to compare the partial 2024 observation period on equal terms. [Seasonal counts and annual peaks](../results/r_tables/temporal_seasonal_counts.csv)

[Hour and weekday](../results/r_figures/temporal_hour_weekday.png) · [Monthly time series](../results/r_figures/temporal_monthly.png) · [Year-over-year comparison](../results/r_figures/temporal_year_over_year.png) · [Seasonal distribution](../results/r_figures/temporal_seasonal.png) · [Timestamp quality](../results/r_tables/temporal_timestamp_quality.csv)

## Spatial distribution

The 603 Scenario A CBGs contained **816,244** target incidents. Theft accounted for 609,069, Burglary for 125,179, Auto Theft for 59,713 and Robbery for 22,283. The median CBG had 991 reports, and the largest total was 13,246. Of the 855,075 in-scope records, 15,080 lacked a CBG and 23,751 matched a 2020 CBG outside Scenario A. There were no unmatched nonblank IDs.

All 1,122 occurrence weeks passed the citywide source-activity proxy, including the partial opening week. The weekly averages use the 1,121 complete covered weeks and exclude the 555 incidents in that opening week. Historical periods contribute 339,016 incidents in 2003–2010, 257,976 in 2011–2017 and 219,252 in 2018–June 2024. The historical maps use mean monthly counts to account for periods of 96, 84 and 78 months, respectively. All periods use fixed 2020 boundaries.

These descriptions reflect recorded incidents, geographic assignment and the archive's coverage. The maps use full eligible CBG polygons, including areas beyond the Austin place boundary. They show the spatial distribution of reported counts without population adjustment or a hotspot significance test.

[All categories](../results/r_figures/spatial_all.png) · [Theft](../results/r_figures/spatial_theft.png) · [Burglary](../results/r_figures/spatial_burglary.png) · [Auto Theft](../results/r_figures/spatial_auto_theft.png) · [Robbery](../results/r_figures/spatial_robbery.png) · [Average weekly counts](../results/r_figures/spatial_weekly_average.png) · [Historical comparison](../results/r_figures/spatial_historical.png) · [CBG counts and weekly means](../results/r_tables/spatial_cbg_counts.csv)

