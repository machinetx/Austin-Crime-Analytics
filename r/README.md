# R exploratory data analysis and spatial visualization

This module describes reporting delays, occurrence patterns and the spatial distribution of four APD crime categories. It is a read-only companion to the Python study and writes aggregate CSVs and 300 DPI PNGs to dedicated R output folders.

## Inputs

- Use the archived `Crime_Reports_20261203.csv` and official `data/geography/tl_2020_48_bg.zip` and `data/geography/tl_2020_48_place.zip`. Acquisition instructions and SHA-256 checksums are in the [data guide](../data/README.md). Keep the archive and geographic files local and leave the Census archives zipped.
- The module reads only `Category Description`, `Occurred Date`, `Report Date`, `Occurred Date Time` and `Census Block Group` from the APD file. It reads the archive once per run of `run_all.R`. The archived source is required because the processed weekly panel lacks clock hours and the dates necessary for the incident-level delay audit.
- Scenario A membership comes from the distinct XGBoost CBG keys in the [published CBG comparison](../results/metrics/cbg_comparison.csv). These keys are from the common primary test cohort with all 603 eligible CBGs and 208 forecasts per CBG. The script joins them as 12-digit character GEOIDs to the official layer and reconciles incident counts to the [geographic audit](../results/eda/geographic_rule_comparison.csv). It reads the [reporting delay audit](../results/eda/reporting_delay_summary.csv) to reconcile the published delay statistic.
- You can point `AUSTIN_DATA_ROOT` to a separate local data directory with the same layout. It is resolved from the working directory. For example, use `$env:AUSTIN_DATA_ROOT = "../local-study"` in PowerShell or `export AUSTIN_DATA_ROOT=../local-study` in a POSIX shell. Figures and tables are always written under the current project root.

## Dependencies and execution

Use R 4.2 or newer. Required packages are **data.table, dplyr, tidyr, lubridate, ggplot2, scales and sf**. Use your R user library or a dedicated project library. The `sf` package requires GDAL, GEOS and PROJ when built from source. Windows users can use CRAN binaries.

The published R outputs were generated with R 4.6.2, data.table 1.18.6.1, dplyr 1.2.1, tidyr 1.3.2, lubridate 1.9.5, ggplot2 4.0.5, scales 1.4.0 and sf 1.1.4.

```r
dir.create(".r-env", showWarnings = FALSE)
install.packages(
  c("data.table", "dplyr", "tidyr", "lubridate", "ggplot2", "scales", "sf"),
  lib = ".r-env",
  repos = "https://cran.r-project.org"
)
```

If you installed into `.r-env`, set `R_LIBS_USER` before running. Use `$env:R_LIBS_USER = (Resolve-Path ".r-env").Path` in PowerShell or `export R_LIBS_USER="$PWD/.r-env"` in a POSIX shell.

On Windows, if R or a native package fails to open a path containing non-ASCII characters, use an ASCII path for the R installation and user library and a UTF-8 locale. For example, set `$env:LC_ALL = "English_United States.utf8"` in PowerShell before starting R.

From the project root, run all analyses or a single script.

```sh
Rscript --vanilla r/run_all.R
Rscript --vanilla r/01_report_delay_analysis.R
Rscript --vanilla r/02_temporal_patterns.R
Rscript --vanilla r/03_spatial_visualization.R
```

## Conventions and outputs

| Script | Figures in `results/r_figures/` | Tables in `results/r_tables/` |
| --- | --- | --- |
| Reporting delay | Histogram, category density and ECDF with policy references at 90, 180 and 365 days | Archive and study date quality, thresholds by method and category, negative-delay diagnostics and published-audit reconciliation |
| Temporal patterns | Category panels for weekday and hour, monthly series, matched January–June year-over-year counts and seasonal means | Timestamp usability, weekday and hourly counts, monthly and annual counts, seasonal means and calendar-month profile |
| Spatial visualization | Overall and four category count maps, mean weekly counts and three historical periods with a shared monthly-count scale | Geographic join quality, complete-week coverage calendar, CBG incident counts and covered-week means, and historical counts by CBG |

The study covers January 2003 through June 2024 by `Occurred Date`. Delay calculations exclude missing or negative delays and allow reports after June 2024. The legacy comparison uses the local calendar date in `Occurred Date Time`. Hourly summaries require a valid recorded local clock time and agreement with `Occurred Date`. Calendar summaries retain records with a usable date even when the timestamp is missing or disagrees. Seasonal profiles use complete calendar years from 2003 through 2023.

Spatial occurrence counts use the weekly panel's exact category matching and retain observed APD records regardless of reporting delay. The weekly mean divides incidents in complete covered weeks by the corresponding number of weeks, including zero-count CBG-weeks. The coverage proxy checks that every in-scope day had both occurrence and report activity across all archive records. Historical maps divide each period's count by its observed months. See the [visualization appendix](../reports/r_visualization_appendix.md) for results and figure links.

## Limitations

The archive reflects reported and administratively classified records. Clock times can be rounded or recorded as defaults. Changes in coverage, reporting and classification can affect comparisons. The fixed 2020 geography spans historical boundary changes and maps whole eligible CBGs, including portions outside Austin. The citywide coverage proxy cannot establish complete reporting within each block group. The maps show reported counts without population adjustment or spatial significance testing.

