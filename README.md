# Austin Spatiotemporal Crime Prediction

Forecast the number of Theft, Burglary, Auto Theft and Robbery reports occurring in each Austin Census Block Group (CBG) during a Monday–Sunday week. The project compares historical benchmarks, statistical models, tree ensembles and PyTorch networks using only information available before each forecast.

The primary test covers **603 CBGs, 208 weeks and 125,424 forecasts**. MLP–MSE recorded the lowest MAE, while XGBoost had the lowest RMSE and Poisson deviance. The paired bootstrap did not distinguish the neural MAE differences from zero. [Final research report](reports/final_project_report.md)

## Research questions

1. How much do statistical, machine learning and deep learning models improve on historical averages?
2. Does a neural model produce a reliable improvement over XGBoost on the same forecast observations?
3. How much do longer histories, calendar indicators and spatial features contribute?
4. Do conclusions persist under different Census eligibility rules and reporting-maturity cutoffs?

## Data and pipeline

The archive contains **2,689,561** incident rows from the Austin Police Department Crime Reports table. The study uses occurrence dates from January 2003 through June 2024. Official 2020 Census TIGER/Line files establish the CBG geography and the Austin place boundary. The study distinguishes Austin representative-point eligibility from any positive polygon overlap. [City of Austin Crime Reports](https://data.austintexas.gov/Public-Safety/Crime-Reports/fdj4-gpfu) · [U.S. Census Texas block group metadata](https://catalog.data.gov/dataset/tiger-line-shapefile-2020-state-texas-block-groups) · [Data acquisition and hashes](data/README.md)

The proposed GitHub release excludes the raw APD CSV, Census ZIPs, row-level artifacts, sequence arrays and model weights. Export the full APD table as CSV from the source portal and follow the data guide for its filename, schema and checksum. A newer export supports a replication study with potentially different counts. Exact historical reproduction requires the archived APD CSV and matching Census files.

The workflow audits the incident records, validates CBG identifiers, builds weekly panels and reconstructs prior information from reporting dates. All same-week outcomes are held apart from predictors. The training gate admits labels only after the 180-day reporting window has closed. Models refit on expanding history at the first Monday of each test quarter.

![Research pipeline from source audit to paired evaluation](results/figures/figure_01_research_pipeline.png)

## Models and primary test results

The benchmarks use zero, last week, the four-week average and the same week 52 weeks earlier. The statistical model is a regularized Poisson GLM. The tree models use a Poisson-split random forest and XGBoost. The neural models are a tabular MLP with learned CBG embeddings and a causal 1D CNN over 52 weeks of category counts. Each neural architecture was tested with MSE and Poisson NLL.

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

Primary cohort: Scenario A with 180-day maturity, July 6, 2020 through June 24, 2024 forecast origins. [Final comparison CSV](results/metrics/final_model_comparison.csv)

## Main findings

- XGBoost reduced MAE by **2.4%** and MLP–MSE by **2.6%** relative to the four-week benchmark.
- The MLP–MSE minus XGBoost MAE difference was **−0.00212**, with a paired 95% interval of **[−0.00622, +0.00179]**. XGBoost's RMSE advantage over MLP–MSE and CNN–Poisson persisted with geographic clustering and multiplicity adjustment. [Bootstrap results](results/metrics/bootstrap_significance.csv)
- The history-only XGBoost MAE improved from **0.8857** with a four-week maximum to **0.8130** with 52 weeks. Calendar and spatial features slightly improved RMSE and Poisson deviance when added together in the frozen-setting ablation.
- The lowest observed MAE depended on the geographic and maturity cohort. Reporting gaps and cross-boundary CBGs limit the interpretation of citywide counts. [Robustness results](results/metrics/final_robustness_comparison.csv)

![Mean absolute error, root mean squared error and Poisson deviance for all models](results/figures/figure_03_model_comparison.png)

![Nominal paired confidence intervals for MAE and RMSE](results/figures/figure_07_bootstrap_intervals.png)

### Additional research figures

<details>
<summary>Annual reported crime counts, with 2024 shown as a partial year</summary>

![Annual reported crime counts, with 2024 shown as a partial year](results/figures/figure_02_annual_crime_distribution.png)

</details>

<details>
<summary>Annual test performance by model</summary>

![Annual test performance by model](results/figures/figure_04_annual_test_performance.png)

</details>

<details>
<summary>Aggregate XGBoost feature importance from TreeSHAP</summary>

![Aggregate XGBoost feature importance from TreeSHAP](results/figures/figure_05_xgboost_shap.png)

</details>

<details>
<summary>XGBoost feature ablation results</summary>

![XGBoost feature ablation results](results/figures/figure_06_feature_ablation.png)

</details>

<details>
<summary>Aggregated distribution of XGBoost and MLP predictions</summary>

![Aggregated distribution of XGBoost and MLP predictions](results/figures/figure_08_prediction_distribution.png)

</details>

## R Exploratory Data Analysis and Spatial Visualization

The R module complements the Python modeling pipeline with reporting-delay analysis, temporal patterns and maps of reported incidents across the 603 Scenario A Census Block Groups. Run `Rscript --vanilla r/run_all.R` from the project root after installing the R packages and locating the archived inputs. [R setup and reproduction](r/README.md) · [Visualization appendix](reports/r_visualization_appendix.md)

[Reporting delay ECDF](results/r_figures/delay_ecdf.png) · [Occurrence hour and weekday](results/r_figures/temporal_hour_weekday.png) · [Scenario A incident counts](results/r_figures/spatial_all.png) · [Historical spatial comparison](results/r_figures/spatial_historical.png)

## Repository structure

```text
data/              Source acquisition and checksums
scripts/           Numbered audit, modeling, inference and figure pipeline
models/            Frozen traditional-model settings (JSON)
results/metrics/    Aggregate comparisons and bootstrap intervals
results/figures/    Publication figures
reports/           Research, reproducibility and career material
tests/             Read-only release checks
```

## Installation and reproduction

Use Python **3.13.9**. Create the Conda environment from [environment.yml](environment.yml), or create a virtual environment and install the pinned [requirements](requirements.txt).

```bash
conda env create -f environment.yml
conda activate austin-crime-prediction
python -B -m unittest discover -s tests -v
```

Acquire the APD extract and Census ZIP files before building. The [reproduction guide](reports/reproduction.md) gives the full command sequence, including training stages, seeds, GPU setup and output locations. The [completion checklist](reports/final_completion_checklist.md) distinguishes locally verified artifacts from excluded inputs and checkpoints.

The three JSON files in `models/` record frozen traditional-model settings for refitting. The fitted traditional estimators and PyTorch checkpoints are local artifacts excluded by `.gitignore`. A public checkout needs to generate those files to run checkpoint-dependent checks.

- **Public checkout.** The rendered figures and aggregate tables are available without downloading the source data. The read-only tests skip four checks that need local inputs or artifacts.
- **Verified locally.** All seven archived-artifact checks passed, including loading 224 saved models and reconciling saved forecasts with the aggregate metrics. An earlier local audit also rebuilt the occurrence panel, features and labels against the archives.
- **Fresh-environment training.** A full installation and retraining run from source to figures remains unverified. Exact historical reproduction requires the archived APD extract and matching Census ZIPs. A current APD export with a different checksum is a replication dataset.

[Public release audit](reports/github_release_audit.md)

## Limitations

The target measures reported crime and depends on reporting, record revisions and geographic assignment. Approval of a CBG polygon does not establish the exact city location of an individual incident. The right-censored target and report-date availability proxy are retrospective approximations. Predictive feature importance does not identify causal relationships, and results concern one city and evaluation period. [Limitations and future work](reports/09_limitations_and_future_work.md)
