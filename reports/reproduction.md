# Reproduction guide

Run commands from the project root. Completed outputs already in a local research checkout are evidence for the archived run. Run the build and training commands in a fresh copy to preserve them. Start with the [data acquisition and SHA-256 manifest](../data/README.md).

## What has been verified

- The public-file checks verify source syntax, local documentation links, rendered figures and published tables. A public-only checkout skips four tests that require excluded files.
- Archived local-artifact checks verify source checksums, as-of features, panel and label integrity, checkpoint readability and the reconciliation of saved forecasts against aggregate metrics. The previous local audit also rebuilt the occurrence panel, features and labels in memory.
- A full dependency installation and end-to-end retraining in a clean environment have not been verified. A current APD export with a different SHA-256 is a replication dataset. To reproduce the archived values, use the exact APD CSV and all four matching Census archives.

## Environment

The archived runs used Python 3.13.9 on Windows. The statistical and learning stages used pandas 2.3.3 and NumPy 2.4.6. The geographic stages originally used pandas 3.1.2 and NumPy 2.5.5 alongside the GeoPandas, Pyogrio, PyProj and Shapely versions pinned in requirements.txt. The supplied environment consolidates the stages around the modeling versions. The publication audit used those versions with the pinned geographic packages to rebuild the occurrence panel, as-of features, and maturity labels in memory and compare them with the archived files. The environment files specify direct dependency versions. Transitive dependencies and GPU wheel builds are resolved at installation. Run `python -m pip check` after creating the environment.

Use one of these environment setup routes.

```bash
conda env create -f environment.yml
conda activate austin-crime-prediction
```

```bash
python -m venv .venv
# Activate .venv first. Windows PowerShell uses .venv\Scripts\Activate.ps1.
# macOS or Linux uses source .venv/bin/activate.
python -m pip install -r requirements.txt
```

PyTorch checkpoint training used version 2.11.0 with CUDA 12.8 and bfloat16 on a supported GPU. CPU execution is available from the same code. Select a supported PyTorch distribution for the platform. Numerical results and timings can vary across CPU/GPU backends and package builds. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

The established training and interpretation seed is **42**. The final bootstrap uses **20260424**, with 10,000 replicates per design. `AUSTIN_ML_JOBS` controls tree estimator workers. Phase 4 and Phase 5 settings and epochs are selected on validation and reused in Phase 6.

## Execution order

Use a separate writable build copy. The commands overwrite generated outputs, and script 16 rewrites the root README and two analysis reports. Keep the reviewed release source and published tables separate from a replication build.

### Data engineering and validation

```bash
python scripts/01_data_audit.py
python scripts/02_preprocessing_decision_audit.py
python scripts/03_build_weekly_panel.py
python scripts/04_build_asof_features.py
python scripts/05_prepare_modeling_data.py
```

Scripts 01–04 also accept `--input` for a local CSV. Scripts 05, 12 and the checks read the default filename shown in the data guide. Keep the same source file at that path for a complete run.

### Traditional baselines, tuning, and quarterly fits

```bash
python scripts/06_train_baselines.py
python scripts/07_train_poisson.py --stage tune
python scripts/08_train_random_forest.py --stage tune
python scripts/09_train_xgboost.py --stage tune
python scripts/07_train_poisson.py --stage test
python scripts/08_train_random_forest.py --stage test
python scripts/09_train_xgboost.py --stage test
python scripts/07_train_poisson.py --stage test --maturity 365
python scripts/08_train_random_forest.py --stage test --maturity 365
python scripts/11_feature_interpretation.py
python scripts/10_model_evaluation.py
```

### Audit and neural models

```bash
python scripts/12_prepare_dl_data.py
python scripts/13_train_mlp.py --stage tune
python scripts/14_train_cnn.py --stage tune
python scripts/13_train_mlp.py --stage test
python scripts/14_train_cnn.py --stage test
python scripts/13_train_mlp.py --stage summarize
```

### Sensitivity, inference, and publication figures

```bash
python scripts/15_final_robustness.py --window 4
python scripts/15_final_robustness.py --window 13
python scripts/15_final_robustness.py --window 26
python scripts/15_final_robustness.py --sensitivity B180
python scripts/15_final_robustness.py --sensitivity A365
python scripts/16_final_research_analysis.py
python scripts/17_publication_figures.py
python -B -m unittest discover -s tests -v
```

The first seven publication figures use documentation or saved aggregates. Figure 8 also reads the local XGBoost and MLP prediction Parquets. The figure script generates the full set in one invocation. A public clone can display all eight rendered figures.

## Expected local outputs

| Output | Destination |
| --- | --- |
| Data audits and all research reports | reports/ |
| Geographic and temporal diagnostics | results/eda/ |
| Weekly occurrence, as-of features, and separate mature labels | results/processed/ |
| Tabular tensors, sequence arrays, and neural run logs | results/deep_learning/ |
| Saved trainable estimators and neural checkpoints | models/ |
| CBG-week-level test forecasts | results/predictions/ |
| Fixed-setting sensitivity reruns | results/phase6/ |
| Model comparison, ablations, bootstraps, and annual breakdowns | results/metrics/ |
| Aggregate and local per-row feature interpretation | results/feature_importance/ and results/shap/ |
| Publication-ready PNGs | results/figures/ |

On a full local build set `AUSTIN_REQUIRE_LOCAL_ARTIFACTS=1` before running the unittest command. Use `$env:AUSTIN_REQUIRE_LOCAL_ARTIFACTS = '1'` in PowerShell or `export AUSTIN_REQUIRE_LOCAL_ARTIFACTS=1` in Bash. The archived checks require the exact hashes and archived data and model shapes. Adding local artifacts may activate archived checks even without the environment flag. For a fresh export with a different hash, validate the public snapshot separately and document the replication differences in the build copy.
