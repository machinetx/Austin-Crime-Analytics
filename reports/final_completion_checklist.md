# Final completion checklist

## Completed

- [x] Created a GitHub landing page, final research report, career materials and eight static publication figures.
- [x] Added pinned requirements, a Conda entry point, source acquisition hashes and a relative-path reproduction guide.
- [x] Preserved the source CSV, previous reports, predictions and weights. The previous README is retained locally as README.phase6.md.
- [x] Repaired the standalone interpretation note's relative links and updated the generation code for links in the traditional report.
- [x] Added automated checks for syntax, paths, figures, metrics, keys, as-of cutoffs, maturity and model files.
- [x] Updated the final report title and abstract to describe the selected crime categories.
- [x] Checked Phase 3 source code and documented geographic eligibility, coverage, zero-count handling and modeling exclusions.
- [x] Distinguished the verified local results from a fresh-environment training run and clarified which files are in the planned public repository.

## Audit findings and remaining issues

The Austin folder is a standalone project within a larger workspace. It had no Git metadata at inspection. Existing numbered scripts 01–16 reflect distinct stages, and their source fingerprints were unique. Unused imports were removed from the panel and baseline scripts. Reproduction, tests, dependency manifests and a publication-specific ignore list were missing before this phase.

The Phase 1 historical environment table contains private workstation paths. The local-only report remains preserved and is excluded from the publication set. Reports 05 and 07, and the standalone importance note, are also local-only because they link to intermediate artifacts excluded by the publication rules. Public analyses retain their aggregate tables and figures. Newly added documentation uses project-relative paths.

The consolidated-environment rebuild exposed a week-key assertion that treated Parquet microsecond and nanosecond dtypes as different even when dates matched. The assertion now compares dates at a common resolution and checks GEOID order separately. The rebuilt features and labels matched the archived values after the correction.

The APD source portal is live. Exact historical reproduction requires the archived APD CSV and matching Census files. The preserved local copy and all four official Census ZIPs are available in this workspace. The planned public repository excludes raw data, Census ZIPs, row-level artifacts, sequence arrays and model weights. Its `models/` directory contains only the frozen traditional-model settings in JSON.

Local verification covered the archived data, saved models and predictions. A complete training run in a freshly installed environment has yet to be performed. The original geographic runs used a different pandas and NumPy combination from the modeling runs. The supplied configuration consolidates around the modeling versions and allows environment-level variation.

Publication still requires the user's approval and a chosen GitHub destination. No remote was configured or contacted for publishing.

## Verification results

| Check | Observed result |
| --- | --- |
| Syntax and duplicate scripts | All 17 numbered scripts and the unit test file compiled in memory; source fingerprints were unique |
| Archived inputs | APD CSV and all four Census ZIPs matched their recorded SHA-256 values |
| Weekly data | All 776,424 rows of each occurrence, as-of feature and label Parquet were rebuilt in memory and reconciled to the archives |
| Feature and label timing | Four raw incident reconstructions matched stored lag and rolling features; Monday keys and maturity dates passed |
| Checkpoint readability | 160 traditional estimators and 64 PyTorch checkpoints loaded successfully |
| Forecast reconciliation | Prediction keys, count targets and all three overall metrics matched for the common 125,424 primary test rows |
| Tables, links and figures | README and final report tables matched the saved CSV; relative links resolved; all eight publication figures rendered and were visually reviewed |
| Local test suite | All seven checks passed on the final-review rerun with the archived artifacts present |
| Simulated Git publication | 107 candidate files, about 7.65 MiB; no raw CSV, Census ZIP, row-level Parquet, sequence tensor or model weight |
| Simulated public checkout | Three checks passed on the final-review rerun. Four input- or artifact-dependent checks skipped as documented |

## Reproduction commands

Use Python 3.13.9 and the pinned environment. Follow the [data acquisition guide](../data/README.md) and the [full execution order](reproduction.md).

```bash
conda env create -f environment.yml
conda activate austin-crime-prediction
python -B -m unittest discover -s tests -v
```

With the archived local artifacts, set AUSTIN_REQUIRE_LOCAL_ARTIFACTS=1 before invoking the test command. To rebuild publication figures after materializing saved metrics and predictions, run `python scripts/17_publication_figures.py`. The [final report](final_project_report.md) and [README](../README.md) are based on the archived experimental results.
