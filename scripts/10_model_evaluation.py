"""Reconcile forecast keys and score all model, ablation and sensitivity results."""

from importlib import import_module

import numpy as np
import pandas as pd
from scipy.special import xlogy

protocol = import_module("06_train_baselines")
spec = protocol.data_spec
EXPECTED = {"poisson_main_A_180", "random_forest_main_A_180", "xgboost_main_A_180", "baselines",
            "xgboost_ablation_a_A_180", "xgboost_ablation_b_A_180", "xgboost_ablation_c_A_180",
            "xgboost_geography_B_180", "xgboost_maturity_A_365", "poisson_maturity_A_365",
            "random_forest_maturity_A_365"}


def reconcile(frame):
    models = ["experiment", "model"]
    for (scenario, maturity), group in frame.groupby(["scenario", "maturity_days"]):
        source = spec.load_data(scenario, int(maturity))
        expected = source.loc[source["week_start"].between(spec.TEST_START, spec.TEST_STOP, inclusive="left")]
        expected = expected.set_index(spec.KEY)["target"].sort_index()
        for _, block in group.groupby(models):
            observed = block.set_index(spec.KEY)["target"].sort_index()
            assert observed.index.is_unique and observed.index.equals(expected.index)
            np.testing.assert_array_equal(observed, expected)
    assert frame["prediction"].ge(0).all() and np.isfinite(frame["prediction"]).all()
    a = frame.loc[frame["scenario"].eq("A") & frame["model"].eq("last_week_naive")]
    primary_keys = pd.MultiIndex.from_frame(a.loc[a["maturity_days"].eq(180), spec.KEY]).sort_values()
    sensitivity_keys = pd.MultiIndex.from_frame(a.loc[a["maturity_days"].eq(365), spec.KEY]).sort_values()
    assert primary_keys.equals(sensitivity_keys)
    error = frame["prediction"] - frame["target"]
    mean = frame["prediction"].clip(lower=1e-6)
    frame = frame.assign(absolute_error=error.abs(), squared_error=error ** 2,
                         poisson_deviance=2 * (xlogy(frame["target"], frame["target"] / mean)
                                               - frame["target"] + mean))
    frame["year"] = frame["week_start"].dt.year
    frame["target_range"] = pd.cut(frame["target"], [-1, 0, 1, 3, 7, np.inf],
                                   labels=["0", "1", "2–3", "4–7", "8+"]).astype("string")
    frame["zero_status"] = np.where(frame["target"].eq(0), "zero", "nonzero")
    return frame


def score(frame, grouping):
    result = frame.groupby(grouping, sort=True, observed=True).agg(
        n=("target", "size"), observed_mean=("target", "mean"), predicted_mean=("prediction", "mean"),
        mae=("absolute_error", "mean"), mean_squared_error=("squared_error", "mean"),
        poisson_deviance=("poisson_deviance", "mean"),
    ).reset_index()
    result["rmse"] = np.sqrt(result.pop("mean_squared_error"))
    return result


def primary_breakdown(frame):
    main = frame.loc[frame["scenario"].eq("A") & frame["maturity_days"].eq(180) &
                     frame["experiment"].isin(["baseline", "main"])]
    parts = []
    for name, column in (("overall", None), ("year", "year"), ("cbg", "geoid"),
                         ("target_count_range", "target_range"), ("zero_status", "zero_status")):
        grouping = ["model"] if column is None else ["model", column]
        subset = score(main, grouping)
        if column is None:
            subset["stratum"] = "all"
        else:
            subset["stratum"] = subset.pop(column).astype(str)
        subset["breakdown"] = name
        parts.append(subset)
    result = pd.concat(parts, ignore_index=True)
    for baseline in protocol.BASELINES:
        fields = ["mae", "rmse", "poisson_deviance"]
        ref = result.loc[result["model"].eq(baseline), ["breakdown", "stratum", *fields]].set_index(
            ["breakdown", "stratum"])
        for metric in fields:
            result[f"{metric}_minus_{baseline}"] = result[metric] - result.set_index(
                ["breakdown", "stratum"]).index.map(ref[metric])
    return result


def report(primary, ablation, sensitivity, maturity, fit_logs, usage):
    overall = primary.loc[primary["breakdown"].eq("overall")].sort_values("mae")
    winner = overall.iloc[0]
    baseline = overall.loc[overall["model"].isin(protocol.BASELINES)].iloc[0]
    spatial = ablation.set_index("experiment")
    incremental = spatial.loc["ablation_d", "mae"] - spatial.loc["ablation_a", "mae"]
    temporal_change = spatial.loc["ablation_b", "mae"] - spatial.loc["ablation_a", "mae"]
    spatial_change = spatial.loc["ablation_c", "mae"] - spatial.loc["ablation_a", "mae"]
    dispersion = fit_logs.loc[fit_logs["model"].eq("poisson"), "pearson_dispersion"]
    fit_summary = fit_logs.groupby(["model", "experiment", "scenario", "maturity_days"]).agg(
        fits=("fit_seconds", "size"), fit_seconds=("fit_seconds", "sum"),
        peak_rss_mib=("peak_rss_mib", "max")).reset_index()
    importance = spec.ROOT / "results" / "feature_importance" / "interpretation_notes.md"
    columns = ["model", "n", "mae", "rmse", "poisson_deviance"]
    def view(frame, fields):
        return spec.table(fields, list(frame[fields].round(5).itertuples(index=False, name=None)))

    tuning = pd.concat([pd.read_csv(spec.METRICS / f"{name}_validation_tuning.csv")
                        for name in ("poisson", "random_forest", "xgboost")], ignore_index=True)
    validation_best = tuning.sort_values("validation_mae").groupby("model", sort=True).head(1)
    objectives = tuning.loc[tuning["model"].eq("xgboost")].copy()
    objectives["objective"] = objectives["effective_parameters"].str.extract(
        r'"objective": "([^"]+)"', expand=False)
    objectives = objectives.sort_values("validation_mae").groupby("objective", sort=True).head(1)
    poisson_iters = fit_logs.loc[fit_logs["model"].eq("poisson"), "optimizer_iterations"]
    maxed = int(poisson_iters.eq(400).sum())
    baseline_resources = pd.read_csv(spec.METRICS / "baseline_resources.csv").iloc[0]
    year_scores = primary.loc[primary["breakdown"].eq("year") &
                              primary["model"].isin([winner["model"], baseline["model"]])]
    lines = [
        "# Austin traditional machine learning results",
        "## Primary final test",
        f"Scenario A, 180-day labels, July 6, 2020 through June 24, 2024 forecast origins. "
        f"All six methods score the same {int(winner['n']):,} CBG-week observations. "
        f"**{winner['model']}** has the lowest test MAE ({winner['mae']:.4f}), "
        f"and **{baseline['model']}** has the lowest baseline MAE ({baseline['mae']:.4f}).",
        view(overall, columns),
        "The detailed comparison gives MAE, RMSE and Poisson deviance by test year, CBG, true count range, "
        "and zero versus nonzero outcome. It also gives each model's metric minus each baseline's metric "
        "on the same rows. A negative difference favors the model. For Poisson deviance only, zero forecasts "
        "are floored at 1e-6, so positive outcomes with a zero forecast receive a large penalty.",
        view(year_scores, ["stratum", *columns]),
        "## Training and model selection",
        "Validation models were fit once at the first validation origin. Validation MAE selected all configurations "
        "before final test scoring. XGBoost compared squared error and Poisson objectives, with early stopping on "
        "validation only. Its selected tree count was frozen for subsequent refits. The search uses four Poisson "
        "regularization values, four random forest configurations and six XGBoost objective/configuration combinations. "
        "The random forest uses Poisson splitting with an 80,000-row bootstrap per tree from the available training pool.",
        view(validation_best, ["model", "validation_rows", "validation_mae", "effective_parameters"]),
        "The best settings for each XGBoost objective had the following validation MAE.",
        view(objectives, ["objective", "validation_mae"]),
        "Poisson regression uses log1p-transformed count histories, standardized numeric predictors and one-hot CBGs. "
        "An untransformed Poisson specification produced extreme validation predictions and was revised during "
        "validation before the test set was scored. The tree models use numeric "
        "spatial attributes, including representative coordinates, area, and overlap, as location predictors. "
        f"The Poisson Pearson dispersion estimate (sum of squared Pearson residuals divided by training rows) "
        f"ranges from {dispersion.min():.2f} to {dispersion.max():.2f} across refits. "
        "Values above one indicate residual variance above the fitted Poisson mean. This is a diagnostic for "
        f"a regularized model and does not supply a formal dispersion test. {maxed} quarterly Poisson "
        "fits reached the 400-iteration cap.",
        "Every test quarter uses a new model fit on an expanding sample gated by label maturity at that quarter's "
        "first Monday. Fitted models, frozen configurations, validation candidates and maturity audit logs are saved.",
        "## XGBoost feature ablation",
        "A uses history, B adds temporal variables, C adds spatial variables, and D adds both. "
        "All variants reuse the full model's frozen settings and exactly the same chronological observations. "
        f"Against history alone, temporal features change MAE by {temporal_change:+.5f}, spatial features by "
        f"{spatial_change:+.5f}, and the two groups together by {incremental:+.5f}.",
        view(ablation, ["experiment", *columns]),
        "## Geography sensitivity",
        "Scenario A includes 603 representative-point CBGs. Scenario B includes 692 positive-overlap CBGs. "
        "The scores describe their separate geographic populations. Differences can reflect the added CBGs and "
        "their different count distribution. Individual incidents in cross-boundary CBGs remain unverified.",
        view(sensitivity, ["scenario", *columns]),
        "## Label maturity sensitivity",
        "Scenario A uses the same origins and keys for 180- and 365-day labels. Greater maturity changes both "
        "scored counts and the number of labels available at each fit. All model settings are held fixed. "
        "Baseline predictors use the same report-availability cutoff in both comparisons.",
        view(maturity, ["maturity_days", *columns]),
        "## Feature interpretation",
        interpretation_text(importance),
        "## Runtime and process memory",
        "Fit times exclude file loading, predictions and serialization. Peak process RSS is sampled every "
        "50 milliseconds and includes loaded data. The table sums fit durations across quarterly refits "
        "and shows the largest sampled RSS within each run.",
        view(fit_summary, list(fit_summary.columns)),
        f"Validation candidate fits took {tuning['fit_seconds'].sum():.1f} summed seconds with a "
        f"maximum sampled process RSS of {tuning['peak_rss_mib'].max():.0f} MiB. "
        f"Baseline generation took {baseline_resources['seconds']:.1f} seconds "
        f"with sampled peak process RSS {baseline_resources['peak_rss_mib']:.0f} MiB. "
        "Concurrent processes can overlap in wall time.",
        f"Prediction reconciliation and metric computation took {usage.seconds:.1f} seconds "
        f"with a sampled process RSS peak of {usage.peak_mib:.0f} MiB.",
        "## Reproduction",
        "Run script 05, then scripts 07, 08 and 09 with --stage tune. After all three configurations are "
        "frozen, run script 06 and scripts 07, 08 and 09 with --stage test. Repeat scripts 07 and 08 with "
        "--stage test --maturity 365. Script 09 runs the full model, all ablations and both sensitivity fits by "
        "default. Run script 11 for interpretation and script 10 to regenerate the comparison and this report. "
        "The optional --workers flag for script 07 parallelizes independent quarters without changing their "
        "training data or settings. AUSTIN_ML_JOBS controls estimator CPU threads. Fitting logs include the "
        "actual dates, sample sizes, selected parameters and per-fit resource measurements.",
        "## Outputs",
        "[Modeling data validation](04_modeling_data_validation.md) · "
        "[Model comparison and breakdowns](../results/metrics/traditional_ml_comparison.csv) · "
        "[Ablations](../results/metrics/ablation_results.csv) · "
        "[Geography](../results/metrics/geographic_sensitivity.csv) · "
        "[Maturity](../results/metrics/maturity_sensitivity.csv)",
    ]
    (spec.REPORTS / "05_traditional_ml_results.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def interpretation_text(path):
    if not path.exists():
        raise RuntimeError("Run script 11 before generating the final report.")
    return (path.read_text(encoding="utf-8").strip()
            .replace("](built_in_importance.csv)", "](../results/feature_importance/built_in_importance.csv)")
            .replace("](permutation_importance.csv)", "](../results/feature_importance/permutation_importance.csv)")
            .replace("](../shap/", "](../results/shap/"))


def main():
    with protocol.ResourceMeasurement() as usage:
        frames = [pd.read_parquet(spec.PREDICTIONS / f"{name}.parquet") for name in sorted(EXPECTED)]
        frame = reconcile(pd.concat(frames, ignore_index=True))
        primary = primary_breakdown(frame)
        primary.to_csv(spec.METRICS / "traditional_ml_comparison.csv", index=False)
        xgb = frame["model"].eq("xgboost")
        baseline = frame["experiment"].eq("baseline")
        ablation = score(frame.loc[xgb & frame["scenario"].eq("A") & frame["maturity_days"].eq(180)],
                         ["experiment", "model"])
        ablation["experiment"] = ablation["experiment"].replace({"main": "ablation_d"})
        ablation = ablation.sort_values("experiment")
        ablation.to_csv(spec.METRICS / "ablation_results.csv", index=False)
        sensitivity = score(frame.loc[frame["maturity_days"].eq(180) &
                                      (baseline | (xgb & frame["experiment"].isin(["main", "geography"])))],
                            ["scenario", "model"])
        sensitivity.to_csv(spec.METRICS / "geographic_sensitivity.csv", index=False)
        maturity = score(frame.loc[frame["scenario"].eq("A") &
                                   frame["experiment"].isin(["baseline", "main", "maturity"])],
                         ["maturity_days", "model"])
        maturity.to_csv(spec.METRICS / "maturity_sensitivity.csv", index=False)
        fit_logs = pd.concat([pd.read_csv(file) for file in sorted(spec.METRICS.glob("*_fits.csv"))],
                             ignore_index=True)
    report(primary, ablation, sensitivity, maturity, fit_logs, usage)
    print("Wrote final test metrics and report.", flush=True)


if __name__ == "__main__":
    main()
