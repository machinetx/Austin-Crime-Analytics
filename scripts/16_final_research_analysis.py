"""Reconcile held-out predictions, bootstrap paired errors, and write research outputs."""

import argparse
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import xlogy

robust = import_module("15_final_robustness")
spec = robust.spec
prepare = import_module("12_prepare_dl_data")
KEY = spec.KEY
METRICS = spec.METRICS
FIGURES = spec.ROOT / "results" / "figures"
PAIRS = ("mlp_mse", "mlp_poisson_nll", "cnn_poisson_nll")
DL_MODELS = (*PAIRS, "cnn_mse")
BASELINES = ("zero_prediction", "last_week_naive", "rolling_4w_average", "seasonal_naive")
PRIMARY_BLOCK = 13
BLOCK_LENGTHS = (4, 8, 13, 26)
GRID_KM = 5
REPLICATES = 10_000
SEED = 20260424
EVALUATION_FIELDS = ["mae", "rmse", "poisson_deviance"]


def read_prediction(path):
    return pd.read_parquet(path, columns=[*KEY, "target", "prediction", "model", "scenario", "maturity_days"])


def reference(scenario, maturity):
    frame = spec.load_data(scenario, maturity)
    selected = prepare.rows_for_test(frame)
    return selected[[*KEY, "target"]].set_index(KEY).sort_index()


def validated_matrix(records, target):
    """Use only exactly aligned paired predictions with a fixed observed outcome."""
    output = target.copy()
    for name, data in records.groupby("model", sort=True):
        frame = data.set_index(KEY).sort_index()
        assert frame.index.is_unique and frame.index.equals(target.index)
        np.testing.assert_array_equal(frame["target"], target["target"])
        rates = frame["prediction"].to_numpy(dtype=np.float64)
        assert np.isfinite(rates).all() and (rates >= 0).all()
        output[name] = rates
    return output


def errors(matrix):
    frame = matrix.reset_index().melt(id_vars=[*KEY, "target"], var_name="model", value_name="prediction")
    y = frame["target"].to_numpy(dtype=np.float64)
    p = frame["prediction"].to_numpy(dtype=np.float64)
    mu = np.maximum(p, 1e-6)
    frame["absolute_error"] = np.abs(p - y)
    frame["squared_error"] = np.square(p - y)
    frame["poisson_deviance"] = 2 * (xlogy(y, y / mu) - y + mu)
    frame["year"] = frame["week_start"].dt.year
    frame["zero_status"] = np.where(y == 0, "zero", "nonzero")
    frame["count_range"] = pd.cut(y, [-1, 0, 2, 7, np.inf], labels=["0", "1–2", "3–7", "8+"])
    return frame


def score(frame, *groups):
    result = frame.groupby(list(groups), observed=True, sort=True).agg(
        n=("target", "size"), target_mean=("target", "mean"), mae=("absolute_error", "mean"),
        mse=("squared_error", "mean"), poisson_deviance=("poisson_deviance", "mean")).reset_index()
    result["rmse"] = np.sqrt(result.pop("mse"))
    return result


def main_predictions():
    sources = ["baselines", "poisson_main_A_180", "random_forest_main_A_180", "xgboost_main_A_180",
               *(f"dl_{model}" for model in DL_MODELS)]
    records = pd.concat([read_prediction(spec.PREDICTIONS / f"{name}.parquet") for name in sources],
                        ignore_index=True)
    records = records.loc[records["scenario"].eq("A") & records["maturity_days"].eq(180)]
    target = reference("A", 180)
    matrix = validated_matrix(records, target)
    matrix["zero_prediction"] = 0.0
    assert len(matrix) == 125_424 and matrix.shape[1] == 12
    return matrix


def temporal_weights(rng, n_samples, n_weeks, width):
    """Draw circular contiguous week blocks, preserving each week's spatial vector."""
    n_blocks = (n_weeks + width - 1) // width
    starts = rng.integers(0, n_weeks, size=(n_samples, n_blocks))
    sampled = ((starts[..., None] + np.arange(width)) % n_weeks).reshape(n_samples, -1)[:, :n_weeks]
    weights = np.zeros((n_samples, n_weeks), dtype=np.int16)
    np.add.at(weights, (np.arange(n_samples)[:, None], sampled), 1)
    assert np.all(weights.sum(axis=1) == n_weeks)
    return weights


def spatial_groups(geoids, features):
    """Label fixed approximate 5 km squares using the 2020 representative points."""
    points = features.drop_duplicates("geoid").set_index("geoid").loc[geoids]
    x = (points["representative_longitude"] + 97.7431) * (111.32 * np.cos(np.deg2rad(30.2672)))
    y = (points["representative_latitude"] - 30.2672) * 110.57
    labels = pd.MultiIndex.from_arrays([np.floor(x / GRID_KM), np.floor(y / GRID_KM)])
    codes, cells = pd.factorize(labels, sort=True)
    return codes, len(cells)


def bootstrap(matrix, features):
    """Estimate paired MAE and RMSE differences with week and optional spatial blocks."""
    models = ("xgboost", *PAIRS)
    wide = matrix.reset_index().sort_values(["week_start", "geoid"])
    weeks = wide["week_start"].unique()
    geoids = wide["geoid"].unique()
    assert len(weeks) == 208 and len(geoids) == 603
    assert pd.MultiIndex.from_frame(wide[["week_start", "geoid"]]).equals(
        pd.MultiIndex.from_product([weeks, geoids], names=["week_start", "geoid"]))
    geo_codes, n_geo = spatial_groups(geoids, features)
    residual = (wide[list(models)].to_numpy() - wide[["target"]].to_numpy()).reshape(len(weeks), len(geoids), -1)
    loss = np.concatenate([np.abs(residual), residual ** 2], axis=2)
    grouped = np.zeros((len(weeks), n_geo, loss.shape[-1]), dtype=np.float64)
    for group in range(n_geo):
        grouped[:, group] = loss[:, geo_codes == group].sum(axis=1)
    cell_counts = np.bincount(geo_codes, minlength=n_geo)
    weekly = grouped.sum(axis=1)
    n_models = len(models)

    def differences(means):
        absolute, squared = np.split(means, [n_models], axis=-1)
        rmse = np.sqrt(squared)
        return np.stack([absolute[..., 1:] - absolute[..., :1], rmse[..., 1:] - rmse[..., :1]], axis=-1)

    observed = differences(loss.mean(axis=(0, 1)))
    rng = np.random.default_rng(SEED)
    summaries, distributions = [], []
    for width, spatial in [(length, False) for length in BLOCK_LENGTHS] + [(PRIMARY_BLOCK, True)]:
        weights = temporal_weights(rng, REPLICATES, len(weeks), width)
        method = "week_and_geographic_blocks" if spatial else "week_blocks"
        if spatial:
            # Cross-product resampling keeps identical samples for every competing model.
            geographic = rng.multinomial(n_geo, np.full(n_geo, 1 / n_geo), size=REPLICATES)
            sampled_losses = np.empty((REPLICATES, grouped.shape[-1]))
            for first in range(0, REPLICATES, 250):
                last = min(REPLICATES, first + 250)
                block = weights[first:last] @ grouped.reshape(len(weeks), -1)
                numerator = np.einsum("bgm,bg->bm", block.reshape(last-first, n_geo, -1), geographic[first:last])
                denominator = len(weeks) * (geographic[first:last] @ cell_counts)
                sampled_losses[first:last] = numerator / denominator[:, None]
        else:
            sampled_losses = weights @ weekly / len(wide)
        draws = differences(sampled_losses)
        for k, model in enumerate(PAIRS):
            for t, metric in enumerate(("mae", "rmse")):
                values = draws[:, k, t]
                lo, hi = np.quantile(values, [0.025, 0.975])
                adjusted_lo, adjusted_hi = np.quantile(values, [0.05 / 12, 1 - 0.05 / 12])
                summaries.append({
                    "model": model, "reference": "xgboost", "metric": metric, "method": method,
                    "block_weeks": width, "geographic_clusters": n_geo if spatial else 0,
                    "replicates": REPLICATES, "observed_difference": observed[k, t],
                    "bootstrap_mean_difference": values.mean(), "ci95_lower": lo, "ci95_upper": hi,
                    "distinguishable_from_zero_95": bool(lo > 0 or hi < 0),
                    "bonferroni_6_lower": adjusted_lo, "bonferroni_6_upper": adjusted_hi,
                    "distinguishable_from_zero_bonferroni6": bool(adjusted_lo > 0 or adjusted_hi < 0),
                })
                distributions.append(pd.DataFrame({"replicate": np.arange(REPLICATES), "model": model,
                                                   "metric": metric, "method": method, "block_weeks": width,
                                                   "model_minus_xgboost": values}))
    return pd.DataFrame(summaries), pd.concat(distributions, ignore_index=True), n_geo


def robustness(primary):
    """Evaluate fixed models on secondary scenarios and fixed XGBoost lookbacks."""
    outputs, crossed = [], []
    for scenario, maturity in (("A", 180), ("B", 180), ("A", 365)):
        if (scenario, maturity) == ("A", 180):
            matrix = primary
        else:
            base = read_prediction(spec.PREDICTIONS / "baselines.parquet")
            base = base.loc[base["scenario"].eq(scenario) & base["maturity_days"].eq(maturity)]
            traditional = (["xgboost_geography_B_180"] if scenario == "B" else
                           ["xgboost_maturity_A_365", "poisson_maturity_A_365", "random_forest_maturity_A_365"])
            refs = [read_prediction(spec.PREDICTIONS / f"{name}.parquet") for name in traditional]
            deep = [read_prediction(robust.OUTPUT / f"dl_{scenario}_{maturity}" / f"{name}.parquet") for name in DL_MODELS]
            target = reference(scenario, maturity)
            matrix = validated_matrix(pd.concat([base, *refs, *deep], ignore_index=True), target)
            matrix["zero_prediction"] = 0.0
        outputs.append(score(errors(matrix), "model").assign(scenario=scenario, maturity_days=maturity,
                                                             population="full_scenario"))
        if (scenario, maturity) != ("A", 180):
            overlap = matrix.loc[primary.index].copy()
            if scenario == "B":
                np.testing.assert_array_equal(overlap["target"], primary["target"])
            else:
                overlap["target"] = primary["target"]
            crossed.append(score(errors(overlap), "model").assign(scenario=scenario, maturity_days=maturity,
                                                                  population="primary_keys_and_180d_targets"))
    all_rows = pd.concat([*outputs, *crossed], ignore_index=True)
    all_rows.to_csv(METRICS / "final_robustness_comparison.csv", index=False)

    lookback = []
    target = primary[["target"]]
    for length in robust.WINDOWS:
        path = (spec.PREDICTIONS / "xgboost_ablation_a_A_180.parquet" if length == 52 else
                robust.OUTPUT / f"lookback_{length}w.parquet")
        item = validated_matrix(read_prediction(path), target)
        lookback.append(score(errors(item), "model").assign(max_lookback_weeks=length))
    lookback = pd.concat(lookback, ignore_index=True)
    lookback.to_csv(METRICS / "historical_window_sensitivity.csv", index=False)

    ablations = []
    for label, experiment in (("A", "ablation_a"), ("B", "ablation_b"), ("C", "ablation_c"), ("D", "main")):
        path = spec.PREDICTIONS / f"xgboost_{experiment}_A_180.parquet"
        result = score(errors(validated_matrix(read_prediction(path), target)), "model")
        result["ablation"] = label
        ablations.append(result)
    ablations = pd.concat(ablations, ignore_index=True)
    original = pd.read_csv(METRICS / "ablation_results.csv").sort_values("experiment")
    np.testing.assert_allclose(ablations[EVALUATION_FIELDS], original[EVALUATION_FIELDS], atol=1e-10)
    ablations.to_csv(METRICS / "final_feature_ablation.csv", index=False)
    return all_rows, lookback, ablations


def diagnostics(long_errors):
    """Document where the MLP and XGBoost error gaps are concentrated."""
    comparison = long_errors.loc[long_errors["model"].isin(["mlp_mse", "mlp_poisson_nll", "xgboost"])]
    paired = []
    for dimension in ("year", "geoid", "zero_status", "count_range"):
        reference = score(comparison.loc[comparison["model"].eq("xgboost")], dimension).set_index(dimension)
        mlp = score(comparison.loc[comparison["model"].ne("xgboost")], "model", dimension)
        for metric in EVALUATION_FIELDS:
            mlp[f"{metric}_minus_xgboost"] = mlp[metric] - mlp[dimension].map(reference[metric]).astype(float)
        mlp["dimension"] = dimension
        mlp["group"] = mlp.pop(dimension).astype(str)
        paired.append(mlp)
    result = pd.concat(paired, ignore_index=True)
    result.to_csv(METRICS / "mlp_xgboost_error_differences.csv", index=False)
    return result


def plot_outputs(dist, significance, yearly, lookback, paired, features):
    FIGURES.mkdir(parents=True, exist_ok=True)
    display = {"mlp_mse": "MLP · MSE", "mlp_poisson_nll": "MLP · Poisson NLL",
               "cnn_poisson_nll": "CNN · Poisson NLL", "xgboost": "XGBoost",
               "rolling_4w_average": "Four-week average"}
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), layout="constrained")
    sample = dist.loc[dist["block_weeks"].eq(PRIMARY_BLOCK) & dist["method"].eq("week_blocks")]
    stats = significance.loc[significance["block_weeks"].eq(PRIMARY_BLOCK) &
                             significance["method"].eq("week_blocks")]
    for i, model in enumerate(PAIRS):
        for j, metric in enumerate(("mae", "rmse")):
            axis = axes[i, j]
            values = sample.loc[sample["model"].eq(model) & sample["metric"].eq(metric), "model_minus_xgboost"]
            row = stats.loc[stats["model"].eq(model) & stats["metric"].eq(metric)].iloc[0]
            axis.hist(values, bins=45, color="#3b769e")
            axis.axvspan(row["ci95_lower"], row["ci95_upper"], color="#436e94", alpha=0.12)
            axis.axvline(0, color="#5a5a5a", linestyle="--")
            axis.axvline(row["observed_difference"], color="#be6826")
            axis.set_title(f"{display[model]} · {metric.upper()}")
            axis.set_xlabel("Model minus XGBoost")
            if j == 0:
                axis.set_ylabel("Bootstrap draws")
    fig.savefig(FIGURES / "paired_bootstrap_distributions.png", dpi=190)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for model, group in yearly.loc[yearly["model"].isin(display)].groupby("model"):
        ax.plot(group["year"], group["mae"], marker="o", label=display[model])
    ax.set(xlabel="Forecast origin year", ylabel="MAE", xticks=sorted(yearly["year"].unique()))
    ax.grid(axis="y", alpha=.3)
    ax.legend(ncols=2)
    fig.savefig(FIGURES / "yearly_mae_comparison.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for axis, metric in zip(axes, EVALUATION_FIELDS, strict=True):
        axis.plot(lookback["max_lookback_weeks"], lookback[metric], marker="o", color="#326985")
        axis.set(xlabel="Maximum history in weeks", ylabel=metric.replace("_", " ").upper(), xticks=list(robust.WINDOWS))
        axis.grid(axis="y", alpha=.25)
    fig.savefig(FIGURES / "historical_lookback_sensitivity.png", dpi=190)
    plt.close(fig)

    gaps = paired.loc[paired["dimension"].eq("geoid") & paired["model"].eq("mlp_mse")]
    points = features.drop_duplicates("geoid").merge(gaps, left_on="geoid", right_on="group", validate="one_to_one")
    delta = points["mae_minus_xgboost"]
    bound = np.abs(delta).quantile(0.98)
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    artist = ax.scatter(points["representative_longitude"], points["representative_latitude"], c=delta,
                        vmin=-bound, vmax=bound, cmap="RdBu_r", s=15, alpha=.85)
    fig.colorbar(artist, ax=ax, label="MLP-MSE minus XGBoost MAE", extend="both")
    ax.set(xlabel="Longitude", ylabel="Latitude", aspect=1 / np.cos(np.deg2rad(30.2672)))
    fig.savefig(FIGURES / "cbg_mae_differences.png", dpi=190)
    plt.close(fig)


def view(frame):
    return prepare.view(frame)


def make_reports(overall, stats, yearly, zero, ranges, pairs, sensitivity, lookback, ablation, n_geo):
    score_fields = ["model", "n", *EVALUATION_FIELDS]
    baseline = overall.loc[overall["model"].isin(BASELINES)].sort_values("mae").iloc[0]
    best_dl = overall.loc[overall["model"].isin(DL_MODELS)].sort_values("mae").iloc[0]
    model_rows = overall.set_index("model")
    xgb = model_rows.loc["xgboost"]
    relevant = ["rolling_4w_average", "poisson", "random_forest", "xgboost", *DL_MODELS]
    gains = pd.DataFrame({"model": relevant,
                          "mae_gain_vs_best_baseline_pct": [100 * (1 - model_rows.loc[m, "mae"] / baseline["mae"])
                                                           for m in relevant]})
    primary = stats.loc[stats["method"].eq("week_blocks") & stats["block_weeks"].eq(PRIMARY_BLOCK)]
    two_way = stats.loc[stats["method"].eq("week_and_geographic_blocks")]
    fields = ["model", "metric", "observed_difference", "ci95_lower", "ci95_upper",
              "distinguishable_from_zero_95", "distinguishable_from_zero_bonferroni6"]
    primary_mae = primary.loc[primary["model"].eq(best_dl["model"]) & primary["metric"].eq("mae")].iloc[0]
    rmse_worse = primary.loc[primary["metric"].eq("rmse") & primary["ci95_lower"].gt(0), "model"].tolist()
    geographic_rmse_worse = two_way.loc[two_way["metric"].eq("rmse") &
                                       two_way["ci95_lower"].gt(0), "model"].tolist()
    if primary_mae["distinguishable_from_zero_95"]:
        margin_statement = "The nominal 95% interval excludes zero."
    else:
        margin_statement = "The nominal 95% interval includes zero."
    if primary_mae["distinguishable_from_zero_bonferroni6"]:
        margin_statement += " The six-comparison Bonferroni interval also excludes zero."
    else:
        margin_statement += " The six-comparison Bonferroni interval includes zero."
    mlp_year = pairs.loc[pairs["model"].eq("mlp_mse") & pairs["dimension"].eq("year")]
    mlp_cbg = pairs.loc[pairs["model"].eq("mlp_mse") & pairs["dimension"].eq("geoid")]
    mlp_zero = pairs.loc[pairs["model"].eq("mlp_mse") & pairs["dimension"].eq("zero_status")].set_index("group")
    bands = pairs.loc[pairs["model"].eq("mlp_mse") & pairs["dimension"].eq("count_range")]
    largest_band = bands.loc[bands["mae_minus_xgboost"].abs().idxmax()]
    tails = pd.concat([mlp_cbg.nsmallest(3, "mae_minus_xgboost"), mlp_cbg.nlargest(3, "mae_minus_xgboost")])
    cbg_better = int(mlp_cbg["mae_minus_xgboost"].lt(0).sum())
    comparison_models = ["xgboost", "mlp_mse", "mlp_poisson_nll", "cnn_poisson_nll"]
    group_scores = sensitivity.loc[sensitivity["population"].eq("full_scenario") &
                                    sensitivity["model"].isin(["rolling_4w_average", *comparison_models, "cnn_mse"])]
    paired_geo = sensitivity.loc[sensitivity["population"].eq("primary_keys_and_180d_targets") &
                                  sensitivity["model"].isin(comparison_models)]
    temporal_checks = stats.loc[stats["method"].eq("week_blocks")].groupby(
        ["model", "metric"], sort=False)["distinguishable_from_zero_95"].sum().reset_index(
            name="of_four_block_lengths_excluding_zero")
    robust_rank = group_scores.sort_values("mae").groupby(
        ["scenario", "maturity_days"], sort=True).head(1)
    ablation = ablation.assign(predictors=["History", "History + temporal", "History + spatial", "All three"])
    short = lookback.set_index("max_lookback_weeks").loc[4]
    long = lookback.set_index("max_lookback_weeks").loc[52]
    lead = yearly.loc[yearly["model"].isin(comparison_models)].sort_values("mae").groupby("year").head(1)
    fig = "../results/figures/"
    text = [
        "# Final Austin weekly crime forecasting analysis",
        "## Held-out comparison",
        "The primary sample contains 125,424 Scenario A CBG-week observations across 603 CBGs and 208 "
        "Monday forecast origins, July 6, 2020 through June 24, 2024. All eleven forecasts were reconciled "
        "to the exact same keys and 180-day labels. Comparisons use saved forecasts and prespecified frozen-setting "
        "robustness reruns. None of the reported test results determine model settings.",
        view(overall[score_fields]),
        "The four-week mean is the strongest historical baseline by MAE. Positive percentages below are "
        "reductions from that baseline. Deviance uses a 1e-6 prediction floor; large baseline deviance "
        "partly reflects exact zero forecasts on positive outcomes.",
        view(gains),
        "## Paired statistical comparisons",
        f"Each circular moving-block replicate draws contiguous forecast-week blocks and keeps all "
        f"CBGs within each sampled week together. The primary block spans {PRIMARY_BLOCK} weeks, "
        f"roughly one quarterly refit cycle. There are {REPLICATES:,} seeded replicates per design. "
        "Each replicate uses the same sampled rows for the paired models. For RMSE, take the square "
        "root of each model's resampled mean squared loss before subtracting. "
        "Negative differences favor the comparison model. The 95% intervals are nominal percentile intervals. "
        "The supplemental 99.167% intervals provide a Bonferroni check across the six primary pair-metric comparisons.",
        view(primary[fields]),
        f"The lowest observed deep learning MAE was {best_dl['mae']:.5f}, versus {xgb['mae']:.5f} for XGBoost. "
        f"The paired difference was {primary_mae['observed_difference']:+.5f} "
        f"with 95% interval [{primary_mae['ci95_lower']:+.5f}, {primary_mae['ci95_upper']:+.5f}]. "
        f"{margin_statement} The primary nominal RMSE intervals are above zero for "
        f"{', '.join(rmse_worse) or 'none of the three comparisons'}.",
        f"Geographic sensitivity independently resamples {n_geo} occupied approximate {GRID_KM} km grid cells "
        "along with the 13-week blocks. CBGs within each sampled cell remain together, and unequal cell size "
        "is handled by the sampled row-count denominator. Grid boundaries and the approximate projection "
        "are sensitivity assumptions.",
        view(two_way[fields]),
        "With geographic clustering, the nominal RMSE intervals are above zero for "
        f"{', '.join(geographic_rmse_worse) or 'none of the three comparisons'}.",
        "Nominal interval sensitivity across circular blocks of 4, 8, 13, and 26 weeks.",
        view(temporal_checks),
        f"[Bootstrap distributions]({fig}paired_bootstrap_distributions.png) · "
        "[All interval estimates](../results/metrics/bootstrap_significance.csv) · "
        "[Replicate-level draws](../results/metrics/bootstrap_distributions.csv.gz)",
        "## Year, geography, and count-level errors",
        "The first and last test calendar years are partial. The table gives the model with the lowest "
        "MAE among the three paired challengers and XGBoost in each year.",
        view(lead[["year", *score_fields]]),
        view(mlp_year[["group", "n", "mae_minus_xgboost", "rmse_minus_xgboost", "poisson_deviance_minus_xgboost"]]),
        f"MLP-MSE had lower observed MAE than XGBoost in {cbg_better} of 603 CBGs. "
        "The extremes below are descriptive comparisons on individual CBG test samples. "
        "They do not establish local statistical significance.",
        view(tails[["group", "n", "target_mean", "mae", "mae_minus_xgboost"]]),
        view(zero.loc[zero["model"].isin(comparison_models), ["zero_status", *score_fields]]),
        f"MLP-MSE minus XGBoost MAE is {mlp_zero.loc['zero', 'mae_minus_xgboost']:+.5f} on zero weeks "
        f"and {mlp_zero.loc['nonzero', 'mae_minus_xgboost']:+.5f} on positive weeks. "
        f"The largest absolute count-band difference is in the {largest_band['group']} band "
        f"({largest_band['mae_minus_xgboost']:+.5f} MAE over {int(largest_band['n']):,} weeks).",
        "Positive count ranges are defined as low (1–2), medium (3–7), and high (8+). These strata "
        "condition on the realized outcome and describe errors, rather than forecast-time categories.",
        view(ranges.loc[ranges["model"].isin(comparison_models), ["count_range", *score_fields]]),
        f"[Yearly MAE figure]({fig}yearly_mae_comparison.png) · "
        f"[CBG differences figure]({fig}cbg_mae_differences.png) · "
        "[All paired strata](../results/metrics/mlp_xgboost_error_differences.csv)",
        "## Feature contribution and history length",
        "The XGBoost ablations use the same training dates, mature labels, observations and frozen "
        "hyperparameters. The historical-window experiment limits the eligible lag and rolling features "
        "to the named maximum, keeping the common 52-week sample even for short-window fits.",
        view(ablation[["ablation", "predictors", "n", *EVALUATION_FIELDS]]),
        view(lookback[["max_lookback_weeks", "n", *EVALUATION_FIELDS]]),
        f"At these fixed settings, extending the history from 4 to 52 weeks changes MAE by "
        f"{long['mae'] - short['mae']:+.5f}. The historical-window ablation changes the set of predictors, "
        "so it complements the final-quarter permutation and SHAP results without identifying causal effects.",
        f"[Observation-window figure]({fig}historical_lookback_sensitivity.png)",
        "## Geographic and maturity robustness",
        "The full-scenario comparison changes geography or label definition. The second table evaluates "
        "alternative-fit forecasts on the original Scenario A keys and 180-day targets, holding the "
        "scoring population and outcomes fixed across fit policies. With 365-day policy, "
        "both the learning targets and the mature training sets change. Hyperparameters and epoch counts "
        "were inherited from the original validation and held fixed. Deep learning sensitivity refits "
        "include both losses for both architectures.",
        view(group_scores[["scenario", "maturity_days", *score_fields]]),
        "Lowest observed MAE among the models listed above within each configuration.",
        view(robust_rank[["scenario", "maturity_days", "model", "mae"]]),
        view(paired_geo[["scenario", "maturity_days", *score_fields]]),
        "## Conclusions",
        f"All five trained traditional/deep model families have at least one configuration with lower observed "
        f"MAE than the four-week baseline ({baseline['mae']:.5f}). The observed neural differences from XGBoost "
        "are small in MAE, and the paired RMSE intervals provide separate evidence about larger errors.",
        f"For the MLP, MSE gives MAE {model_rows.loc['mlp_mse', 'mae']:.5f} and Poisson NLL gives "
        f"{model_rows.loc['mlp_poisson_nll', 'mae']:.5f}. For the CNN these are "
        f"{model_rows.loc['cnn_mse', 'mae']:.5f} and {model_rows.loc['cnn_poisson_nll', 'mae']:.5f}. "
        f"The observed MAE difference between the loss configurations is "
        f"{abs(model_rows.loc['mlp_mse', 'mae'] - model_rows.loc['mlp_poisson_nll', 'mae']):.5f} "
        f"for the MLP and {abs(model_rows.loc['cnn_mse', 'mae'] - model_rows.loc['cnn_poisson_nll', 'mae']):.5f} "
        "for the CNN. "
        "This is a comparison of the validation-selected configurations for each loss. Architecture "
        "configuration and training duration can differ, so it does not isolate the loss function.",
        "History provides the largest observed predictive contribution. The ablation shows a small rise "
        "in MAE when calendar and spatial variables are added together. The ranking varies across "
        "years, CBGs and outcome ranges. "
        "[Limitations and future work](09_limitations_and_future_work.md)",
    ]
    (spec.REPORTS / "08_final_research_analysis.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")

    limitations = [
        "# Limitations and future work",
        "## Observation and availability",
        "APD reports measure recorded incidents. Underreporting, reporting delays, code changes and "
        "administrative practices can change the observed counts. The December 2026 filename is a "
        "provenance clue. Occurrence filtering does not recreate a June 2024 historical snapshot. "
        "Report Date is a day-level proxy for availability and cannot reproduce edits, backfilled "
        "geographies, or the exact time a report became visible. The study counts four exact labels "
        "and leaves blank categories unassigned.",
        "## Geography and coverage",
        "A 2020 CBG is a common reference throughout the study. Earlier boundaries and annexations "
        "can differ. Incident coordinates are unavailable for cross-boundary allocation, and a "
        "representative point or any-overlap screen cannot verify that an incident was inside Austin. "
        "Incidents with missing geography stay outside the spatial sample. Zero filling relies on "
        "eligible polygons and an observed citywide coverage proxy; local outages could still affect counts.",
        "## Evaluation and inference",
        "The 180-day definition omits later reports. A 365-day sensitivity changes both labels and "
        "how much mature training history is available. The retrospective holdout covers one city and "
        "one period. One seed and a limited validation search were used for each deep learning variant. "
        "Quarterly refits follow the study protocol; another operational cadence could perform differently.",
        "Bootstrap intervals are conditional on the saved forecasts and evaluation window. They do not "
        "include uncertainty from choosing models, measurement revision or generalization to other cities. "
        "A finite set of overlapping blocks approximates dependence. Geographic resampling depends on "
        "the chosen grid; correlation can extend across cell boundaries. No per-CBG significance is inferred.",
        "Heavy zero prevalence makes average error sensitive to how rare, high-count weeks are weighted. "
        "Poisson deviance for zero predictions depends on the numerical floor, and point forecasts do not "
        "provide calibrated uncertainty. Historical counts, spatial features, permutation results and "
        "SHAP values are predictive associations and cannot identify mechanisms.",
        "## Future work",
        "Use versioned incident snapshots with field-level availability timestamps. Validate city membership "
        "with secured coordinates and matched boundaries, and evaluate coverage by CBG and period. "
        "Repeat rolling-origin evaluations on later periods or other jurisdictions. Compare uncertainty "
        "calibration by count range and geographic coverage. Validate conclusions across seeds, "
        "blocked-validation schedules and geographic block definitions.",
    ]
    (spec.REPORTS / "09_limitations_and_future_work.md").write_text("\n\n".join(limitations) + "\n", encoding="utf-8")

    readme = [
        "# Austin weekly crime count forecasting",
        "A reproducible spatiotemporal forecasting study using Austin incident reports from January "
        "2003 through June 2024. The target is the combined weekly count of Theft, Burglary, Auto Theft "
        "and Robbery for each eligible 2020 Census block group.",
        "The pipeline validates two geographic rules, reconstructs reporting-aware features at each "
        "Monday origin, applies label maturity gates, and evaluates models with expanding quarterly "
        "refits. The primary test covers 603 CBGs and 125,424 CBG-weeks. Models include historical "
        "baselines, Poisson regression, Random Forest, XGBoost, an embedding MLP and a temporal 1D CNN.",
        f"The four-week historical benchmark reached MAE {baseline['mae']:.4f}. XGBoost reached "
        f"{xgb['mae']:.4f} and the lowest observed deep learning MAE was {best_dl['mae']:.4f}. "
        "Paired block-bootstrap intervals, label and geographic sensitivity, and feature ablations "
        "are documented in the final analysis.",
        "## Reproduction",
        "Run scripts 01–05 to audit and build the data. Follow the stage commands in the traditional "
        "and deep learning reports for model fitting. Run script 15 for the 4-, 13- and 26-week "
        "lookbacks and both sensitivity cohorts, then run script 16 for final analysis. Keep the required "
        "local raw CSV out of version control.",
        "[Final analysis](reports/08_final_research_analysis.md) · "
        "[Limitations and future work](reports/09_limitations_and_future_work.md)",
        "## Resume summary",
        f"Built a leakage-aware Austin crime forecasting pipeline from 2.69 million incident reports, "
        f"validated 2020 Census geography, and benchmarked statistical, tree and neural models on "
        f"125,424 CBG-week forecasts. XGBoost reduced MAE by {100 * (1 - xgb['mae'] / baseline['mae']):.1f}% "
        "versus the strongest historical baseline. Used maturity-gated quarterly refits and paired block-bootstrap inference.",
    ]
    (spec.ROOT / "README.md").write_text("\n\n".join(readme) + "\n", encoding="utf-8")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    matrix = main_predictions()
    features = pd.read_parquet(spec.PROCESSED / spec.FILES[1],
                               columns=["geoid", "representative_latitude", "representative_longitude"])
    long_errors = errors(matrix)
    overall = score(long_errors, "model").sort_values("mae")
    overall.to_csv(METRICS / "final_model_comparison.csv", index=False)
    yearly = score(long_errors, "model", "year")
    yearly.to_csv(METRICS / "yearly_comparison.csv", index=False)
    zero = score(long_errors, "model", "zero_status")
    zero.to_csv(METRICS / "zero_nonzero_comparison.csv", index=False)
    spatial = score(long_errors, "model", "geoid")
    spatial.to_csv(METRICS / "cbg_comparison.csv", index=False)
    ranges = score(long_errors, "model", "count_range")
    ranges.to_csv(METRICS / "target_range_comparison.csv", index=False)
    paired = diagnostics(long_errors)
    stats, draws, n_geo = bootstrap(matrix, features)
    stats.to_csv(METRICS / "bootstrap_significance.csv", index=False)
    draws.to_csv(METRICS / "bootstrap_distributions.csv.gz", index=False, compression="gzip", float_format="%.8f")
    sensitivity, lookback, ablation = robustness(matrix)
    plot_outputs(draws, stats, yearly, lookback, paired, features)
    make_reports(overall, stats, yearly, zero, ranges, paired, sensitivity, lookback, ablation, n_geo)
    print("Wrote final research reports, model comparisons, bootstrap draws and figures.", flush=True)


if __name__ == "__main__":
    main()
