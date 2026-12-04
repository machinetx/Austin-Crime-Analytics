"""Audit traditional results and build aligned tabular and as-of sequence data."""

from importlib import import_module
import json

from joblib import load
import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.metrics import mean_poisson_deviance
from xgboost import DMatrix

evaluation = import_module("10_model_evaluation")
protocol = evaluation.protocol
spec = protocol.data_spec
DL = spec.ROOT / "results" / "deep_learning"
SEQUENCE_PATH = DL / "cnn_asof_sequences.npy"
TABULAR_PATH = DL / "mlp_tabular.parquet"
CHANNELS = ["Theft", "Burglary", "Auto Theft", "Robbery"]
FIRST_WEEK = pd.Timestamp("2002-12-30")


def rows_for_test(data):
    return data.loc[data["week_start"].between(spec.TEST_START, spec.TEST_STOP, inclusive="left")]


def verify_shap(data):
    date, quarter = list(spec.test_quarters(data))[-1]
    directory = spec.ROOT / "results" / "shap"
    saved = pd.read_parquet(directory / "xgboost_tree_shap.parquet")
    sample = quarter.sample(4096, random_state=spec.SEED).sort_values(spec.KEY)
    sample = sample.sample(1024, random_state=spec.SEED).sort_values(spec.KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(saved[spec.KEY], sample[spec.KEY], check_dtype=False)
    np.testing.assert_array_equal(saved["target"], sample["target"])
    model = load(spec.MODELS / "xgboost_main_A_180" / f"{date.date()}.joblib")
    values = model.get_booster().predict(DMatrix(sample[spec.FEATURES], nthread=2), pred_contribs=True)
    np.testing.assert_allclose(values, saved[[*spec.FEATURES, "bias"]], atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(values.sum(axis=1), saved["raw_margin"], atol=1e-5, rtol=1e-4)
    summary = pd.read_csv(directory / "xgboost_shap_summary.csv").set_index("feature")
    np.testing.assert_allclose(summary.loc[spec.FEATURES, "mean_abs_shap"],
                               np.abs(values[:, :-1]).mean(axis=0), rtol=1e-5)
    return date, saved, quarter


def view(frame):
    return spec.table(list(frame.columns), list(frame.round(5).itertuples(index=False, name=None)))


def traditional_audit(data):
    parts = [pd.read_parquet(spec.PREDICTIONS / f"{name}.parquet") for name in sorted(evaluation.EXPECTED)]
    saved = pd.concat(parts, ignore_index=True)
    assert not saved.duplicated(["model", "experiment", "scenario", "maturity_days", *spec.KEY]).any()
    test = rows_for_test(data)
    zero = protocol.predictions(test, np.zeros(len(test)), "zero_prediction", "A", 180, pd.NaT, "baseline")
    audited = evaluation.reconcile(pd.concat([saved, zero], ignore_index=True))
    scored = audited.loc[audited["scenario"].eq("A") & audited["maturity_days"].eq(180) &
                         audited["experiment"].isin(["baseline", "main"])].copy().reset_index(drop=True)
    outcome = scored["target"].to_numpy(dtype=np.float64)
    mean = np.maximum(scored["prediction"].to_numpy(dtype=np.float64), 1e-6)
    scored["poisson_deviance"] = 2 * (xlogy(outcome, outcome / mean) - outcome + mean)
    assert scored["model"].nunique() == 7
    breakdown = evaluation.primary_breakdown(scored)
    breakdown.to_csv(spec.METRICS / "traditional_audit_breakdown.csv", index=False)
    existing = pd.read_csv(spec.METRICS / "traditional_ml_comparison.csv", dtype={"stratum": str})
    check = breakdown.merge(existing, on=["model", "breakdown", "stratum"], suffixes=("_new", "_old"))
    assert len(check) == len(existing)
    for metric in ("mae", "rmse", "poisson_deviance"):
        np.testing.assert_allclose(check[f"{metric}_new"], check[f"{metric}_old"], atol=1e-10)
    annual = evaluation.score(scored, ["model", "year"])
    annual.to_csv(spec.METRICS / "annual_model_performance.csv", index=False)
    overall = breakdown.loc[breakdown["breakdown"].eq("overall")].sort_values("mae")
    target = test["target"]
    zero_summary = overall.loc[overall["model"].eq("zero_prediction")].copy()
    zero_summary["target_median"] = target.median()
    zero_summary["target_zero_pct"] = 100 * target.eq(0).mean()
    zero_summary["deviance_prediction_floor"] = 1e-6
    np.testing.assert_allclose(zero_summary["poisson_deviance"].iloc[0],
                               mean_poisson_deviance(target, np.full(len(target), 1e-6)))
    zero_summary.to_csv(spec.METRICS / "zero_baseline.csv", index=False)
    distribution = target.value_counts().sort_index().rename_axis("count").rename("rows").reset_index()
    distribution["pct"] = 100 * distribution["rows"] / len(test)
    distribution.to_csv(spec.METRICS / "test_target_distribution.csv", index=False)
    ranges = pd.cut(target, [-1, 0, 1, 3, 7, np.inf], labels=["0", "1", "2–3", "4–7", "8+"])
    grouped = ranges.value_counts(sort=False).rename("rows").reset_index()
    grouped["pct"] = 100 * grouped["rows"] / len(test)
    date, shap, quarter = verify_shap(data)
    ablation = pd.read_csv(spec.METRICS / "ablation_results.csv")
    metrics = ["model", "n", "mae", "rmse", "poisson_deviance"]
    report = [
        "# Traditional ML final evaluation audit",
        f"The primary test contains **{len(test):,}** CBG-weeks across {test['geoid'].nunique()} CBGs. "
        "All seven forecasts have identical keys and observed targets. Every pre-existing primary metric "
        "was reproduced, including the year, CBG, count-range and zero-status strata.",
        f"Target mean **{target.mean():.4f}**, median **{target.median():.0f}**, "
        f"zero share **{target.eq(0).mean():.2%}**, maximum **{target.max()}**.",
        view(grouped),
        "## Overall test including the zero benchmark",
        view(overall[metrics]),
        "Poisson deviance is the mean of 2 × [y log(y/μ) − y + μ], with the logarithmic term defined "
        "as zero for y = 0. The audit verified the zero-predictor value independently with scikit-learn. "
        "A true zero mean gives infinite deviance wherever the outcome is positive. The finite reported "
        "value uses the shared 1e-6 floor only for deviance. MAE and RMSE use exact zeros.",
        "## Test performance by year",
        view(annual[["year", *metrics]]),
        "## CBG and target-count performance",
        view(breakdown.loc[breakdown["breakdown"].eq("target_count_range"), ["stratum", *metrics]]),
        "[All CBG and stratified metrics](../results/metrics/traditional_audit_breakdown.csv) · "
        "[Exact count distribution](../results/metrics/test_target_distribution.csv)",
        "## XGBoost ablation review",
        view(ablation[["experiment", *metrics]]),
        "History-only had the lowest MAE. The full model had the lowest RMSE and deviance. The "
        "ablation reuses a single frozen hyperparameter configuration across predictor sets.",
        "## SHAP verification",
        f"Exact contributions and the saved summary were reproduced using the final XGBoost model fit "
        f"on {date.date()}. The {len(shap):,} held-out rows match the deterministic final-quarter "
        f"sample and cover {shap['geoid'].nunique()} CBGs and {shap['week_start'].nunique()} origins. "
        f"Sample target mean and zero share were {shap['target'].mean():.3f} and {shap['target'].eq(0).mean():.2%}, "
        f"versus {quarter['target'].mean():.3f} and {quarter['target'].eq(0).mean():.2%} for the full quarter. "
        "This supports interpretation for that quarter and fitted model.",
    ]
    (spec.REPORTS / "06_traditional_ml_audit.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


def read_events(geoids):
    fields = ["Occurred Date", "Report Date", "Census Block Group", "Category Description"]
    batches = []
    for chunk in pd.read_csv(spec.ROOT / "Crime_Reports_20261203.csv", usecols=fields, dtype="string",
                             keep_default_na=False, chunksize=100_000):
        geoid = "48" + chunk["Census Block Group"]
        rows = chunk.loc[geoid.isin(geoids) & chunk["Category Description"].isin(CHANNELS)]
        occurred = pd.to_datetime(rows["Occurred Date"], format="%m/%d/%Y", errors="coerce")
        reported = pd.to_datetime(rows["Report Date"], format="%m/%d/%Y", errors="coerce")
        keep = occurred.between("2003-01-06", "2024-06-30") & reported.ge(occurred)
        batches.append(pd.DataFrame({
            "occurrence_index": (occurred[keep] - FIRST_WEEK).dt.days // 7,
            "report_available_index": (reported[keep] - FIRST_WEEK).dt.days // 7 + 1,
            "cbg_index": geoids.get_indexer(geoid.loc[rows.index][keep]),
            "channel_index": pd.Categorical(rows.loc[keep, "Category Description"], categories=CHANNELS).codes,
        }))
    events = pd.concat(batches, ignore_index=True)
    assert events["report_available_index"].gt(events["occurrence_index"]).all()
    assert events.ge(0).all().all()
    return events


def write_sequences(data, geoids, output=SEQUENCE_PATH):
    events = read_events(geoids)
    groups = events.groupby("report_available_index", sort=False)
    last = (data["week_start"].max() - FIRST_WEEK).days // 7
    history = np.zeros((last + 1, len(geoids), len(CHANNELS)), dtype=np.int32)
    sequences = np.lib.format.open_memmap(output, mode="w+", dtype=np.uint16,
                                         shape=(len(data), 52, len(CHANNELS)))
    forecast = dict(data.groupby("week_start", sort=True).indices)
    checked = 0
    for origin in range(1, last + 1):
        if origin in groups.indices:
            new = groups.get_group(origin)
            assert new["occurrence_index"].lt(origin).all()
            np.add.at(history, (new["occurrence_index"], new["cbg_index"], new["channel_index"]), 1)
        date = FIRST_WEEK + pd.Timedelta(weeks=origin)
        if date not in forecast:
            continue
        indexes = forecast[date]
        window = history[origin - 52:origin].transpose(1, 0, 2)
        assert window.shape == (len(geoids), 52, len(CHANNELS)) and origin - 52 >= 1
        assert window.max() <= np.iinfo(np.uint16).max
        actual = data.iloc[indexes]
        np.testing.assert_array_equal(actual["geoid"], geoids)
        totals = window.sum(axis=2)
        for lag in spec.LAGS:
            np.testing.assert_array_equal(actual[f"total_lag_{lag}"], totals[:, -lag])
            for channel, category in enumerate(spec.TYPES[1:]):
                np.testing.assert_array_equal(actual[f"{category}_lag_{lag}"], window[:, -lag, channel])
        for size in (4, 8, 13, 52):
            np.testing.assert_allclose(actual[f"total_rolling_mean_{size}"], totals[:, -size:].mean(axis=1), atol=1e-6)
            np.testing.assert_allclose(actual[f"total_rolling_std_{size}"], totals[:, -size:].std(axis=1), atol=1e-6)
        sequences[indexes] = window
        checked += len(indexes)
    assert checked == len(data)
    sequences.flush()


def main():
    data = spec.load_data("A", 180)
    traditional_audit(data)
    print("Traditional evaluation audit written. Building as-of sequences.", flush=True)
    DL.mkdir(parents=True, exist_ok=True)
    geoids = pd.Index(data["geoid"].unique()).sort_values()
    write_sequences(data, geoids)
    predictors = spec.HISTORY + spec.TEMPORAL
    tabular = data[[*spec.KEY, "target", "usable_from_local", *predictors]].copy()
    tabular["cbg_index"] = geoids.get_indexer(tabular["geoid"]).astype("int16")
    tabular["sequence_row"] = np.arange(len(tabular), dtype=np.int32)
    tabular.to_parquet(TABULAR_PATH, index=False, compression="zstd")
    (DL / "dataset_manifest.json").write_text(json.dumps({
        "scenario": "A", "maturity_days": 180, "n_rows": len(tabular), "n_cbgs": len(geoids),
        "target_week": "Monday forecast origin through following Sunday",
        "sequence_shape": [len(tabular), 52, len(CHANNELS)], "sequence_channels": CHANNELS,
        "sequence_order": "oldest to newest", "mlp_continuous": predictors,
        "geoid_to_index": {geoid: idx for idx, geoid in enumerate(geoids)},
    }, indent=2), encoding="utf-8")
    report = [
        "# Deep learning design and data preparation",
        "## Aligned datasets",
        f"The Scenario A, 180-day sample has {len(tabular):,} CBG-weeks and {len(geoids)} CBGs. "
        f"The final test has {len(rows_for_test(tabular)):,} keys and targets, identical to Phase 4.",
        "The MLP uses historical and temporal predictors, standardized with training-only moments "
        "recomputed at each fit, plus a learned embedding of the deterministic Census GEOID index.",
        "The CNN array has one row per CBG and origin, four category channels and 52 oldest-to-newest "
        "weeks. Each historical cell only reflects reports dated before the Monday origin. "
        "Sequences were reconciled to all saved category and total lags and rolling values for every row. "
        "The target is the Monday–Sunday week immediately after the last historical input week.",
        "CNN channel moments are calculated on mature training rows at each fit. The network uses "
        "configurable causal convolutions, batch normalization, dropout, pooled history and last-position "
        "features. The MLP uses configurable hidden layers with batch normalization and dropout. Both "
        "use softplus count means, AdamW, shuffled mini-batches and a cosine learning-rate scheduler.",
        "## Tuning and evaluation",
        "Validation candidates are fit at the January 2, 2017 origin. Validation MAE selects the "
        "configuration and epoch count separately for MSE and Poisson NLL for each architecture. "
        "Early stopping uses validation only. The Poisson objective omits the target-only log-factorial.",
        "Freeze all settings before test scoring. Refit quarterly on expanding mature data using the "
        "same dates and deviance floor as Phase 4. Test observations do not control the fits.",
        "[MLP and aligned keys](../results/deep_learning/mlp_tabular.parquet) · "
        "[CNN sequences](../results/deep_learning/cnn_asof_sequences.npy) · "
        "[Dataset manifest](../results/deep_learning/dataset_manifest.json)",
    ]
    (spec.REPORTS / "07_deep_learning_design.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print(f"Prepared {len(tabular):,} aligned CBG-week examples.", flush=True)


if __name__ == "__main__":
    main()
