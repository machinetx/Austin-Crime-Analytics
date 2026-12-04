"""Run the three as-of baselines and share the frozen forecasting protocol."""

from importlib import import_module
from concurrent.futures import ProcessPoolExecutor
import json
import os
from threading import Event, Thread
from time import perf_counter

from joblib import dump
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import mean_absolute_error
from threadpoolctl import threadpool_limits

data_spec = import_module("05_prepare_modeling_data")
JOBS = int(os.environ.get("AUSTIN_ML_JOBS", "6"))
BASELINES = {"last_week_naive": "total_lag_1", "rolling_4w_average": "total_rolling_mean_4",
             "seasonal_naive": "total_lag_52"}
EXPERIMENTS = (("A", 180), ("B", 180), ("A", 365))


def require_validation():
    if not data_spec.VALIDATION_REPORT.exists():
        raise RuntimeError("Run script 05 and review its completed validation report first.")
    for path in (data_spec.MODELS, data_spec.PREDICTIONS, data_spec.METRICS):
        path.mkdir(parents=True, exist_ok=True)


class ResourceMeasurement:
    """Measure elapsed time and sample resident process memory during a stage."""

    def __enter__(self):
        self.start = perf_counter()
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.done = Event()
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while not self.done.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        self.seconds = perf_counter() - self.start
        self.peak_mib = max(self.peak, self.process.memory_info().rss) / 2**20


def predictions(frame, values, model, scenario, maturity, fit_date, experiment):
    values = np.maximum(np.asarray(values, dtype=np.float64), 0)
    assert len(values) == len(frame) and np.isfinite(values).all()
    result = frame[[*data_spec.KEY, "target"]].copy()
    return result.assign(prediction=values, model=model, scenario=scenario, maturity_days=maturity,
                         fit_date=fit_date, experiment=experiment)


def save_predictions(parts, name):
    result = pd.concat(parts, ignore_index=True)
    assert not result.duplicated(["experiment", "model", "scenario", "maturity_days", *data_spec.KEY]).any()
    result.to_parquet(data_spec.PREDICTIONS / f"{name}.parquet", compression="zstd", index=False)


def cohort_fit(frame, features, builder, config, validation=None):
    model = builder(config)
    with ResourceMeasurement() as usage, threadpool_limits(limits=min(JOBS, 4), user_api="blas"):
        if validation is None:
            model.fit(frame[features], frame["target"])
        else:
            model.fit(frame[features], frame["target"],
                      eval_set=[(validation[features], validation["target"])], verbose=False)
    return model, usage


def fit_record(frame, date, usage):
    return dict(fit_date=str(date.date()), training_rows=len(frame), first_week=str(frame["week_start"].min().date()),
                last_week=str(frame["week_start"].max().date()),
                latest_label_availability=str(frame["usable_from_local"].max()),
                fit_seconds=round(usage.seconds, 3), peak_rss_mib=round(usage.peak_mib, 1), jobs=JOBS)


def tune(model_name, builder, candidates, features, early_stopping=False):
    require_validation()
    data = data_spec.load_data()
    training = data_spec.training_rows(data, data_spec.VALIDATION_START)
    validation = data.loc[data["week_start"].between(data_spec.VALIDATION_START, data_spec.VALIDATION_STOP,
                                                    inclusive="left")]
    assert validation["usable_from_local"].le(data_spec.TEST_START.tz_localize(data_spec.TZ)).all()
    records = []
    for index, candidate in enumerate(candidates, start=1):
        model, usage = cohort_fit(training, features, builder, candidate, validation if early_stopping else None)
        prediction = np.maximum(model.predict(validation[features]), 0)
        config = candidate.copy()
        if early_stopping:
            config["n_estimators"] = model.best_iteration + 1
        record = fit_record(training, data_spec.VALIDATION_START, usage)
        record.update(model=model_name, candidate=index, configured_parameters=json.dumps(candidate, sort_keys=True),
                      effective_parameters=json.dumps(config, sort_keys=True), validation_rows=len(validation),
                      validation_mae=mean_absolute_error(validation["target"], prediction))
        records.append(record)
        print(f"{model_name} validation candidate {index}: MAE {record['validation_mae']:.5f}, "
              f"{usage.seconds:.1f}s", flush=True)
    scores = pd.DataFrame(records).sort_values(["validation_mae", "candidate"])
    scores.to_csv(data_spec.METRICS / f"{model_name}_validation_tuning.csv", index=False)
    config_path(model_name).write_text(scores.iloc[0]["effective_parameters"] + "\n", encoding="utf-8")


def config_path(model_name):
    return data_spec.MODELS / f"{model_name}_frozen_parameters.json"


def fit_test_quarter(model_name, builder, features, scenario, maturity, experiment, folder,
                     config, date, block, training):
    model, usage = cohort_fit(training, features, builder, config)
    values = model.predict(block[features])
    scored = predictions(block, values, model_name, scenario, maturity, date, experiment)
    record = fit_record(training, date, usage)
    record.update(model=model_name, experiment=experiment, scenario=scenario, maturity_days=maturity,
                  test_rows=len(block), parameters=json.dumps(config, sort_keys=True))
    if model_name == "poisson":
        fitted = model.predict(training[features])
        record["pearson_dispersion"] = float(np.sum((training["target"] - fitted) ** 2 /
                                                    np.maximum(fitted, 1e-6)) / len(training))
        record["optimizer_iterations"] = model.named_steps["regressor"].n_iter_
    dump(model, folder / f"{date.date()}.joblib", compress=2)
    print(f"{model_name}_{experiment}_{scenario}_{maturity} fit {date.date()}: "
          f"{len(training):,} rows, {usage.seconds:.1f}s", flush=True)
    return scored, record


def quarter_worker(model_name, builder, features, scenario, maturity, experiment, folder, config, dates):
    """Load the common sample once per worker and execute one independent shard."""
    data = data_spec.load_data(scenario, maturity)
    return [
        fit_test_quarter(model_name, builder, features, scenario, maturity, experiment, folder,
                         config, date, block, data_spec.training_rows(data, date))
        for date, block in data_spec.test_quarters(data) if date in dates
    ]


def run_test(model_name, builder, features, scenario="A", maturity=180, experiment="main", workers=1):
    require_validation()
    for expected in ("poisson", "random_forest", "xgboost"):
        if not config_path(expected).exists():
            raise RuntimeError("Freeze all three model configurations before scoring the test set.")
    config = json.loads(config_path(model_name).read_text(encoding="utf-8"))
    data = data_spec.load_data(scenario, maturity)
    artifact = f"{model_name}_{experiment}_{scenario}_{maturity}"
    folder = data_spec.MODELS / artifact
    folder.mkdir(exist_ok=True)
    args = (model_name, builder, features, scenario, maturity, experiment, folder, config)
    if workers == 1:
        results = [
            fit_test_quarter(*args, date, block, data_spec.training_rows(data, date))
            for date, block in data_spec.test_quarters(data)
        ]
    else:
        dates = [date for date, _ in data_spec.test_quarters(data)]
        del data
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(quarter_worker, *args, dates[i::workers]) for i in range(workers)]
            results = [result for job in jobs for result in job.result()]
    results.sort(key=lambda item: item[1]["fit_date"])
    parts, logs = zip(*results)
    save_predictions(parts, artifact)
    pd.DataFrame(logs).to_csv(data_spec.METRICS / f"{artifact}_fits.csv", index=False)


def main():
    require_validation()
    with ResourceMeasurement() as usage:
        parts = []
        for scenario, maturity in EXPERIMENTS:
            data = data_spec.load_data(scenario, maturity)
            for date, block in data_spec.test_quarters(data):
                for model, feature in BASELINES.items():
                    parts.append(predictions(block, block[feature], model, scenario, maturity, pd.NaT, "baseline"))
        save_predictions(parts, "baselines")
    pd.DataFrame([{"stage": "baselines", "seconds": usage.seconds, "peak_rss_mib": usage.peak_mib}]).to_csv(
        data_spec.METRICS / "baseline_resources.csv", index=False)


if __name__ == "__main__":
    main()
