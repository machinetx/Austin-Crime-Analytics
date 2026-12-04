"""Run prespecified Phase 6 robustness experiments with frozen model settings."""

import argparse
from importlib import import_module
import json

import numpy as np
import pandas as pd

xgb = import_module("09_train_xgboost")
spec = xgb.spec
protocol = xgb.protocol
OUTPUT = spec.ROOT / "results" / "phase6"
WINDOWS = (4, 13, 26, 52)


def lookback(window):
    """Refit the Phase 4 history-only XGBoost with a fixed maximum lookback."""
    data = spec.load_data("A", 180)
    predictors = [name for name in spec.HISTORY if int(name.rsplit("_", 1)[-1]) <= window]
    config = json.loads(protocol.config_path("xgboost").read_text(encoding="utf-8"))
    forecasts, fits = [], []
    for date, block in spec.test_quarters(data):
        training = spec.training_rows(data, date)
        model, use = protocol.cohort_fit(training, predictors, xgb.build, config)
        forecasts.append(protocol.predictions(block, model.predict(block[predictors]), "xgboost",
                                               "A", 180, date, f"lookback_{window}w"))
        fits.append(protocol.fit_record(training, date, use))
        print(f"{window}-week XGBoost at {date.date()}: {use.seconds:.1f}s", flush=True)
    pd.concat(forecasts, ignore_index=True).to_parquet(OUTPUT / f"lookback_{window}w.parquet", index=False)
    pd.DataFrame(fits).to_csv(OUTPUT / f"lookback_{window}w_fits.csv", index=False)


def prepare_sensitivity_data(scenario, maturity, directory, prepare):
    """Preserve Phase 5 inputs while constructing comparable secondary cohorts."""
    data = spec.load_data(scenario, maturity)
    directory.mkdir(parents=True, exist_ok=True)
    geoids = pd.Index(data["geoid"].unique()).sort_values()
    if scenario == "A":
        existing = pd.read_parquet(prepare.TABULAR_PATH, columns=spec.KEY)
        pd.testing.assert_frame_equal(data[spec.KEY], existing, check_dtype=False)
        sequence = prepare.SEQUENCE_PATH
    else:
        sequence = directory / prepare.SEQUENCE_PATH.name
        prepare.write_sequences(data, geoids, output=sequence)
    predictors = spec.HISTORY + spec.TEMPORAL
    tabular = data[[*spec.KEY, "target", "usable_from_local", *predictors]].copy()
    tabular["cbg_index"] = geoids.get_indexer(tabular["geoid"]).astype("int16")
    tabular["sequence_row"] = np.arange(len(data), dtype="int32")
    tabular.to_parquet(directory / prepare.TABULAR_PATH.name, index=False, compression="zstd")
    manifest = {"scenario": scenario, "maturity_days": maturity, "n_cbgs": len(geoids),
                "sequence_shape": [len(tabular), 52, 4], "mlp_continuous": predictors,
                "geoid_to_index": {geoid: index for index, geoid in enumerate(geoids)}}
    (directory / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return sequence


def deep_sensitivity(scenario, maturity):
    training = import_module("13_train_mlp")
    cnn = import_module("14_train_cnn")
    torch = training.torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    directory = OUTPUT / f"dl_{scenario}_{maturity}"
    sequence = prepare_sensitivity_data(scenario, maturity, directory, training.prepare)
    for architecture, builder in (("mlp", training.build), ("cnn", cnn.build)):
        dataset = training.Dataset(architecture, device, directory=directory, sequence_path=sequence)
        for loss in training.LOSSES:
            model_name = f"{architecture}_{loss}"
            settings = json.loads(training.setting_path(architecture, loss).read_text(encoding="utf-8"))
            parts, fits = [], []
            for date, block in spec.test_quarters(dataset.rows):
                mature = spec.training_rows(dataset.rows, date)
                with protocol.ResourceMeasurement() as use:
                    model, scaler, *_ = training.train(dataset, builder, settings["config"], loss, mature, date,
                                                        epochs=settings["epochs"])
                    forecast = training.mean_prediction(dataset, model, dataset.indexes(block.index),
                                                        scaler).cpu().numpy()
                parts.append(protocol.predictions(block, forecast, model_name, scenario, maturity, date,
                                                  "phase6_sensitivity"))
                fits.append(protocol.fit_record(mature, date, use))
                print(f"{scenario}/{maturity} {model_name} at {date.date()}: {use.seconds:.1f}s", flush=True)
            pd.concat(parts, ignore_index=True).to_parquet(directory / f"{model_name}.parquet", index=False)
            pd.DataFrame(fits).to_csv(directory / f"{model_name}_fits.csv", index=False)
        del dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--window", type=int, choices=WINDOWS[:-1])
    options.add_argument("--sensitivity", choices=("B180", "A365"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.window:
        lookback(args.window)
    else:
        deep_sensitivity(args.sensitivity[0], int(args.sensitivity[1:]))


if __name__ == "__main__":
    main()
