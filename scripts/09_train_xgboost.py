"""Tune both XGBoost objectives, then run frozen quarterly and sensitivity fits."""

import argparse
from importlib import import_module

from xgboost import XGBRegressor

protocol = import_module("06_train_baselines")
spec = protocol.data_spec
CONFIGS = [
    dict(n_estimators=95, max_depth=3, learning_rate=0.10, subsample=0.90,
         colsample_bytree=0.85, min_child_weight=8, reg_lambda=2),
    dict(n_estimators=145, max_depth=5, learning_rate=0.08, subsample=0.80,
         colsample_bytree=0.80, min_child_weight=15, reg_lambda=4),
    dict(n_estimators=185, max_depth=6, learning_rate=0.055, subsample=0.95,
         colsample_bytree=1.0, min_child_weight=30, reg_lambda=8),
]
ABLATIONS = {
    "ablation_a": spec.HISTORY,
    "ablation_b": spec.HISTORY + spec.TEMPORAL,
    "ablation_c": spec.HISTORY + spec.SPATIAL,
}


def build(config, validation=False):
    return XGBRegressor(tree_method="hist", max_bin=96, eval_metric="mae", random_state=spec.SEED,
                        n_jobs=protocol.JOBS, verbosity=0, early_stopping_rounds=15 if validation else None,
                        **config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("tune", "test"))
    parser.add_argument("--experiment", default="all",
                        choices=("all", "main", *ABLATIONS, "geography", "maturity"))
    args = parser.parse_args()
    if args.stage == "tune":
        candidates = [dict(config, objective=objective) for objective in ("reg:squarederror", "count:poisson")
                      for config in CONFIGS]
        protocol.tune("xgboost", lambda config: build(config, validation=True), candidates, spec.FEATURES,
                      early_stopping=True)
    else:
        experiments = {"main": ("A", 180, spec.FEATURES),
                       **{name: ("A", 180, columns) for name, columns in ABLATIONS.items()},
                       "geography": ("B", 180, spec.FEATURES), "maturity": ("A", 365, spec.FEATURES)}
        for name, (scenario, maturity, columns) in experiments.items():
            if args.experiment in ("all", name):
                protocol.run_test("xgboost", build, columns, scenario, maturity, experiment=name)
