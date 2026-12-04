"""Tune and refit a standardized, categorical-CBG Poisson regression."""

import argparse
from importlib import import_module

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

protocol = import_module("06_train_baselines")
spec = protocol.data_spec
FEATURES = [*spec.FEATURES, "geoid"]


def build(config):
    transform = ColumnTransformer([
        ("count_history", Pipeline([("log1p", FunctionTransformer(np.log1p)), ("scale", StandardScaler())]),
         spec.HISTORY),
        ("continuous", StandardScaler(), spec.TEMPORAL + spec.SPATIAL),
        ("cbg", OneHotEncoder(handle_unknown="ignore"), ["geoid"]),
    ], sparse_threshold=1.0)
    return Pipeline([
        ("transform", transform),
        ("regressor", PoissonRegressor(max_iter=400, tol=1e-5, solver="lbfgs", **config)),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("tune", "test"))
    parser.add_argument("--maturity", type=int, choices=(180, 365), default=180)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "tune":
        protocol.tune("poisson", build, [{"alpha": alpha} for alpha in (0.001, 0.01, 0.05, 0.2)], FEATURES)
    else:
        protocol.run_test("poisson", build, FEATURES, maturity=args.maturity,
                          experiment="main" if args.maturity == 180 else "maturity", workers=args.workers)
