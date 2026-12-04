"""Tune and refit a Poisson-split random forest."""

import argparse
from importlib import import_module

from sklearn.ensemble import RandomForestRegressor

protocol = import_module("06_train_baselines")
spec = protocol.data_spec

# Fixed bootstrap size keeps the repeated expanding fits practical.
CANDIDATES = [
    dict(n_estimators=16, max_depth=6, min_samples_leaf=25, max_features=0.35),
    dict(n_estimators=24, max_depth=9, min_samples_leaf=30, max_features=0.55),
    dict(n_estimators=32, max_depth=11, min_samples_leaf=50, max_features=0.35),
    dict(n_estimators=24, max_depth=12, min_samples_leaf=90, max_features=0.75),
]


def build(config):
    return RandomForestRegressor(criterion="poisson", random_state=spec.SEED, n_jobs=protocol.JOBS,
                                 bootstrap=True, max_samples=80_000, **config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("tune", "test"))
    parser.add_argument("--maturity", type=int, choices=(180, 365), default=180)
    args = parser.parse_args()
    if args.stage == "tune":
        protocol.tune("random_forest", build, CANDIDATES, spec.FEATURES)
    else:
        protocol.run_test("random_forest", build, spec.FEATURES, maturity=args.maturity,
                          experiment="main" if args.maturity == 180 else "maturity")
