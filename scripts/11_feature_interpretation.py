"""Compute held-out built-in, permutation, and exact XGBoost TreeSHAP outputs."""

from importlib import import_module
import re

from joblib import load
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import DMatrix

protocol = import_module("06_train_baselines")
spec = protocol.data_spec
GROUPS = {
    "short_history_1_to_8w": [f for f in spec.HISTORY if re.search(r"_(1|2|4|8)$", f)],
    "long_history_13_to_52w": [f for f in spec.HISTORY if re.search(r"_(13|26|52)$", f)],
    "temporal": spec.TEMPORAL,
    "spatial": spec.SPATIAL,
}
assert sorted(f for group in GROUPS.values() for f in group) == sorted(spec.FEATURES)


def feature_group(feature):
    return next(group for group, features in GROUPS.items() if feature in features)


def predict(model, values):
    return np.maximum(model.predict(values), 0)


def permutation(model, x, y, model_name, orders):
    baseline = mean_absolute_error(y, predict(model, x))
    records = []
    for kind, entries in (("feature", {name: [name] for name in x.columns}), ("group", GROUPS)):
        for name, columns in entries.items():
            deltas = []
            shuffled = x.copy()
            for order in orders:
                shuffled[columns] = x.iloc[order][columns].to_numpy()
                deltas.append(mean_absolute_error(y, predict(model, shuffled)) - baseline)
            records.append({"model": model_name, "kind": kind, "feature_or_group": name,
                            "n_rows": len(x), "repeats": len(orders), "baseline_mae": baseline,
                            "mean_mae_increase": np.mean(deltas), "std_mae_increase": np.std(deltas, ddof=1)})
    return records


def main():
    importance_path = spec.ROOT / "results" / "feature_importance"
    shap_path = spec.ROOT / "results" / "shap"
    importance_path.mkdir(parents=True, exist_ok=True)
    shap_path.mkdir(parents=True, exist_ok=True)
    with protocol.ResourceMeasurement() as usage:
        data = spec.load_data()
        quarter, test = list(spec.test_quarters(data))[-1]
        filename = f"{quarter.date()}.joblib"
        sample = test.sample(n=min(4096, len(test)), random_state=spec.SEED).sort_values(spec.KEY)
        x, y = sample[spec.FEATURES], sample["target"]
        generator = np.random.default_rng(spec.SEED)
        orders = [generator.permutation(len(x)) for _ in range(3)]
        fitted = {name: load(spec.MODELS / f"{name}_main_A_180" / filename)
                  for name in ("random_forest", "xgboost")}
        built_in = pd.concat([
            pd.DataFrame({"model": name, "feature": spec.FEATURES, "importance": model.feature_importances_,
                          "importance_type": "normalized_poisson_impurity_decrease" if name == "random_forest"
                          else "normalized_average_split_gain"})
            for name, model in fitted.items()
        ], ignore_index=True)
        built_in["group"] = built_in["feature"].map(feature_group)
        built_in.to_csv(importance_path / "built_in_importance.csv", index=False)
        perm = pd.DataFrame([row for name, model in fitted.items() for row in permutation(model, x, y, name, orders)])
        perm.to_csv(importance_path / "permutation_importance.csv", index=False)

        shap_sample = sample.sample(n=min(1024, len(sample)), random_state=spec.SEED).sort_values(spec.KEY)
        booster = fitted["xgboost"].get_booster()
        matrix = DMatrix(shap_sample[spec.FEATURES], nthread=protocol.JOBS)
        values = booster.predict(matrix, pred_contribs=True, approx_contribs=False)
        margin = booster.predict(matrix, output_margin=True)
        np.testing.assert_allclose(values.sum(axis=1), margin, rtol=1e-4, atol=1e-5)
        per_row = pd.concat([shap_sample[[*spec.KEY, "target"]].reset_index(drop=True),
                             pd.DataFrame(values, columns=[*spec.FEATURES, "bias"])], axis=1)
        per_row["raw_margin"] = margin
        per_row.to_parquet(shap_path / "xgboost_tree_shap.parquet", index=False, compression="zstd")
        summary = pd.DataFrame({"feature": spec.FEATURES, "mean_abs_shap": np.abs(values[:, :-1]).mean(axis=0),
                                "mean_signed_shap": values[:, :-1].mean(axis=0)})
        summary["group"] = summary["feature"].map(feature_group)
        summary = summary.sort_values("mean_abs_shap", ascending=False)
        summary.to_csv(shap_path / "xgboost_shap_summary.csv", index=False)
    grouped = perm.loc[perm["kind"].eq("group")].pivot(index="feature_or_group", columns="model",
                                                     values="mean_mae_increase").round(5)
    top = summary.head(8)[["feature", "group", "mean_abs_shap"]].round(5)
    sections = [
        f"The final-quarter models fit on {quarter.date()} are interpreted on fixed holdout samples from "
        f"that quarter. Built-in importance comes from Poisson impurity decrease for random forest and "
        "split gain for XGBoost. These are model-specific scales. Held-out permutation importance measures "
        "the increase in MAE over three seeded shuffles of 4,096 rows.",
        "Grouped permutations shuffle all columns of each group together, preserving their internal "
        "relationships. They can disrupt correlations with other groups. Positive values mean the fitted "
        "model predicted worse when the group was shuffled. The chronological ablation compares refits "
        "and addresses a different question.",
        spec.table(["Feature group", *grouped.columns], list(grouped.reset_index().itertuples(index=False, name=None))),
        f"Short-history permutation importance for XGBoost was "
        f"{grouped.loc['short_history_1_to_8w', 'xgboost']:+.5f} MAE versus "
        f"{grouped.loc['long_history_13_to_52w', 'xgboost']:+.5f} for long history, "
        f"{grouped.loc['temporal', 'xgboost']:+.5f} for calendar variables and "
        f"{grouped.loc['spatial', 'xgboost']:+.5f} for spatial variables.",
        "Exact native TreeSHAP contributions were computed on 1,024 held-out rows and sum with the bias "
        "to the raw model margin. The following list ranks features by mean absolute contribution. "
        "Correlated inputs can share or substitute attribution. These results describe predictive behavior "
        "and do not establish causal effects.",
        spec.table(list(top.columns), list(top.itertuples(index=False, name=None))),
        f"Interpretation took {usage.seconds:.1f} seconds with sampled peak process RSS {usage.peak_mib:.0f} MiB.",
        "[Built-in importance](built_in_importance.csv) · "
        "[Permutation importance](permutation_importance.csv) · "
        "[SHAP summary](../shap/xgboost_shap_summary.csv) · "
        "[Per-row SHAP](../shap/xgboost_tree_shap.parquet)",
    ]
    (importance_path / "interpretation_notes.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("Wrote feature importance and TreeSHAP outputs.", flush=True)


if __name__ == "__main__":
    main()
