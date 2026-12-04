"""Read-only release checks. Local-artifact checks skip on a public clone."""

import ast
from hashlib import file_digest
from importlib import import_module
import json
import os
from pathlib import Path
import re
import sys
import unittest
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
from scipy.special import xlogy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = import_module("05_prepare_modeling_data")
REQUIRE_LOCAL = os.environ.get("AUSTIN_REQUIRE_LOCAL_ARTIFACTS") == "1"
PREDICTION_NAMES = (
    "baselines", "poisson_main_A_180", "poisson_maturity_A_365",
    "random_forest_main_A_180", "random_forest_maturity_A_365",
    "xgboost_main_A_180", "xgboost_geography_B_180", "xgboost_maturity_A_365",
    "xgboost_ablation_a_A_180", "xgboost_ablation_b_A_180", "xgboost_ablation_c_A_180",
    "dl_mlp_mse", "dl_mlp_poisson_nll", "dl_cnn_mse", "dl_cnn_poisson_nll",
)
MODEL_LABELS = {
    "mlp_mse": "MLP · MSE", "mlp_poisson_nll": "MLP · Poisson NLL",
    "cnn_mse": "1D CNN · MSE", "cnn_poisson_nll": "1D CNN · Poisson NLL",
    "xgboost": "XGBoost", "random_forest": "Random forest", "poisson": "Poisson regression",
    "rolling_4w_average": "Four-week mean", "last_week_naive": "Last week",
    "seasonal_naive": "Seasonal naive", "zero_prediction": "Zero prediction",
}


def test_reference(scenario, maturity):
    frame = spec.load_data(scenario, maturity)
    test = frame.loc[frame["week_start"].between(spec.TEST_START, spec.TEST_STOP, inclusive="left")]
    return test.set_index(spec.KEY)["target"].sort_index()


def metrics(y, prediction):
    y = np.asarray(y, dtype=float)
    p = np.asarray(prediction, dtype=float)
    mu = np.maximum(p, 1e-6)
    return np.asarray([np.abs(y - p).mean(), np.sqrt(np.mean((y - p) ** 2)),
                       np.mean(2 * (xlogy(y, y / mu) - y + mu))])


class PublicationChecks(unittest.TestCase):
    def need(self, paths):
        absent = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
        if absent and REQUIRE_LOCAL:
            self.fail("Missing local artifacts: " + ", ".join(absent))
        if absent:
            self.skipTest("Local build artifacts are excluded from publication.")

    def test_python_syntax_and_duplicate_scripts(self):
        scripts = sorted((ROOT / "scripts").glob("*.py"))
        self.assertGreaterEqual(len(scripts), 17)
        digests = set()
        for path in [*scripts, *sorted((ROOT / "tests").glob("*.py"))]:
            source = path.read_text(encoding="utf-8")
            compile(source, str(path), "exec")
            with path.open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
            self.assertNotIn(digest, digests, path.name)
            digests.add(digest)
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertIsNone(re.match(r"^[A-Za-z]:[\\/]", node.value), path.name)

    def test_document_links_and_figures(self):
        public = [ROOT / "README.md", ROOT / "data" / "README.md",
                  *(ROOT / "reports" / name for name in (
                      "final_project_report.md", "08_final_research_analysis.md", "09_limitations_and_future_work.md",
                      "resume_project_summary.md", "reproduction.md", "final_completion_checklist.md"))]
        files = public
        if REQUIRE_LOCAL:
            files = sorted(set(public) | set((ROOT / "reports").rglob("*.md")) |
                           set((ROOT / "results").rglob("*.md")))
        for path in files:
            body = path.read_text(encoding="utf-8")
            if path in public:
                self.assertIsNone(re.search(r"\b[A-Za-z]:[\\/](?!/)", body), path.name)
            for link in re.findall(r"\]\(([^)\s]+)\)", body):
                parsed = urlsplit(link)
                if not parsed.scheme and parsed.path:
                    self.assertTrue((path.parent / unquote(parsed.path)).exists(), (path.name, link))
        from PIL import Image
        numbered = sorted((ROOT / "results" / "figures").glob("figure_*.png"))
        self.assertEqual(len(numbered), 8)
        for path in [*numbered, *[p for p in (ROOT / "results" / "figures").glob("*.png") if p not in numbered],
                     *(ROOT / "results" / "eda").glob("*.png")]:
            with Image.open(path) as image:
                self.assertGreaterEqual(image.width, 1000)
                image.verify()

    def test_published_tables_match_saved_csv(self):
        values = pd.read_csv(spec.METRICS / "final_model_comparison.csv")
        self.assertEqual(len(values), 11)
        self.assertTrue(values["n"].eq(125_424).all())
        for path in [ROOT / "README.md", ROOT / "reports" / "final_project_report.md"]:
            body = path.read_text(encoding="utf-8")
            for row in values.itertuples(index=False):
                expected = (f"| {MODEL_LABELS[row.model]} | {row.mae:.4f} | "
                            f"{row.rmse:.4f} | {row.poisson_deviance:.4f} |")
                self.assertIn(expected, body, path.name)
        for path in (ROOT / "results").rglob("*.csv"):
            self.assertFalse(pd.read_csv(path).empty, str(path.relative_to(ROOT)))

    def test_archived_input_hashes_and_asof_features(self):
        source = ROOT / "Crime_Reports_20261203.csv"
        geo = ROOT / "data" / "geography"
        hashes = {
            source: "ead3d7468e226fe900b30a88d3f7a076baf7f1cbaed3c8c4f4a39212bfaaaf8d",
            geo / "tl_2010_48_bg10.zip": "9aa8d5f26651fd45e3d04766bfd0077fd29444fae67661a1f82a693e901bab1d",
            geo / "tl_2010_48_place10.zip": "f6a05009163b8d8515cb5e37b9f15486c9c64f082fe1d28298a7dab62eecbd2e",
            geo / "tl_2020_48_bg.zip": "c41e2e1da261d381fe87385640afc1230cbc7fb17e9e1d2a585c2e642ae23acb",
            geo / "tl_2020_48_place.zip": "52dd19aeF521cac977c3093d68267e4b1128448f002938a225550e84cd14ff6b".lower(),
        }
        self.need([*hashes, spec.PROCESSED / spec.FILES[1]])
        for path, expected in hashes.items():
            with path.open("rb") as handle:
                self.assertEqual(file_digest(handle, "sha256").hexdigest(), expected, path.name)
        columns = [*spec.KEY, "eligible_a", "eligible_b", *spec.HISTORY]
        features = pd.read_parquet(spec.PROCESSED / spec.FILES[1], columns=columns)
        invalid, dates = spec.audit_source_counts(features)
        self.assertEqual(len(dates), 4)
        self.assertEqual(invalid["A"]["negative_delay"], 1)

    def test_panel_keys_alignment_and_label_maturity(self):
        self.need([spec.PROCESSED / name for name in spec.FILES])
        occ, features, labels = [pd.read_parquet(spec.PROCESSED / name) for name in spec.FILES]
        keys = pd.MultiIndex.from_frame(occ[spec.KEY]).sort_values()
        for frame in (occ, features, labels):
            self.assertFalse(frame.duplicated(spec.KEY).any())
            self.assertTrue(pd.MultiIndex.from_frame(frame[spec.KEY]).sort_values().equals(keys))
            self.assertTrue(frame["week_start"].dt.day_of_week.eq(0).all())
            self.assertTrue(frame["week_end"].sub(frame["week_start"]).dt.days.eq(6).all())
        self.assertTrue(features["forecast_origin_local"].dt.tz_localize(None).eq(features["week_start"]).all())
        self.assertTrue(features["history_available_through_date"].eq(
            features["week_start"] - pd.Timedelta(days=1)).all())
        self.assertFalse(any(name.startswith(("target_", "maturity_", "clearance")) for name in features))
        for days in (90, 180, 365):
            local = labels[f"usable_from_local_{days}d"]
            self.assertEqual(str(local.dt.tz), spec.TZ)
            self.assertTrue(local.dt.tz_localize(None).eq(labels["week_end"] + pd.Timedelta(days=days + 1)).all())
            self.assertTrue(labels.loc[~labels["complete_week"], f"target_count_{days}d"].isna().all())
        for path in [*spec.METRICS.glob("*_fits.csv"),
                     *(ROOT / "results" / "deep_learning").glob("*_fits.csv"),
                     *(ROOT / "results" / "phase6").rglob("*_fits.csv")]:
            fits = pd.read_csv(path)
            self.assertEqual(len(fits), 16, path.name)
            cutoffs = pd.to_datetime(fits["fit_date"]).dt.tz_localize(spec.TZ).dt.tz_convert("UTC")
            available = pd.to_datetime(fits["latest_label_availability"], utc=True, format="mixed")
            self.assertTrue(available.le(cutoffs).all(), path.name)

    def test_predictions_reproduce_final_metrics(self):
        paths = [spec.PREDICTIONS / f"{name}.parquet" for name in PREDICTION_NAMES]
        self.need(paths + [spec.PROCESSED / name for name in spec.FILES[1:]])
        expected = {(s, d): test_reference(s, d) for s, d in (("A", 180), ("B", 180), ("A", 365))}
        final = pd.read_csv(spec.METRICS / "final_model_comparison.csv").set_index("model")
        reference = expected["A", 180]
        scored = set()
        for path in paths:
            raw = pd.read_parquet(path)
            for (scenario, maturity, name), group in raw.groupby(["scenario", "maturity_days", "model"]):
                rows = group.set_index(spec.KEY).sort_index()
                target = expected[scenario, maturity]
                self.assertTrue(rows.index.is_unique and rows.index.equals(target.index), path.name)
                np.testing.assert_array_equal(rows["target"], target)
                self.assertTrue(np.isfinite(rows["prediction"]).all() and rows["prediction"].ge(0).all())
                if scenario == "A" and maturity == 180 and "_ablation_" not in path.stem:
                    np.testing.assert_allclose(metrics(target, rows["prediction"]),
                                               final.loc[name, ["mae", "rmse", "poisson_deviance"]].to_numpy(float))
                    scored.add(name)
        np.testing.assert_allclose(metrics(reference, np.zeros(len(reference))),
                                   final.loc["zero_prediction", ["mae", "rmse", "poisson_deviance"]].to_numpy(float))
        self.assertEqual(scored | {"zero_prediction"}, set(final.index))

    def test_all_saved_model_checkpoints(self):
        paths = sorted(spec.MODELS.rglob("*.joblib"))
        networks = sorted((spec.MODELS / "deep_learning").rglob("*.pt"))
        if not paths and not networks and not REQUIRE_LOCAL:
            self.skipTest("Weights are excluded from publication.")
        self.assertEqual(len(paths), 160)
        self.assertEqual(len(networks), 64)
        from joblib import load
        import torch
        # Deserialize only the trusted, locally generated project artifacts.
        for path in paths:
            model = load(path)
            self.assertTrue(callable(model.predict), path.name)
            self.assertGreater(model.n_features_in_, 0, path.name)
        for path in networks:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            self.assertTrue(checkpoint["state_dict"], path.name)
            self.assertTrue(torch.isfinite(checkpoint["scaler_center"]).all(), path.name)
            self.assertTrue(checkpoint["scaler_scale"].gt(0).all(), path.name)
            self.assertEqual(checkpoint["n_cbgs"], 603, path.name)
        for name in ("poisson", "random_forest", "xgboost"):
            self.assertTrue(json.loads((spec.MODELS / f"{name}_frozen_parameters.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
