"""Phase 9 Automated Test Suite: Spatial Weights, Leak-Free S1/M1 Future Perturbation,
Two-Stage Refit Isolation, Prediction Integrity, and Quarantine Enforcement.
"""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

os.environ.update(PYTHONDONTWRITEBYTECODE="1")

import numpy as np
import pandas as pd
import pytest
import torch

O = Path(__file__).resolve().parent
RE = O.parent
sys.path.insert(0, str(RE))
sys.path.insert(0, str(RE / "phase8a"))
sys.path.insert(0, str(O))

from config import RAW, spec
from rebuild import asof, panel, universe
import train as p8a_train
from weights_p9 import load_p9_weights
from features_p9 import M1_COLS, S1_COLS, build_m1_features, build_s1_features
from evaluate_p9 import P9_MODELS

QUARANTINE_DATE = pd.Timestamp("2024-07-01")
QUARANTINE_UTC = pd.Timestamp("2024-07-01", tz="UTC")


# =====================================================================
# 1. Spatial Weights Matrix Validity & Negative Control Tests
# =====================================================================
def test_spatial_weights_validity_and_shuffle_control():
    weights, geoids, meta = load_p9_weights()
    assert len(geoids) == 603
    assert set(weights.keys()) == {"W_queen_1nn", "W_knn6", "W_dist_decay", "W_shuffled"}

    for name, W in weights.items():
        assert W.shape == (603, 603), f"{name}: bad shape"
        assert np.isfinite(W).all(), f"{name}: non-finite"
        assert np.all(W >= 0.0), f"{name}: negative entries"
        assert np.allclose(np.diag(W), 0.0, atol=1e-15), f"{name}: non-zero diagonal"
        assert np.allclose(W.sum(axis=1), 1.0, atol=1e-12), f"{name}: row sums != 1.0"

    # W_queen_1nn resolves all 3 Phase 8C islands and keeps binary symmetry
    Wq = weights["W_queen_1nn"]
    assert ((Wq > 0) == (Wq.T > 0)).all()

    # W_shuffled must preserve exact degree distribution of W_queen_1nn while destroying geography
    Ws = weights["W_shuffled"]
    assert sorted((Wq > 0).sum(axis=1).tolist()) == sorted((Ws > 0).sum(axis=1).tolist())
    overlap = float(((Ws > 0) & (Wq > 0)).sum() / (Wq > 0).sum())
    corr = float(np.corrcoef(Wq.ravel(), Ws.ravel())[0, 1])
    assert overlap < 0.05, f"W_shuffled edge overlap too high: {overlap}"
    assert abs(corr) < 0.05, f"W_shuffled correlation with W_queen_1nn too high: {corr}"

    # Static geometric prior sigma_km must be positive and derived from Queen edges
    assert 0.5 < float(meta["sigma_km"]) < 3.0


# =====================================================================
# 2. Strict Future Perturbation Anti-Leakage Test (Raw Crime 100x + Panel 100x)
# =====================================================================
def test_s1_m1_raw_crime_100x_future_perturbation():
    """Amplify all raw crime records reported >= cutoff (including past-occurred delayed reports)
    by 100x, rebuild As-of features + S1 (all 4 matrices) + M1, and assert exact 0.0 diff at/before cutoff.
    """
    t_cut = pd.Timestamp("2017-01-02")
    end = t_cut + pd.Timedelta(days=13)  # strictly within 2017Q1, never touches 2024-07-01+
    weeks = panel.WEEKS[panel.WEEKS <= end]
    u = universe().query("eligible_a").reset_index(drop=True)
    ids = pd.Index(sorted(u.geoid))
    weights, w_geoids, _ = load_p9_weights()
    assert w_geoids.equals(ids.astype(str))

    chunks = []
    for x in pd.read_csv(
        RAW,
        usecols=["Category Description", "Census Block Group", "Occurred Date", "Report Date"],
        dtype="string",
        keep_default_na=False,
        chunksize=100000,
    ):
        o = pd.to_datetime(x["Occurred Date"], format="%m/%d/%Y", errors="coerce")
        r = pd.to_datetime(x["Report Date"], format="%m/%d/%Y", errors="coerce")
        chunks.append(x[o.le(end) & r.le(end)])
    raw = pd.concat(chunks, ignore_index=True)

    rep_dt = pd.to_datetime(raw["Report Date"], format="%m/%d/%Y")
    future_reported = raw[rep_dt >= t_cut]
    assert len(future_reported) > 0

    # Include explicit delayed crime (occurred BEFORE cutoff, reported ON/AFTER cutoff) and amplify 100x
    delayed = future_reported.iloc[:5].copy()
    delayed["Occurred Date"] = "12/28/2016"
    delayed["Report Date"] = "01/02/2017"
    delayed["Category Description"] = "Theft"
    delayed["Census Block Group"] = ids[0][2:]

    # 100x amplification of post-cutoff reported records (original + 99 copies + 100 delayed copies)
    pert_block = pd.concat([future_reported] * 99 + [delayed] * 100, ignore_index=True)
    raw_perturbed = pd.concat([raw, pert_block], ignore_index=True)

    outputs = []
    for frame in [raw, raw_perturbed]:
        with (
            patch.object(panel, "END", end),
            patch.object(panel, "WEEKS", weeks),
            patch.object(asof, "WEEKS", weeks),
            patch.object(pd, "read_csv", return_value=(frame.iloc[i : i + 100000] for i in range(0, len(frame), 100000))),
        ):
            ev, o_s, r_s = panel.read_source(RAW)
            p_df = panel.build_panel(ev, u, panel.coverage_calendar(o_s, r_s))
            _, known = asof.event_coordinates(ev, ids)
            f_df = asof.make_features(p_df, known, ids, r_s)
            f_df = f_df[f_df.week_start >= pd.Timestamp("2016-10-03")].sort_values(["week_start", "geoid"], ignore_index=True)
            s1_map = {wn: build_s1_features(f_df, W, w_geoids) for wn, W in weights.items()}
            m1_df = build_m1_features(f_df, w_geoids)
            mask = f_df.week_start <= t_cut
            outputs.append((f_df.loc[mask, spec.FEATURES].to_numpy(), {wn: df.loc[mask].to_numpy() for wn, df in s1_map.items()}, m1_df.loc[mask].to_numpy()))

    base_s0, base_s1, base_m1 = outputs[0]
    pert_s0, pert_s1, pert_m1 = outputs[1]
    np.testing.assert_array_equal(base_s0, pert_s0)
    np.testing.assert_array_equal(base_m1, pert_m1)
    for wn in weights:
        np.testing.assert_array_equal(base_s1[wn], pert_s1[wn])


def test_s1_m1_panel_future_100x_perturbation():
    """Panel-level check: 100x scaling of all rows after t_cut leaves S1 & M1 at/before t_cut bit-identical."""
    d = p8a_train.load()
    d_sub = d[d.week_start.between("2017-01-02", "2018-06-25")].sort_values(["week_start", "geoid"], ignore_index=True)
    weights, w_geoids, _ = load_p9_weights()
    t_cut = pd.Timestamp("2018-01-01")

    d_pert = d_sub.copy()
    future_mask = d_pert.week_start > t_cut
    for col in spec.HISTORY:
        d_pert.loc[future_mask, col] = d_pert.loc[future_mask, col] * 100.0
    d_pert.loc[d_pert.week_start >= t_cut, "target"] = d_pert.loc[d_pert.week_start >= t_cut, "target"] * 100

    pre_mask = d_sub.week_start <= t_cut
    np.testing.assert_array_equal(
        build_m1_features(d_sub, w_geoids).loc[pre_mask].to_numpy(),
        build_m1_features(d_pert, w_geoids).loc[pre_mask].to_numpy(),
    )
    for wn, W in weights.items():
        np.testing.assert_array_equal(
            build_s1_features(d_sub, W, w_geoids).loc[pre_mask].to_numpy(),
            build_s1_features(d_pert, W, w_geoids).loc[pre_mask].to_numpy(),
        )


# =====================================================================
# 3. Two-Stage Refit Anti-Leakage & Scaler Isolation Test
# =====================================================================
def test_two_stage_refit_maturity_and_scaler_isolation():
    """Assert Stage 2 strictly uses mature `a` (usable_from_local <= fit_date), matches Stage 1 best_epoch,
    and fits its float64 centered scaler ONLY on `a` (never on test `b`).
    """
    d = p8a_train.load()
    settings = json.loads((O / "settings.json").read_text(encoding="utf-8"))
    primary_w = settings["primary_w"]
    weights, w_geoids, _ = load_p9_weights()
    s1_df = build_s1_features(d, weights[primary_w], w_geoids)
    m1_df = build_m1_features(d, w_geoids)

    manifest = pd.read_csv(O / "training_manifest.csv")
    m1_rows = manifest[manifest.model == "mlp_pois_s1_m1_ep20"].set_index("quarter")
    m2_rows = manifest[manifest.model == "mlp_pois_s1_m1_2stage"].set_index("quarter")
    assert len(m1_rows) == 12 and len(m2_rows) == 12

    base_cols = list(spec.HISTORY + spec.TEMPORAL)
    for q, b, a, tr, h in p8a_train.splits(d):
        fit_t = b.forecast_origin_local.min()
        r1 = m1_rows.loc[q]
        r2 = m2_rows.loc[q]

        # Stage 2 epoch strictly comes from Stage 1 double-gated internal validation
        assert int(r2["best_epoch"]) == int(r1["best_epoch"]) == int(r2["stage1_best_epoch"])
        # Stage 2 training sample size strictly equals mature `a` and satisfies maturity cutoff
        assert int(r2["n_train"]) == len(a)
        assert pd.Timestamp(r2["train_available"]) <= fit_t
        assert pd.Timestamp(r2["latest_eligible"]) <= fit_t
        assert pd.Timestamp(r2["last_train"]) == a.week_start.max()
        assert pd.Timestamp(r2["last_train"]) > pd.Timestamp(r1["last_train"])

        # Recompute float64 centered scaler on `a` ONLY and assert exact match with saved best.pt
        cp = torch.load(O / "runs" / q / "mlp_pois_s1_m1_2stage" / "best.pt", map_location="cpu", weights_only=True)
        assert int(cp["scaler_n_rows"]) == len(a)
        assert int(cp["epoch"]) == int(r1["best_epoch"])
        ax = pd.concat([a[base_cols], s1_df.loc[a.index], m1_df.loc[a.index]], axis=1).to_numpy(dtype=np.float64)
        exp_mean = ax.mean(axis=0)
        exp_var = ((ax - exp_mean) ** 2).mean(axis=0)
        exp_scale = np.where(exp_var > 1e-9, np.sqrt(exp_var), 1.0)
        np.testing.assert_allclose(cp["mean"].numpy(), exp_mean, rtol=1e-7, atol=1e-6)
        np.testing.assert_allclose(cp["scale"].numpy(), exp_scale, rtol=1e-7, atol=1e-6)


# =====================================================================
# 4. Prediction Completeness, Alignment, Diagnostics, & Quarantine Enforcement
# =====================================================================
def test_prediction_completeness_alignment_and_quarantine():
    base = pd.read_parquet(RE / "validation_baselines.parquet").sort_values(["week_start", "geoid"], ignore_index=True)
    p9 = pd.read_parquet(O / "validation_predictions.parquet")

    assert len(p9) == len(P9_MODELS) * 94671
    assert set(p9.model.unique()) == set(P9_MODELS)
    assert not p9.isna().any().any()
    assert np.isfinite(p9.predicted_count.values).all()
    assert (p9.predicted_count.values >= 0).all()

    # Strict quarantine & temporal boundary enforcement
    assert p9.week_start.min() == pd.Timestamp("2017-01-02")
    assert p9.week_start.max() == pd.Timestamp("2019-12-30")
    assert p9.week_start.lt(QUARANTINE_DATE).all()
    cutoffs = pd.to_datetime(p9.training_cutoff, utc=True)
    origins = pd.to_datetime(p9.forecast_origin, utc=True)
    latest_elig = pd.to_datetime(p9.latest_eligible_label_date, utc=True)
    assert cutoffs.le(origins).all()
    assert latest_elig.le(cutoffs).all()
    assert origins.lt(QUARANTINE_UTC).all()

    for name, g in p9.groupby("model"):
        g = g.sort_values(["week_start", "geoid"], ignore_index=True)
        assert len(g) == 94671 and g.week_start.nunique() == 157 and g.geoid.nunique() == 603
        assert not g.duplicated(spec.KEY).any()
        np.testing.assert_array_equal(g.geoid.values, base.geoid.values)
        np.testing.assert_array_equal(g.week_start.values, base.week_start.values)
        np.testing.assert_array_equal(g.actual_count.values, base.target.values)


def test_outputs_calibration_and_diagnostics_integrity():
    required = [
        "spatial_weights_p9.npz",
        "validation_predictions.parquet",
        "model_metrics.csv",
        "bootstrap_comparisons.csv",
        "calibration_metrics.csv",
        "residual_diagnostics_comparison.csv",
        "xgb_feature_importance.csv",
        "fig1_ablation_metrics_ci.png",
        "fig2_residual_moran_acf_reduction.png",
        "fig3_two_stage_bias_and_importance.png",
    ]
    for fn in required:
        p = O / fn
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty: {fn}"

    boot = pd.read_csv(O / "bootstrap_comparisons.csv")
    assert set(boot.block.unique()) == {4, 13, 26}
    assert (boot.draws == 5000).all()
    assert (boot.lower <= boot.upper).all()

    cal = pd.read_csv(O / "calibration_metrics.csv")
    assert (cal.boot_converged == 5000).all()
    spot = pd.read_csv(O / "irls_spot_checks.csv")
    assert (spot.max_beta_error < 1e-7).all()

    rdf = pd.read_csv(O / "residual_diagnostics_comparison.csv")
    assert np.isfinite(rdf[["moran_raw_mean", "moran_pearson_mean", "city_acf_lag1", "city_acf_lag13"]]).all().all()

    imp = pd.read_csv(O / "xgb_feature_importance.csv")
    assert abs(float(imp.total_gain_share.sum()) - 1.0) < 1e-9
