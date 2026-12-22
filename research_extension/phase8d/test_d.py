"""Phase 8D Automated Test Suite: Controlled Loss vs Early Stopping Experiment."""
import json
import os
import sys
from pathlib import Path

os.environ.update(PYTHONDONTWRITEBYTECODE="1")

import numpy as np
import pandas as pd
import pytest

O = Path(__file__).resolve().parent
RE = O.parent
sys.path.insert(0, str(RE))
sys.path.insert(0, str(RE / "phase8a"))
sys.path.insert(0, str(O))

from config import spec
import score as p8a_score
from train_d import ARMS, CFG, EarlyStopper

ARM_NAMES = [a["name"] for a in ARMS]
QUARANTINE_DATE = pd.Timestamp("2024-07-01")


# =====================================================================
# 1. Unit Tests: Early Stopping Metric Selection Logic
# =====================================================================
def test_early_stopper_immediate_minimum_triggers_patience():
    """Synthetic curve peaking best at epoch 1 then degrading -> best_epoch=1, stop_epoch=3."""
    es = EarlyStopper(patience=2, min_delta=1e-5)
    curve = [0.790, 0.795, 0.798, 0.780, 0.770]  # post-stop drops MUST NOT change best_epoch
    for ep, val in enumerate(curve, 1):
        es.step(ep, val)
    es.finalize(len(curve))
    assert es.best_epoch == 1
    assert es.stop_epoch == 3
    assert es.reason == "patience"
    assert abs(es.best - 0.790) < 1e-12


def test_early_stopper_min_delta_threshold():
    """Improvements smaller than min_delta=1e-5 must NOT reset patience or change best_epoch."""
    es = EarlyStopper(patience=2, min_delta=1e-5)
    curve = [1.000000, 0.999995, 0.999991, 0.999900]
    for ep, val in enumerate(curve, 1):
        es.step(ep, val)
    es.finalize(len(curve))
    assert es.best_epoch == 1
    assert es.stop_epoch == 3
    assert es.reason == "patience"


def test_early_stopper_budget_exhaustion():
    """Monotonically improving curve selects the final epoch and ends with reason='budget'."""
    es = EarlyStopper(patience=2, min_delta=1e-5)
    curve = [1.50, 1.40, 1.35, 1.33, 1.32, 1.315, 1.312, 1.310]
    for ep, val in enumerate(curve, 1):
        es.step(ep, val)
    es.finalize(len(curve))
    assert es.best_epoch == 8
    assert es.stop_epoch == 8
    assert es.reason == "budget"
    assert abs(es.best - 1.310) < 1e-12


def test_early_stopper_delayed_recovery_before_patience():
    """One bad epoch followed by a real improvement resets wait counter properly."""
    es = EarlyStopper(patience=2, min_delta=1e-5)
    curve = [1.00, 1.02, 0.98, 0.99, 0.95, 0.96, 0.97, 0.90]
    for ep, val in enumerate(curve, 1):
        es.step(ep, val)
    es.finalize(len(curve))
    assert es.best_epoch == 5
    assert es.stop_epoch == 7
    assert es.reason == "patience"
    assert abs(es.best - 0.95) < 1e-12


def test_early_stopper_rejects_nonfinite():
    es = EarlyStopper(patience=2, min_delta=1e-5)
    es.step(1, 0.8)
    with pytest.raises(ValueError):
        es.step(2, float("nan"))


# =====================================================================
# 2. Cross-Arm Controlled Variables & Data Split Consistency
# =====================================================================
def test_cross_arm_hyperparams_init_and_splits_identical():
    manifest = pd.read_csv(O / "training_manifest.csv")
    assert len(manifest) == 12 * len(ARMS)
    assert set(manifest.model.unique()) == set(ARM_NAMES)

    invariant_cols = [
        "fit", "n_train", "n_inner_val", "last_train", "train_available",
        "latest_eligible", "n_test", "seed", "init_hash", "max_epochs",
        "patience", "min_delta", "lr", "inner_start", "inner_end",
    ]
    for q, g in manifest.groupby("quarter"):
        assert len(g) == len(ARMS), f"{q}: expected {len(ARMS)} arms"
        for col in invariant_cols:
            assert g[col].nunique() == 1, f"{q}: column {col} varies across arms: {g[col].unique()}"

    # Also verify exact 8-epoch batch order_hash identity across all 6 arms in every quarter
    traj = pd.read_csv(O / "epoch_trajectories.csv")
    assert len(traj) == 12 * len(ARMS) * CFG["epochs"]
    for (q, ep), g in traj.groupby(["quarter", "epoch"]):
        assert g["order_hash"].nunique() == 1, f"{q} ep {ep}: batch order_hash differs across arms"


def test_identical_loss_arms_share_identical_trajectories():
    """MSE arms (A, B, C) and Poisson arms (D, E) must follow identical epoch 1..8 trajectories."""
    traj = pd.read_csv(O / "epoch_trajectories.csv")
    metric_cols = ["train_loss", "val_mse", "val_mae", "val_poisson_nll", "val_poisson_deviance", "val_mean_bias"]

    for family in [["arm_a_mse_mae", "arm_b_mse_mse", "arm_c_mse_dev"], ["arm_d_pois_mae", "arm_e_pois_pois"]]:
        ref = traj[traj.model == family[0]].sort_values(["quarter", "epoch"]).reset_index(drop=True)
        for other_name in family[1:]:
            oth = traj[traj.model == other_name].sort_values(["quarter", "epoch"]).reset_index(drop=True)
            for col in metric_cols:
                np.testing.assert_allclose(
                    ref[col].to_numpy(), oth[col].to_numpy(), rtol=1e-6, atol=1e-7,
                    err_msg=f"Trajectory mismatch between {family[0]} and {other_name} on {col}"
                )


def test_trajectory_best_epoch_matches_early_stopper_replay():
    """Replay EarlyStopper on every arm x quarter trajectory and verify exact match with manifest."""
    traj = pd.read_csv(O / "epoch_trajectories.csv")
    manifest = pd.read_csv(O / "training_manifest.csv").set_index(["model", "quarter"])

    for (model, q), g in traj.groupby(["model", "quarter"]):
        g = g.sort_values("epoch")
        es = EarlyStopper(patience=CFG["patience"], min_delta=CFG["delta"])
        for row in g.itertuples():
            es.step(int(row.epoch), float(row.es_value))
        es.finalize(CFG["epochs"])
        m_row = manifest.loc[(model, q)]
        assert es.best_epoch == int(m_row["best_epoch"]), f"{model} {q} best_epoch mismatch"
        assert es.stop_epoch == int(m_row["stop_epoch"]), f"{model} {q} stop_epoch mismatch"
        assert es.reason == str(m_row["reason"]), f"{model} {q} reason mismatch"


# =====================================================================
# 3. Historical Alignment with Phase 8A (Arm A <-> mse_corrected, Arm D <-> poisson_corrected)
# =====================================================================
def test_phase8a_alignment_arm_a_and_arm_d():
    """Arm A reproduces Phase 8A mse_corrected and Arm D reproduces Phase 8A poisson_corrected (both used MAE ES)."""
    p8d = pd.read_parquet(O / "validation_predictions.parquet")
    p8a = pd.read_parquet(RE / "phase8a" / "validation_predictions.parquet")
    m8d = pd.read_csv(O / "training_manifest.csv")
    m8a = pd.read_csv(RE / "phase8a" / "training_manifest.csv")

    for arm_name, p8a_name in [("arm_a_mse_mae", "mse_corrected"), ("arm_d_pois_mae", "poisson_corrected")]:
        g_d = p8d[p8d.model == arm_name].sort_values(["week_start", "geoid"]).reset_index(drop=True)
        g_a = p8a[p8a.model == p8a_name].sort_values(["week_start", "geoid"]).reset_index(drop=True)
        assert len(g_d) == len(g_a) == 94671
        np.testing.assert_array_equal(g_d.geoid.values, g_a.geoid.values)
        np.testing.assert_array_equal(g_d.week_start.values, g_a.week_start.values)
        np.testing.assert_array_equal(g_d.actual_count.values, g_a.actual_count.values)
        max_diff = float(np.max(np.abs(g_d.predicted_count.values - g_a.predicted_count.values)))
        assert max_diff < 1e-5, f"{arm_name} vs Phase 8A {p8a_name}: max_diff={max_diff}"

        md = m8d[m8d.model == arm_name].sort_values("quarter").reset_index(drop=True)
        ma = m8a[m8a.model == p8a_name].sort_values("quarter").reset_index(drop=True)
        np.testing.assert_array_equal(md.best_epoch.values, ma.best_epoch.astype(int).values)
        np.testing.assert_array_equal(md.stop_epoch.values, ma.stopping_epoch.astype(int).values)
        np.testing.assert_array_equal(md.init_hash.values, ma.init_hash.values)


# =====================================================================
# 4. Prediction Completeness, Schema, & Quarantine Isolation
# =====================================================================
def test_prediction_completeness_and_alignment():
    base = pd.read_parquet(RE / "validation_baselines.parquet").sort_values(["week_start", "geoid"], ignore_index=True)
    p8d = pd.read_parquet(O / "validation_predictions.parquet")

    assert len(p8d) == len(ARM_NAMES) * 94671
    assert set(p8d.model.unique()) == set(ARM_NAMES)
    assert np.isfinite(p8d.predicted_count.values).all()
    assert (p8d.predicted_count.values >= 0).all()
    assert not p8d.isna().any().any()

    for name, g in p8d.groupby("model"):
        g = g.sort_values(["week_start", "geoid"], ignore_index=True)
        assert len(g) == 94671
        assert g.week_start.nunique() == 157
        assert g.geoid.nunique() == 603
        assert not g.duplicated(spec.KEY).any()
        np.testing.assert_array_equal(g.geoid.values, base.geoid.values)
        np.testing.assert_array_equal(g.week_start.values, base.week_start.values)
        np.testing.assert_array_equal(g.actual_count.values, base.target.values)
        assert g.scenario.eq("A").all()
        assert g.maturity_days.eq(180).all()


def test_quarantine_and_maturity_leakage_isolation():
    """Verify strict quarantine of 2024-07-01+ data and double maturity gating."""
    p8d = pd.read_parquet(O / "validation_predictions.parquet")
    manifest = pd.read_csv(O / "training_manifest.csv")

    assert p8d.week_start.min() == pd.Timestamp("2017-01-02")
    assert p8d.week_start.max() == pd.Timestamp("2019-12-30")
    assert p8d.week_start.lt(QUARANTINE_DATE).all()

    cutoffs = pd.to_datetime(p8d.training_cutoff, utc=True)
    origins = pd.to_datetime(p8d.forecast_origin, utc=True)
    latest_elig = pd.to_datetime(p8d.latest_eligible_label_date, utc=True)
    quarantine_utc = pd.Timestamp("2024-07-01", tz="UTC")

    assert cutoffs.le(origins).all()
    assert latest_elig.le(cutoffs).all()
    assert origins.lt(quarantine_utc).all()
    assert latest_elig.lt(quarantine_utc).all()

    # Double maturity gating in manifest: train_available <= inner_start (America/Chicago)
    train_avail = pd.to_datetime(manifest.train_available, utc=True)
    inner_start = pd.to_datetime(manifest.inner_start).dt.tz_localize(spec.TZ).dt.tz_convert("UTC")
    fit_utc = pd.to_datetime(manifest.fit, utc=True)
    latest_m = pd.to_datetime(manifest.latest_eligible, utc=True)
    assert train_avail.le(inner_start).all()
    assert latest_m.le(fit_utc).all()
    assert fit_utc.lt(quarantine_utc).all()


# =====================================================================
# 5. Error Decomposition Additivity, Weekly Equivalence, & Calibration
# =====================================================================
def test_error_decomposition_additivity():
    mm = pd.read_csv(O / "model_metrics.csv").set_index("model")
    dec = pd.read_csv(O / "error_decomposition.csv")

    for model, g_m in dec.groupby("model"):
        for dim, g in g_m.groupby("dim"):
            assert int(g["n"].sum()) == 94671, f"{model} {dim}: n sum != 94671"
            assert abs(float(g["proportion"].sum()) - 1.0) < 1e-12
            assert abs(float(g["mae_part"].sum()) - float(mm.loc[model, "mae"])) < 1e-10
            assert abs(float(g["mse_part"].sum()) - float(mm.loc[model, "rmse"]) ** 2) < 1e-9
            assert abs(float(g["bias_part"].sum()) - float(mm.loc[model, "bias"])) < 1e-10
            assert abs(float(g["dev_part"].sum()) - float(mm.loc[model, "deviance"])) < 1e-9


def test_weekly_aggregation_matches_raw_metrics():
    p8d = pd.read_parquet(O / "validation_predictions.parquet")
    mm = pd.read_csv(O / "model_metrics.csv").set_index("model")
    ws = pd.read_csv(O / "weekly_statistics.csv")

    for name in ARM_NAMES:
        g = p8d[p8d.model == name]
        e = g.predicted_count.to_numpy(float) - g.actual_count.to_numpy(float)
        assert abs(np.abs(e).mean() - float(mm.loc[name, "mae"])) < 1e-12
        assert abs(np.sqrt(np.mean(e ** 2)) - float(mm.loc[name, "rmse"])) < 1e-12
        assert abs(e.mean() - float(mm.loc[name, "bias"])) < 1e-12
        assert abs(g.actual_count.sum() / g.predicted_count.sum() - float(mm.loc[name, "calibration_ratio"])) < 1e-12
        assert len(ws[ws.model == name]) == 157


def test_bootstrap_and_calibration_integrity():
    boot = pd.read_csv(O / "bootstrap_comparisons.csv")
    cal = pd.read_csv(O / "calibration_metrics.csv")
    spot = pd.read_csv(O / "irls_spot_checks.csv")

    assert set(boot.block.unique()) == {4, 13, 26}
    assert (boot.draws == 5000).all()
    assert (boot.lower <= boot.upper).all()
    assert np.isfinite(boot[["delta", "lower", "upper"]]).all().all()

    assert set(ARM_NAMES).issubset(set(cal.model.unique()))
    assert (cal.boot_converged == 5000).all()
    assert (cal.intercept_lower <= cal.intercept).all() and (cal.intercept <= cal.intercept_upper).all()
    assert (cal.slope_lower <= cal.slope).all() and (cal.slope <= cal.slope_upper).all()
    assert (spot.max_beta_error < 1e-7).all()


def test_required_deliverables_exist():
    required = [
        "validation_predictions.parquet",
        "model_metrics.csv",
        "epoch_trajectories.csv",
        "calibration_metrics.csv",
        "error_decomposition.csv",
        "bootstrap_comparisons.csv",
        "fig1_epoch_bias_tradeoff.png",
        "fig2_factorial_metrics_bias.png",
        "fig3_zero_nonzero_decomposition.png",
    ]
    for fname in required:
        p = O / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty deliverable: {fname}"
