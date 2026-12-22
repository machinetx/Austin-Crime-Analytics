"""Phase 10A Task 4: Automated Unit & Integrity Tests.

Tests:
  1. NB2 beta gradient & Observed/Expected Hessian finite-difference verification (< 1e-7),
     plus exact equivalence of block-structured group_ids vs dense one-hot design matrix (< 1e-12).
  2. NB2 theta = log(alpha) 1st/2nd derivative finite-difference verification (< 1e-7)
     and smooth alpha -> 0+ Poisson boundary handling.
  3. Observed Newton vs Fisher Scoring vs statsmodels.NegativeBinomial consistency
     on synthetic & real unregularized datasets.
  4. Discrete RPS, Quantiles, Coverage, Randomized PIT, and Zero Calibration unit tests
     (CPU/CUDA match, SciPy reference match, synthetic NB2 PIT uniformity & NLL/RPS superiority over Poisson,
     Jensen inequality verification for per-sample zero calibration).
  5. Historical OOF XGBoost strict anti-leakage audit across all 12 validation quarters.
  6. Phase 10A prediction alignment (94,671 rows), positivity, 2024-07-01+ quarantine isolation,
     and deliverable completeness.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.update(PYTHONDONTWRITEBYTECODE="1")

O = Path(__file__).resolve().parent
RE = O.parent
sys.path.insert(0, str(RE))
sys.path.insert(0, str(RE / "phase8a"))
sys.path.insert(0, str(O))

import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom, poisson

import nb_solver as nbs
import prob_metrics as pm


def test_nb2_beta_grad_and_hessian_finite_diff():
    """Verify exact NB2 beta score gradient and Observed/Expected Hessians against finite differences (< 1e-7)."""
    X, y, b_true, _ = nbs.simulate_nb2_dataset(n=250, p=5, alpha_true=0.5, seed=123)
    beta = b_true * 0.85 + np.array([0.05, -0.04, 0.03, -0.02, 0.01])
    alpha = 0.45
    eps = 1e-6

    for l2_mean in (0.0, 0.05):
        pen_mask = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
        terms = nbs.nb2_beta_terms(X, y, beta, alpha, l2_mean=l2_mean, pen_mask=pen_mask, kernel="both")

        g_fd = np.zeros_like(beta)
        H_fd = np.zeros((5, 5), dtype=np.float64)
        for j in range(5):
            e = np.zeros(5)
            e[j] = eps
            tp = nbs.nb2_beta_terms(X, y, beta + e, alpha, l2_mean=l2_mean, pen_mask=pen_mask, kernel="newton")
            tm = nbs.nb2_beta_terms(X, y, beta - e, alpha, l2_mean=l2_mean, pen_mask=pen_mask, kernel="newton")
            g_fd[j] = (tp["obj"] - tm["obj"]) / (2.0 * eps)
            H_fd[:, j] = -(tp["grad"] - tm["grad"]) / (2.0 * eps)

        max_g_err = float(np.max(np.abs(terms["grad"] - g_fd)))
        max_H_err = float(np.max(np.abs(terms["H_obs"] - H_fd)))
        assert max_g_err < 1e-7, f"l2={l2_mean} grad FD error {max_g_err}"
        assert max_H_err < 1e-7, f"l2={l2_mean} H_obs FD error {max_H_err}"

    # Verify Expected Hessian (Fisher Info) equals Observed Hessian identically when y == mu
    mu = np.exp(X @ beta)
    t_eq = nbs.nb2_beta_terms(X, mu, beta, alpha, l2_mean=0.0, kernel="both")
    assert float(np.max(np.abs(t_eq["H_obs"] - t_eq["H_exp"]))) < 1e-13

    # Verify block-structured group_ids + add_intercept matches explicit dense one-hot design matrix
    rng = np.random.default_rng(7)
    n_g = 7
    g_ids = rng.integers(0, n_g, size=len(y))
    X_cont = X[:, 1:]  # 4 features
    E_g = np.eye(n_g, dtype=np.float64)[g_ids]
    X_dense = np.column_stack([X_cont, E_g, np.ones(len(y), dtype=np.float64)])
    b_full = rng.normal(0.0, 0.2, size=X_dense.shape[1])
    pmask = np.ones(X_dense.shape[1], dtype=np.float64)
    pmask[-1] = 0.0

    t_dense = nbs.nb2_beta_terms(X_dense, y, b_full, alpha, l2_mean=0.1, pen_mask=pmask, kernel="both")
    t_block = nbs.nb2_beta_terms(
        X_cont, y, b_full, alpha, l2_mean=0.1, pen_mask=pmask,
        group_ids=g_ids, n_groups=n_g, add_intercept=True, kernel="both",
    )
    assert abs(t_dense["obj"] - t_block["obj"]) < 1e-12
    assert float(np.max(np.abs(t_dense["grad"] - t_block["grad"]))) < 1e-12
    assert float(np.max(np.abs(t_dense["H_obs"] - t_block["H_obs"]))) < 1e-12
    assert float(np.max(np.abs(t_dense["H_exp"] - t_block["H_exp"]))) < 1e-12


def test_nb2_theta_derivatives_and_poisson_boundary():
    """Verify exact 1st & 2nd derivatives w.r.t. theta = log(alpha) (< 1e-7) and smooth alpha -> 0+ limit."""
    X, y, b_true, _ = nbs.simulate_nb2_dataset(n=300, p=5, alpha_true=0.5, seed=321)
    mu = np.exp(X @ b_true)
    eps = 1e-6

    for alpha in (0.5, 0.05, 1e-5):
        th = float(np.log(alpha))
        ll, d1, d2 = nbs.nb2_theta_terms(y, mu, th)
        llp, d1p, _ = nbs.nb2_theta_terms(y, mu, th + eps)
        llm, d1m, _ = nbs.nb2_theta_terms(y, mu, th - eps)
        d1_fd = (llp - llm) / (2.0 * eps)
        d2_fd = (d1p - d1m) / (2.0 * eps)
        assert abs(d1 - d1_fd) / max(1.0, abs(d1)) < 1e-7, f"alpha={alpha} d1 rel err {abs(d1 - d1_fd)/max(1.0, abs(d1))}"
        assert abs(d2 - d2_fd) / max(1.0, abs(d2)) < 1e-7, f"alpha={alpha} d2 rel err {abs(d2 - d2_fd)/max(1.0, abs(d2))}"
        assert abs(d1 - d1_fd) / len(y) < 1e-9
        assert abs(d2 - d2_fd) / len(y) < 1e-9

    # Smooth degeneration to Poisson as alpha -> 0+
    ll_pois = nbs.nb2_loglik(y, mu, 0.0)
    ll_tiny = nbs.nb2_loglik(y, mu, 1e-10)
    assert abs(ll_pois - ll_tiny) < 1e-6

    # Pure underdispersed data: Profile MLE must cleanly hit alpha = 0 boundary
    y_under = np.round(mu)
    res_b = nbs.solve_alpha_profile(y_under, mu)
    assert res_b["converged"] and res_b["alpha"] == 0.0 and res_b["boundary_poisson"]


def test_newton_fisher_statsmodels_consistency():
    """Verify Observed Newton, Fisher Scoring, and statsmodels.NegativeBinomial match tightly (lambda=0)."""
    X, y, b_true, a_true = nbs.simulate_nb2_dataset(n=4000, p=6, alpha_true=0.5, seed=42)
    rn = nbs.solve_nb2(X, y, kernel="newton", l2_mean=0.0)
    rf = nbs.solve_nb2(X, y, kernel="fisher", l2_mean=0.0)
    rs = nbs.fit_statsmodels_nb2(X, y)

    assert rn["converged"] and rf["converged"] and rs["converged"]
    assert float(np.max(np.abs(rn["beta"] - rf["beta"]))) < 1e-9
    assert abs(rn["alpha"] - rf["alpha"]) < 1e-9
    assert abs(rn["ll"] - rf["ll"]) < 1e-9

    assert float(np.max(np.abs(rn["beta"] - rs["beta"]))) < 1e-8
    assert abs(rn["alpha"] - rs["alpha"]) < 1e-7
    assert abs(rn["ll"] - rs["ll"]) < 1e-8

    # Also verify saved real-data benchmark CSV meets tight accuracy
    bench_path = O / "solver_benchmark.csv"
    assert bench_path.exists(), "Missing solver_benchmark.csv"
    bdf = pd.read_csv(bench_path)
    custom = bdf[bdf["solver"].isin(["Observed Newton", "Fisher Scoring"])]
    assert len(custom) >= 6  # synthetic + 2 real quarters x 2 kernels
    assert custom["converged"].all()
    assert (custom["max_beta_err_vs_sm"] < 1e-6).all()
    assert (custom["alpha_err_vs_sm"] < 1e-6).all()
    assert (custom["ll_err_vs_sm"] < 1e-5).all()


def test_prob_metrics_rps_coverage_pit_and_zero_cal():
    """Unit tests for Discrete RPS, quantiles/coverage, Randomized PIT uniformity, and NB2 vs Poisson superiority."""
    # 1. Exact agreement with SciPy & CPU vs CUDA
    X, y, b_true, a_true = nbs.simulate_nb2_dataset(n=6000, p=6, alpha_true=0.6, seed=99)
    mu = np.exp(X @ b_true)

    sw_cpu = pm.discrete_cdf_sweep(y, mu, a_true, use_cuda=False)
    sw_gpu = pm.discrete_cdf_sweep(y, mu, a_true, use_cuda=True)
    assert float(np.max(np.abs(sw_cpu["rps"] - sw_gpu["rps"]))) < 1e-12
    assert float(np.max(np.abs(sw_cpu["p0"] - sw_gpu["p0"]))) < 1e-14
    assert float(np.max(np.abs(sw_cpu["F_y_minus_1"] - sw_gpu["F_y_minus_1"]))) < 1e-13
    assert float(np.max(np.abs(sw_cpu["p_y"] - sw_gpu["p_y"]))) < 1e-13
    for tau in pm.QUANTILE_LEVELS:
        assert np.array_equal(sw_cpu["quantiles"][tau], sw_gpu["quantiles"][tau])

    # Check first 25 samples against scipy.stats.nbinom & brute-force RPS
    r = 1.0 / a_true
    for i in range(25):
        p_nb = r / (r + mu[i])
        dist = nbinom(r, p_nb)
        assert abs(sw_cpu["p0"][i] - dist.pmf(0)) < 1e-14
        assert abs(sw_cpu["p_y"][i] - dist.pmf(int(y[i]))) < 1e-13
        ks = np.arange(max(int(y[i]) + 30, 150))
        rps_ref = float(np.sum((dist.cdf(ks) - (int(y[i]) <= ks).astype(float)) ** 2))
        assert abs(sw_cpu["rps"][i] - rps_ref) < 1e-10
        assert int(sw_cpu["quantiles"][0.95][i]) == int(dist.ppf(0.95))

    # Check Poisson mode against scipy.stats.poisson
    sw_p = pm.discrete_cdf_sweep(y[:50], mu[:50], 0.0, use_cuda=False)
    for i in range(25):
        dist_p = poisson(mu[i])
        assert abs(sw_p["p0"][i] - dist_p.pmf(0)) < 1e-14
        assert int(sw_p["quantiles"][0.90][i]) == int(dist_p.ppf(0.90))

    # 2. On NB2 synthetic data: true NB2 passes PIT uniformity & strictly beats misspecified Poisson
    ev_nb = pm.evaluate_probabilistic_predictions(y, mu, alpha=a_true, seed=42, use_cuda=False)
    ev_po = pm.evaluate_probabilistic_predictions(y, mu, alpha=0.0, seed=42, use_cuda=False)

    assert ev_nb["summary"]["pit_ks_pvalue"] > 0.05, f"True NB2 PIT failed uniformity: p={ev_nb['summary']['pit_ks_pvalue']}"
    assert abs(ev_nb["summary"]["pit_mean"] - 0.5) < 0.015
    assert abs(ev_nb["summary"]["pit_var"] - (1.0 / 12.0)) < 0.008
    assert ev_nb["summary"]["mean_nll"] < ev_po["summary"]["mean_nll"] - 0.05
    assert ev_nb["summary"]["discrete_rps"] < ev_po["summary"]["discrete_rps"] - 0.005
    assert ev_nb["summary"]["abs_zero_gap"] < ev_po["summary"]["abs_zero_gap"]
    assert ev_nb["summary"]["cov90"] >= 0.89  # discrete conservatism guarantees >= ~0.90

    # 3. Verify Jensen inequality: sample-averaged P(Y=0 | mu_i) > P(Y=0 | mean(mu))
    p0_exact = float(np.mean(pm.zero_prob(mu, a_true)))
    p0_plugged = float(pm.zero_prob(np.array([np.mean(mu)]), a_true)[0])
    assert p0_exact > p0_plugged + 0.02


def test_xgb_historical_oof_zero_leakage():
    """Strict anti-leakage audit of historical OOF XGBoost and every quarterly alpha_OOF slice."""
    oof_path = O / "results" / "xgb_historical_oof.parquet"
    alpha_path = O / "xgb_alpha_oof_vs_insample.csv"
    assert oof_path.exists() and alpha_path.exists()

    oof = pd.read_parquet(oof_path)
    adf = pd.read_csv(alpha_path)

    req_cols = {"week_start", "geoid", "y_true", "mu_oof", "usable_from_local", "oof_quarter"}
    assert req_cols.issubset(set(oof.columns))
    assert oof["mu_oof"].notna().all() and (oof["mu_oof"] > 0).all()
    assert oof["y_true"].notna().all() and (oof["y_true"] >= 0).all()
    assert (oof["last_train_usable_local"] <= oof["fit_origin_local"]).all()
    assert oof["oof_quarter"].min() == "2015Q1" and oof["oof_quarter"].max() == "2019Q2"
    assert oof["week_start"].max() < pd.Timestamp("2024-07-01")

    # Verify every single validation quarter's OOF slice has 0 leakage and 0 validation contamination
    base = pd.read_parquet(RE / "validation_baselines.parquet").sort_values(["week_start", "geoid"])
    val_quarters = sorted(base["week_start"].dt.to_period("Q").astype(str).unique())
    assert len(val_quarters) == 12 and len(adf) == 12

    for q_str in val_quarters:
        b = base[base["week_start"].dt.to_period("Q").astype(str) == q_str]
        fit_date_q = b["forecast_origin"].min()
        q_start = b["week_start"].min()

        elig = oof[oof["usable_from_local"] <= fit_date_q]
        assert len(elig) >= 52 * 603, f"{q_str}: insufficient mature OOF rows"
        assert (elig["usable_from_local"] <= fit_date_q).all(), f"{q_str}: maturity leakage!"
        assert (elig["week_start"] < q_start).all(), f"{q_str}: validation week mixed into OOF!"

        # Verify recorded CSV matches exact max usable date
        row = adf[adf["quarter"] == q_str].iloc[0]
        assert pd.Timestamp(row["oof_52_max_usable"]) <= fit_date_q
        assert int(row["oof_52_n"]) == 52 * 603
        assert float(row["alpha_oof_52w"]) > 0.0
        assert float(row["alpha_insample_full"]) > 0.0


def test_predictions_integrity_quarantine_and_deliverables():
    """Verify 94,671-row alignment, parameter positivity, 2024-07-01+ quarantine, and all deliverables."""
    pred_path = O / "validation_predictions_p10a.parquet"
    assert pred_path.exists()

    base = pd.read_parquet(RE / "validation_baselines.parquet").sort_values(["week_start", "geoid"], ignore_index=True)
    preds = pd.read_parquet(pred_path)

    expected_models = {
        "poisson_s1_m1",
        "nb2_glm_s1_m1",
        "mlp_pois_s1_m1_2stage",
        "xgb_poisson",
        "xgb_global_nb_insample",
        "xgb_global_nb_insample_52w",
        "xgb_global_nb_oof",
        "xgb_global_nb_oof_full",
    }
    assert expected_models.issubset(set(preds["model"].unique()))
    assert preds["week_start"].max() <= pd.Timestamp("2019-12-30")
    assert preds["week_start"].max() < pd.Timestamp("2024-07-01")

    for m in expected_models:
        g = preds[preds["model"] == m].sort_values(["week_start", "geoid"], ignore_index=True)
        assert len(g) == 94671, f"{m}: expected 94671 rows, got {len(g)}"
        np.testing.assert_array_equal(g["geoid"].to_numpy(), base["geoid"].to_numpy())
        np.testing.assert_array_equal(g["week_start"].to_numpy(), base["week_start"].to_numpy())
        np.testing.assert_array_equal(g["actual_count"].to_numpy(), base["target"].to_numpy())
        assert np.isfinite(g["predicted_count"]).all() and (g["predicted_count"] > 0.0).all()
        if str(g["distribution"].iloc[0]) == "nb2":
            assert np.isfinite(g["alpha"]).all() and (g["alpha"] > 0.0).all()
        else:
            assert (g["alpha"] == 0.0).all()

    # Verify NB2-GLM 12-quarter Newton/Fisher agreement
    qdf = pd.read_csv(O / "nb_glm_quarters.csv")
    assert len(qdf) == 12
    assert qdf["converged_newton"].all() and qdf["converged_fisher"].all()
    assert (qdf["max_beta_diff"] < 1e-5).all()
    assert (qdf["alpha_diff"] < 1e-6).all()

    # Verify core CSV/parquet deliverables exist and are non-empty
    req_files = [
        O / "solver_benchmark.csv",
        O / "simulation_glm_results.csv",
        O / "nb_glm_quarters.csv",
        O / "results" / "xgb_historical_oof.parquet",
        O / "xgb_alpha_oof_vs_insample.csv",
        O / "validation_predictions_p10a.parquet",
        O / "probabilistic_metrics.csv",
        O / "bootstrap_comparisons.csv",
        O / "pit_histograms.csv",
    ]
    for f in req_files:
        assert f.exists() and f.stat().st_size > 0, f"Missing or empty deliverable: {f}"
