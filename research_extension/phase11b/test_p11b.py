"""Phase 11B Automated Test Suite (test_p11b.py).

Covers:
  1. XGBoost base_margin 4 specialized tests (p=1 parity, log(p) applied once,
     mature prediction exp(f(X)) without base_score drift, p=0 zero-grad/zero-hess no NaN).
  2. Limit consistency as p -> 1 and rho -> 0+ (exact reduction to Phase 10B NB2 & Binomial Thinning).
  3. Finite-difference gradient & Hessian checks (< 1e-6) + positive-definiteness + PyTorch gradcheck.
  4. Beta-NB2 PMF normalization (=1), Moment Matching exact mean/variance identities,
     Jensen's inequality, Gauss-Jacobi vs Adaptive convergence, and large-(a+b) overflow fallback.
  5. 100x future late-report perturbation test, decision-time feature zero-leakage (Train-Serve
     Consistency), 2024-07-01+ holdout quarantine, and Phase 11B deliverable integrity.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import xgboost as xgb

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common_p11b import (
    G,
    O,
    P10B,
    P11A,
    START_IDX,
    WEEKS,
    load_p11a_events,
    load_p11a_intensity,
    load_p11a_params,
)
from base11 import groups
from nb_solver import nb2_loglik_elements
from quadrature_p11b import (
    alpha_eff_moment_matching,
    beta_ab,
    beta_nb2_logpmf_adaptive,
    beta_nb2_logpmf_quad,
    beta_nb2_loss_grad_hess_wrt_f,
    gauss_jacobi_beta_nodes_weights,
    precompute_beta_quadrature_table,
)
from run_p11b import (
    build_observed_count_tensor,
    build_training_slice,
    fit_and_predict_xgb,
    make_beta_nb2_xgb_objective,
    make_nb2_xgb_objective,
    mlp_loss_batch,
)


# =============================================================================
# 1. XGBoost base_margin 4 Specialized Tests
# =============================================================================
def test_xgb_base_margin_1_p_equals_one_recovers_plain_model():
    """(1) At p=1, base_margin=log(1)=0 recovers the plain model identically."""
    rng = np.random.default_rng(101)
    X = rng.normal(size=(400, 6)).astype(np.float32)
    y = rng.poisson(np.exp(0.3 + 0.4 * X[:, 0] - 0.2 * X[:, 1])).astype(np.float64)
    p1 = np.ones(len(y), dtype=np.float64)
    imm0 = np.zeros(len(y), dtype=bool)

    # (a) count:poisson with base_score=1.0 (margin 0)
    mu_b3, _ = fit_and_predict_xgb(X, y, p1, imm0, X, model_type="B3", alpha_q=0.2, rho_q=0.05)
    plain_params = dict(
        max_depth=4, learning_rate=0.08, tree_method="hist", nthread=6, seed=42,
        objective="count:poisson", base_score=1.0,
    )
    bst_plain = xgb.train(plain_params, xgb.DMatrix(X, label=y), num_boost_round=120)
    mu_plain = bst_plain.predict(xgb.DMatrix(X)).astype(np.float64)
    np.testing.assert_allclose(mu_b3, mu_plain, rtol=1e-6, atol=1e-6)

    # (b) Custom NB2 (B4 at p=1 == B0_NB2)
    mu_b4, _ = fit_and_predict_xgb(X, y, p1, imm0, X, model_type="B4", alpha_q=0.3, rho_q=0.05)
    mu_b0, _ = fit_and_predict_xgb(X, y, p1, imm0, X, model_type="B0_NB2", alpha_q=0.3, rho_q=0.05)
    np.testing.assert_allclose(mu_b4, mu_b0, rtol=1e-7, atol=1e-7)


def test_xgb_base_margin_2_log_p_applied_strictly_once():
    """(2) Training offset log(p) is applied strictly once (not doubled or omitted)."""
    rng = np.random.default_rng(202)
    n = 4000
    X = rng.normal(size=(n, 4)).astype(np.float32)
    true_mu = np.exp(0.8 + 0.3 * X[:, 0])
    p_const = 0.25
    alpha = 0.25
    r = 1.0 / alpha
    lam = rng.gamma(r, true_mu / r)
    y_full = rng.poisson(lam)
    y_obs = rng.binomial(y_full, p_const).astype(np.float64)
    p_vec = np.full(n, p_const, dtype=np.float64)
    imm = np.ones(n, dtype=bool)

    for mtype in ("B3", "B4"):
        mu_hat, _ = fit_and_predict_xgb(X, y_obs, p_vec, imm, X, model_type=mtype, alpha_q=alpha, rho_q=0.0)
        ratio = float(mu_hat.mean() / true_mu.mean())
        # If log(p) were omitted -> ratio ~ 0.25; if doubled -> ratio ~ 4.0; if once -> ratio ~ 1.0!
        assert 0.90 <= ratio <= 1.10, f"{mtype} ratio={ratio:.4f} (expected ~1.0)"

    # Also check exact single-step custom NB2 gradient at initial pred = base_margin = log(p)
    dtr = xgb.DMatrix(X[:10], label=y_obs[:10], base_margin=np.log(p_vec[:10]))
    obj = make_nb2_xgb_objective(np.full(10, alpha))
    g, h = obj(np.log(p_vec[:10]), dtr)
    expected_g = (p_const * 1.0 - y_obs[:10]) / (1.0 + alpha * p_const * 1.0)
    np.testing.assert_allclose(g, expected_g, rtol=1e-6, atol=1e-6)


def test_xgb_base_margin_3_predict_recovers_exp_f_without_base_score_drift():
    """(3) Formal prediction with explicit base_margin=zeros recovers mature exp(f(X)), not base_score drift."""
    rng = np.random.default_rng(303)
    n = 2000
    X = rng.normal(size=(n, 3)).astype(np.float32)
    true_mu = np.full(n, 5.0)  # far from 1.0 so default base_score drift would be huge!
    p_vec = np.full(n, 0.4)
    y_obs = rng.poisson(p_vec * true_mu).astype(np.float64)

    mu_hat, bst = fit_and_predict_xgb(X, y_obs, p_vec, np.ones(n, bool), X, model_type="B3", alpha_q=0.2, rho_q=0.0)
    assert abs(mu_hat.mean() - 5.0) < 0.25, f"Predicted mean {mu_hat.mean():.3f} != 5.0"
    # Verify explicit raw margin -> exp(f(X)) equals mu_hat exactly
    raw_f = bst.predict(xgb.DMatrix(X, base_margin=np.zeros(n)), output_margin=True)
    np.testing.assert_allclose(mu_hat, np.exp(raw_f), rtol=1e-6, atol=1e-6)


def test_xgb_base_margin_4_p_zero_zero_grad_zero_hess_no_nan():
    """(4) p=0 uninformative rows contribute exact zero gradient/Hessian and produce zero NaNs."""
    rng = np.random.default_rng(404)
    X_pos = rng.normal(size=(300, 4)).astype(np.float32)
    y_pos = rng.poisson(1.5, size=300).astype(np.float64)
    p_pos = np.full(300, 0.7)
    imm_pos = np.ones(300, dtype=bool)

    X_zero = rng.normal(size=(50, 4)).astype(np.float32)
    y_zero = np.zeros(50, dtype=np.float64)
    p_zero = np.zeros(50, dtype=np.float64)
    imm_zero = np.ones(50, dtype=bool)

    X_mix = np.vstack([X_pos, X_zero])
    y_mix = np.r_[y_pos, y_zero]
    p_mix = np.r_[p_pos, p_zero]
    imm_mix = np.r_[imm_pos, imm_zero]

    for mtype in ("B3", "B4", "B5", "B6"):
        mu_mix, _ = fit_and_predict_xgb(X_mix, y_mix, p_mix, imm_mix, X_pos[:20], model_type=mtype, alpha_q=0.3, rho_q=0.05)
        mu_clean, _ = fit_and_predict_xgb(X_pos, y_pos, p_pos, imm_pos, X_pos[:20], model_type=mtype, alpha_q=0.3, rho_q=0.05)
        assert np.all(np.isfinite(mu_mix)) and np.all(mu_mix > 0)
        np.testing.assert_allclose(mu_mix, mu_clean, rtol=1e-6, atol=1e-6)

    # Also verify objective valid_mask zeroes out grad & hess identically on p=0 rows
    valid_mask = p_mix > 0.0
    dtr = xgb.DMatrix(X_mix, label=y_mix)
    obj = make_nb2_xgb_objective(np.full(len(y_mix), 0.3), valid_mask=valid_mask)
    g, h = obj(np.zeros(len(y_mix)), dtr)
    assert np.all(np.isfinite(g)) and np.all(np.isfinite(h))
    np.testing.assert_array_equal(g[~valid_mask], 0.0)
    np.testing.assert_array_equal(h[~valid_mask], 0.0)


# =============================================================================
# 2. Limit Consistency: p -> 1 and rho -> 0+
# =============================================================================
def test_limit_p_to_1_and_rho_to_0():
    """Verify exact degeneration to Phase 10B NB2 at p=1 and Binomial Thinning as rho -> 0+."""
    mu, alpha, k = 3.2, 0.45, 4
    # p = 1 exact match
    assert alpha_eff_moment_matching(alpha, 1.0, 0.12) == pytest.approx(alpha, abs=1e-15)
    ll_nb2_p1 = float(nb2_loglik_elements(np.array([k]), np.array([mu]), alpha)[0])
    assert beta_nb2_logpmf_adaptive(k, mu, alpha, 1.0, 0.12) == pytest.approx(ll_nb2_p1, abs=1e-13)

    # rho -> 0+ converges to NB2(p*mu, alpha)
    p = 0.65
    ll_b4 = float(nb2_loglik_elements(np.array([k]), np.array([p * mu]), alpha)[0])
    assert alpha_eff_moment_matching(alpha, p, 1e-12) == pytest.approx(alpha, abs=1e-10)
    a_small, b_small = beta_ab(p, 1e-6)
    u, lw, _ = gauss_jacobi_beta_nodes_weights(a_small, b_small, 32, method="golub_welsch")
    ll_b6_small_rho = float(beta_nb2_logpmf_quad(k, mu, alpha, u, lw))
    assert abs(ll_b6_small_rho - ll_b4) < 1e-5


# =============================================================================
# 3. Finite-Difference Gradient & Hessian Checks (< 1e-6) + Positive-Definiteness
# =============================================================================
def test_nb2_and_beta_nb2_grad_hess_finite_diff():
    """Verify analytical gradient and Hessian match central finite differences (< 1e-6)."""
    eps_g = 1e-6
    eps_h = 1e-4  # Avoid O(eps_mach / eps^2) float64 cancellation in 2nd-order central difference

    # (a) NB2 objective (B4 / B5)
    y = np.array([0.0, 1.0, 3.0, 12.0, 0.0, 7.0])
    eta = np.array([-1.2, -0.3, 0.5, 1.8, 0.1, 1.1])
    alpha = np.array([0.2, 0.5, 0.1, 0.8, 0.35, 1.2])
    dtr = xgb.DMatrix(np.zeros((len(y), 2)), label=y)
    obj_nb = make_nb2_xgb_objective(alpha)
    g_nb, h_nb = obj_nb(eta, dtr)

    nll_gp = -nb2_loglik_elements(y, np.exp(eta + eps_g), alpha)
    nll_gm = -nb2_loglik_elements(y, np.exp(eta - eps_g), alpha)
    fd_g = (nll_gp - nll_gm) / (2.0 * eps_g)

    nll_hp = -nb2_loglik_elements(y, np.exp(eta + eps_h), alpha)
    nll_h0 = -nb2_loglik_elements(y, np.exp(eta), alpha)
    nll_hm = -nb2_loglik_elements(y, np.exp(eta - eps_h), alpha)
    fd_h = (nll_hp - 2.0 * nll_h0 + nll_hm) / (eps_h * eps_h)

    # Also cross-check Hessian via 1st-order central difference of float64 analytical gradient
    gp64 = (np.exp(eta + eps_g) - y) / (1.0 + alpha * np.exp(eta + eps_g))
    gm64 = (np.exp(eta - eps_g) - y) / (1.0 + alpha * np.exp(eta - eps_g))
    fd_h_from_g = (gp64 - gm64) / (2.0 * eps_g)

    np.testing.assert_allclose(g_nb, fd_g, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(h_nb, fd_h, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(h_nb, fd_h_from_g, rtol=1e-6, atol=1e-6)
    assert np.all(h_nb > 0.0)

    # (b) Beta-NB2 Quadrature objective (B6)
    p_arr = np.array([0.2, 0.5, 0.75, 0.85, 0.35, 0.92])
    rho = 0.06
    u_nodes, log_w = precompute_beta_quadrature_table(p_arr, rho, n_quad=32)
    nll0, g_b6, h_b6 = beta_nb2_loss_grad_hess_wrt_f(y, eta, alpha, u_nodes, log_w)
    nll_p2, g_p2, _ = beta_nb2_loss_grad_hess_wrt_f(y, eta + eps_g, alpha, u_nodes, log_w)
    nll_m2, g_m2, _ = beta_nb2_loss_grad_hess_wrt_f(y, eta - eps_g, alpha, u_nodes, log_w)
    fd_g6 = (nll_p2 - nll_m2) / (2.0 * eps_g)
    fd_h6_from_g = (g_p2 - g_m2) / (2.0 * eps_g)

    nll_hp2, _, _ = beta_nb2_loss_grad_hess_wrt_f(y, eta + eps_h, alpha, u_nodes, log_w)
    nll_hm2, _, _ = beta_nb2_loss_grad_hess_wrt_f(y, eta - eps_h, alpha, u_nodes, log_w)
    fd_h6 = (nll_hp2 - 2.0 * nll0 + nll_hm2) / (eps_h * eps_h)

    np.testing.assert_allclose(g_b6, fd_g6, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(h_b6, fd_h6_from_g, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(h_b6, fd_h6, rtol=1e-5, atol=1e-5)

    # Positive-definite safeguard in XGBoost B6 objective
    imm_mask = np.ones(len(y), dtype=bool)
    obj_b6 = make_beta_nb2_xgb_objective(0.3, imm_mask, u_nodes, log_w)
    _, h_xgb = obj_b6(eta, dtr)
    assert np.all(np.isfinite(h_xgb)) and np.all(h_xgb >= 1e-4)


def test_pytorch_mlp_losses_gradcheck():
    """Verify PyTorch autograd gradients for B3, B4, B5, B6 in float64 via gradcheck."""
    y = torch.tensor([0.0, 2.0, 5.0, 1.0], dtype=torch.float64)
    p = torch.tensor([1.0, 0.5, 0.8, 0.3], dtype=torch.float64)
    is_imm = torch.tensor([False, True, True, True], dtype=torch.bool)
    rho = 0.05
    u_np, lw_np = precompute_beta_quadrature_table(p.numpy(), rho, n_quad=16)
    u_t = torch.tensor(u_np, dtype=torch.float64)
    lw_t = torch.tensor(lw_np, dtype=torch.float64)

    for mtype in ("B3", "B4", "B5", "B6"):
        mu = torch.tensor([1.2, 2.5, 4.0, 0.8], dtype=torch.float64, requires_grad=True)
        al = torch.tensor([0.3, 0.4, 0.2, 0.6], dtype=torch.float64, requires_grad=True)

        def fn(m_in, a_in):
            return mlp_loss_batch(mtype, y, m_in, a_in, p, is_imm, rho, u_t, lw_t)

        assert torch.autograd.gradcheck(fn, (mu, al), eps=1e-6, atol=1e-6, rtol=1e-5)


# =============================================================================
# 4. Beta-NB2 PMF Normalization, Moment Matching Identities & Quadrature Convergence
# =============================================================================
def test_beta_nb2_pmf_moments_jensen_and_quadrature_convergence():
    """Verify PMF sums to 1, exact Moment Matching mean/var identities, Jensen, and convergence."""
    k_grid = np.arange(0, 150, dtype=np.float64)
    for p, rho, mu, alpha in [(0.2, 0.05, 2.5, 0.4), (0.8, 0.10, 3.0, 0.25), (0.95, 0.15, 1.5, 0.5)]:
        a, b = beta_ab(p, rho)
        u32, lw32, _ = gauss_jacobi_beta_nodes_weights(a, b, 32, method="golub_welsch")
        log_pmf = beta_nb2_logpmf_quad(k_grid, np.full_like(k_grid, mu), np.full_like(k_grid, alpha), u32, lw32)
        pmf = np.exp(log_pmf)

        # PMF sums to 1
        assert abs(pmf.sum() - 1.0) < 1e-11

        # Exact mean = p * mu and exact variance = p*mu + alpha_eff * (p*mu)^2
        mean_num = float(np.sum(k_grid * pmf))
        var_num = float(np.sum(((k_grid - mean_num) ** 2) * pmf))
        mean_th = p * mu
        a_eff = float(alpha_eff_moment_matching(alpha, p, rho))
        var_th = mean_th + a_eff * (mean_th ** 2)
        assert abs(mean_num - mean_th) < 1e-9
        assert abs(var_num - var_th) < 1e-8

        # Jensen inequality: E[P_NB2(0; U*mu, alpha)] >= P_NB2(0; p*mu, alpha)
        p0_b4 = float(np.exp(nb2_loglik_elements(np.array([0.0]), np.array([p * mu]), alpha)[0]))
        assert pmf[0] >= p0_b4 - 1e-12

        # Gauss-Jacobi n=32 vs Adaptive Quadrature precision < 1e-11
        for k_check in (0, 2, 20):
            ref = beta_nb2_logpmf_adaptive(k_check, mu, alpha, p, rho)
            got = float(log_pmf[k_check])
            assert abs(got - ref) < 1e-11

    # Verify extreme large (a + b) overflow protection in scipy_with_fallback
    a_big, b_big = beta_ab(0.8, 0.0002)  # a + b = 4999
    u_fb, lw_fb, _ = gauss_jacobi_beta_nodes_weights(a_big, b_big, 32, method="scipy_with_fallback")
    assert np.all(np.isfinite(u_fb)) and np.all(np.isfinite(lw_fb))
    ll_fb = float(beta_nb2_logpmf_quad(2, 2.0, 0.3, u_fb, lw_fb))
    ll_ref = beta_nb2_logpmf_adaptive(2, 2.0, 0.3, 0.8, 0.0002)
    assert abs(ll_fb - ll_ref) < 1e-7


# =============================================================================
# 5. 100x Future Late-Report Perturbation, Train-Serve Consistency & Holdout Quarantine
# =============================================================================
def test_100x_future_late_report_perturbation_zero_leakage():
    """Inject 100x late reports with R >= as_of(2018Q4) and verify zero change at 2018Q4 + positive control at 2019Q1."""
    events = load_p11a_events()
    intensity = load_p11a_intensity()
    bins_all = groups(intensity)
    params = load_p11a_params(180)

    q_target = "2018Q4"
    q_next = "2019Q1"
    t_q = int(params[q_target]["fit"])
    t_next = int(params[q_next]["fit"])
    as_of_date = WEEKS[t_q]  # 2018-10-01

    cum_orig, mat_orig = build_observed_count_tensor(events)
    sl_orig = build_training_slice(t_q, cum_orig, mat_orig, params[q_target], bins_all, include_immature=True)

    # Create 100x synthetic future late reports occurring in immature weeks [t_q - 20, t_q - 1]
    # with report date R == as_of_date (strictly NOT visible before as_of_date!)
    base_sub = events[(events["w"] >= t_q - 20) & (events["w"] < t_q) & (events["delay"] >= 0)].head(100).copy()
    pert_parts = []
    for _ in range(100):
        c = base_sub.copy()
        c["r"] = as_of_date
        c["delay"] = (c["r"] - c["o"]).dt.days
        c["age"] = c["delay"] + c["dow"]
        pert_parts.append(c)
    events_pert = pd.concat([events] + pert_parts, ignore_index=True)

    cum_pert, mat_pert = build_observed_count_tensor(events_pert)
    sl_pert = build_training_slice(t_q, cum_pert, mat_pert, params[q_target], bins_all, include_immature=True)

    # Zero leakage: 2018Q4 training indices, y_obs, and p_hat MUST be bit-for-bit identical!
    np.testing.assert_array_equal(sl_orig["idx"], sl_pert["idx"])
    np.testing.assert_array_equal(sl_orig["y"], sl_pert["y"])
    np.testing.assert_array_equal(sl_orig["p"], sl_pert["p"])

    # Positive control: at 2019Q1 (as_of = 2018-12-31 > 2018-10-01), those 10,000 reports MUST appear!
    sl_next_orig = build_training_slice(t_next, cum_orig, mat_orig, params[q_next], bins_all, include_immature=True)
    sl_next_pert = build_training_slice(t_next, cum_pert, mat_pert, params[q_next], bins_all, include_immature=True)
    assert sl_next_pert["y"].sum() > sl_next_orig["y"].sum() + 5000


def test_train_serve_consistency_decision_time_features():
    """Verify F0 input features X(w) on immature training weeks use decision-time Lag 1 (not future mature counts)."""
    events = load_p11a_events()
    cum, mat = build_observed_count_tensor(events)
    f0 = pd.read_parquet(P11A / "F0.parquet", columns=["total_lag_1"])
    # Check an immature week of 2019Q4 (e.g., w = t_2019Q4 - 1, where lag_1 refers to week w - 1)
    params = load_p11a_params(180)
    t_q = int(params["2019Q4"]["fit"])
    w = t_q - 1
    row_slice = slice((w - START_IDX) * G, (w - START_IDX + 1) * G)
    f0_lag1 = f0["total_lag_1"].to_numpy()[row_slice]
    # Decision-time visible count at w for week w-1 is cum[1, w-1] (or includes >180d not possible at lag 1)
    vis_lag1 = cum[1, w - 1].astype(np.float32)
    mat_lag1 = mat[w - 1].astype(np.float32)
    np.testing.assert_array_equal(f0_lag1, vis_lag1)
    assert mat_lag1.sum() > vis_lag1.sum() + 50  # Confirm lag 1 was NOT backfilled to mature truth!


def test_holdout_quarantine_and_deliverables_integrity():
    """Verify 2024-07-01+ holdout quarantine and integrity of Phase 11B deliverables."""
    events = load_p11a_events()
    assert events["r"].max() < pd.Timestamp("2024-07-01")
    assert events["o"].max() <= pd.Timestamp("2020-01-05")

    required_csvs = [
        "eb_median_supplement.csv",
        "rho_estimation_quarters.csv",
        "quadrature_benchmark.csv",
        "synthetic_regime_sweep.csv",
        "probabilistic_metrics_p11b.csv",
        "regime_and_outlier_sensitivity.csv",
        "bootstrap_results_p11b.csv",
    ]
    for fname in required_csvs:
        p = O / fname
        assert p.exists(), f"Missing deliverable: {fname}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Empty deliverable: {fname}"

    # Verify exact Phase 10B B/C/D reproduction in probabilistic_metrics_p11b.csv
    sc = pd.read_csv(O / "probabilistic_metrics_p11b.csv").set_index("model")
    p10b = pd.read_csv(P10B / "model_metrics.csv").set_index("model")
    for p11b_name, p10b_code in [("B0_Global", "B"), ("B0_Group", "C"), ("B0_Linear", "D")]:
        ref = p10b.loc[p10b_code]
        if isinstance(ref, pd.DataFrame):
            ref = ref.iloc[0]
        assert abs(sc.loc[p11b_name, "mean_nll"] - float(ref["mean_nll"])) < 1e-12
        assert abs(sc.loc[p11b_name, "discrete_rps"] - float(ref["discrete_rps"])) < 1e-12
        assert sc.loc[p11b_name, "n"] == 94671
