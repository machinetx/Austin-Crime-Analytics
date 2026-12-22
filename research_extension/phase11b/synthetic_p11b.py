"""Phase 11B: Controlled Synthetic Regime Sweep (p x rho x drift x p_hat_bias).

Directly answers the core scientific question:
  Under what reporting completeness p, distribution drift delta, batch correlation rho,
  and p-estimation bias eps_p does incorporating immature training labels (B4/B5/B6)
  outperform mature-only training (B0), and when do B5/B6 beat B4?

Outputs:
  - synthetic_regime_sweep.csv
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common_p11b import O, save_csv
from nb_solver import nb2_loglik_elements
from quadrature_p11b import (
    alpha_eff_moment_matching,
    beta_ab,
    beta_nb2_loss_grad_hess_wrt_f,
    gauss_jacobi_beta_nodes_weights,
)


def _fit_nb2_glm(
    X: np.ndarray,
    y: np.ndarray,
    alpha: np.ndarray,
    log_p: np.ndarray,
    ridge: float = 0.5,
) -> np.ndarray:
    """Fit regularized NB2 log-link model (L-BFGS-B with exact analytical gradient in float64).
    Shrinks non-intercept coefficients (including the recent-regime shift coef) with ridge penalty.
    """
    n, d = X.shape
    reg_mask = np.ones(d, dtype=np.float64)
    reg_mask[0] = 0.0  # do not penalize baseline intercept

    def obj(w):
        f = np.clip(X @ w, -15.0, 15.0)
        eta = f + log_p
        mu = np.exp(eta)
        nll = -np.sum(nb2_loglik_elements(y, mu, alpha))
        loss = nll + 0.5 * ridge * np.sum(reg_mask * (w ** 2))
        g_eta = (mu - y) / (1.0 + alpha * mu)
        grad = X.T @ g_eta + ridge * reg_mask * w
        return float(loss), grad

    w0 = np.zeros(d, dtype=np.float64)
    w0[0] = np.log(max(np.mean(y / np.exp(log_p)), 0.1))
    res = minimize(obj, w0, jac=True, method="L-BFGS-B", options={"ftol": 1e-11, "maxiter": 200})
    return res.x


def _fit_beta_nb2_glm(
    X: np.ndarray,
    y: np.ndarray,
    alpha_base: float,
    imm_mask: np.ndarray,
    u_imm: np.ndarray,
    lw_imm: np.ndarray,
    ridge: float = 0.5,
) -> np.ndarray:
    """Fit regularized Beta-NB2 exact marginal likelihood model (B6) via L-BFGS-B."""
    n, d = X.shape
    reg_mask = np.ones(d, dtype=np.float64)
    reg_mask[0] = 0.0
    mat_mask = ~imm_mask
    X_m, y_m = X[mat_mask], y[mat_mask]
    X_i, y_i = X[imm_mask], y[imm_mask]

    def obj(w):
        f_m = np.clip(X_m @ w, -15.0, 15.0)
        mu_m = np.exp(f_m)
        nll_m = -np.sum(nb2_loglik_elements(y_m, mu_m, alpha_base))
        g_m = (mu_m - y_m) / (1.0 + alpha_base * mu_m)

        f_i = np.clip(X_i @ w, -15.0, 15.0)
        nll_i_arr, g_i, _ = beta_nb2_loss_grad_hess_wrt_f(y_i, f_i, alpha_base, u_imm, lw_imm)

        loss = nll_m + float(np.sum(nll_i_arr)) + 0.5 * ridge * np.sum(reg_mask * (w ** 2))
        grad = X_m.T @ g_m + X_i.T @ g_i + ridge * reg_mask * w
        return float(loss), grad

    w0 = np.zeros(d, dtype=np.float64)
    w0[0] = np.log(max(np.mean(y_m), 0.1))
    res = minimize(obj, w0, jac=True, method="L-BFGS-B", options={"ftol": 1e-11, "maxiter": 200})
    return res.x


def run_synthetic_sweep() -> pd.DataFrame:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # Panel geometry per replicate: 60 spatial units x (40 mature + 16 immature + 12 future test weeks)
    n_units = 60
    t_mat = 40
    t_imm = 16
    t_test = 12
    alpha_true = 0.40
    n_reps = 15
    n_quad = 24
    ridge = 1.0  # mild regularization on shift / slopes

    p_grid = [0.20, 0.50, 0.80, 0.95]
    rho_grid = [0.0, 0.01, 0.05, 0.15]
    drift_grid = [0.0, 0.15, 0.35, 0.60]
    bias_grid = [0.0, 0.05, -0.05]  # p_hat = clip(p + eps_p, 0.05, 0.99)

    # Fixed spatial covariate & time structure
    x_unit = rng.normal(0.0, 0.7, size=n_units)
    # Design matrix: [1, x_unit, is_recent_regime]
    # Note: is_recent_regime = 0 in mature window, 1 in immature + future test window
    def build_X(n_w: int, is_recent: float) -> np.ndarray:
        x_rep = np.tile(x_unit, n_w)
        return np.column_stack([np.ones(n_w * n_units), x_rep, np.full(n_w * n_units, is_recent)])

    X_mat = build_X(t_mat, 0.0)
    X_imm = build_X(t_imm, 1.0)
    X_all = np.vstack([X_mat, X_imm])
    X_test = build_X(t_test, 1.0)
    imm_mask = np.zeros(len(X_all), dtype=bool)
    imm_mask[len(X_mat):] = True

    beta_base = np.array([0.1, 0.75, 0.0], dtype=np.float64)

    # Pre-cache quadrature nodes per (p_hat, rho)
    quad_cache = {}
    for p_true in p_grid:
        for eps_p in bias_grid:
            p_hat = float(np.clip(p_true + eps_p, 0.05, 0.99))
            for rho in rho_grid:
                if rho > 0.0:
                    a, b = beta_ab(p_hat, rho)
                    u_q, lw_q, _ = gauss_jacobi_beta_nodes_weights(a, b, n_quad, method="golub_welsch")
                    quad_cache[(p_hat, rho)] = (
                        np.broadcast_to(u_q[None, :], (len(X_imm), n_quad)).copy(),
                        np.broadcast_to(lw_q[None, :], (len(X_imm), n_quad)).copy(),
                    )

    rows = []
    # Run full factorial for eps_p == 0.0 (4 x 4 x 4 = 64 cells) + sensitivity for eps_p in {+0.05, -0.05} on rho in {0.0, 0.05} (32 + 32 = 64 cells)
    combos = []
    for p_true in p_grid:
        for rho in rho_grid:
            for drift in drift_grid:
                combos.append((p_true, rho, drift, 0.0))
                if rho in (0.0, 0.05):
                    combos.append((p_true, rho, drift, 0.05))
                    combos.append((p_true, rho, drift, -0.05))

    for ci, (p_true, rho, drift, eps_p) in enumerate(combos):
        p_hat = float(np.clip(p_true + eps_p, 0.05, 0.99))
        beta_true = beta_base.copy()
        beta_true[2] = drift

        mu_mat_true = np.exp(X_mat @ beta_true)
        mu_imm_true = np.exp(X_imm @ beta_true)
        mu_test_true = np.exp(X_test @ beta_true)

        # Accumulate metrics across replicates
        acc = {m: dict(nll=[], bias=[], rmse=[], shift_err=[]) for m in ("B0", "B1", "B4", "B5", "B6")}

        log_p_b1 = np.zeros(len(X_all), dtype=np.float64)
        log_p_thin = np.where(imm_mask, np.log(p_hat), 0.0)
        alpha_b4 = np.full(len(X_all), alpha_true, dtype=np.float64)
        a_eff_val = float(alpha_eff_moment_matching(alpha_true, p_hat, rho)) if rho > 0 else alpha_true
        alpha_b5 = np.where(imm_mask, a_eff_val, alpha_true)

        r_true = 1.0 / alpha_true
        if rho > 0.0:
            a_true_b, b_true_b = beta_ab(p_true, rho)

        for rep in range(n_reps):
            # Generate NB2 mature, immature true counts, and test counts
            lam_mat = rng.gamma(shape=r_true, scale=mu_mat_true / r_true)
            y_mat = rng.poisson(lam_mat).astype(np.float64)

            lam_imm = rng.gamma(shape=r_true, scale=mu_imm_true / r_true)
            y_imm_full = rng.poisson(lam_imm)
            if rho > 0.0:
                # Batch-correlated reporting probability per (unit, week) drawn from Beta(a_true, b_true)
                u_draw = rng.beta(a_true_b, b_true_b, size=len(y_imm_full))
                y_imm_obs = rng.binomial(y_imm_full, u_draw).astype(np.float64)
            else:
                y_imm_obs = rng.binomial(y_imm_full, p_true).astype(np.float64)

            lam_test = rng.gamma(shape=r_true, scale=mu_test_true / r_true)
            y_test = rng.poisson(lam_test).astype(np.float64)

            y_all = np.concatenate([y_mat, y_imm_obs])

            # B0: Mature-only
            w_b0 = _fit_nb2_glm(X_mat[:, :2], y_mat, np.full(len(y_mat), alpha_true), np.zeros(len(y_mat)), ridge=ridge)
            w_b0_full = np.r_[w_b0, 0.0]

            # B1: Immature ignoring delay (p=1)
            w_b1 = _fit_nb2_glm(X_all, y_all, alpha_b4, log_p_b1, ridge=ridge)

            # B4: NB2 Thinning (original alpha)
            w_b4 = _fit_nb2_glm(X_all, y_all, alpha_b4, log_p_thin, ridge=ridge)

            # B5: Beta-Binomial Moment Matching (alpha_eff)
            if rho == 0.0:
                w_b5 = w_b4.copy()
                w_b6 = w_b4.copy()
            else:
                w_b5 = _fit_nb2_glm(X_all, y_all, alpha_b5, log_p_thin, ridge=ridge)
                u_imm, lw_imm = quad_cache[(p_hat, rho)]
                w_b6 = _fit_beta_nb2_glm(X_all, y_all, alpha_true, imm_mask, u_imm, lw_imm, ridge=ridge)

            for mname, w in [("B0", w_b0_full), ("B1", w_b1), ("B4", w_b4), ("B5", w_b5), ("B6", w_b6)]:
                mu_pred = np.exp(np.clip(X_test @ w, -15.0, 15.0))
                nll_val = float(-np.mean(nb2_loglik_elements(y_test, mu_pred, alpha_true)))
                acc[mname]["nll"].append(nll_val)
                acc[mname]["bias"].append(float(np.mean(mu_pred - y_test)))
                acc[mname]["rmse"].append(float(np.sqrt(np.mean((mu_pred - y_test) ** 2))))
                acc[mname]["shift_err"].append(float(w[2] - drift))

        # Oracle true NLL on test
        row = dict(
            p_true=p_true,
            rho_true=rho,
            drift_delta=drift,
            p_hat_bias=eps_p,
            p_hat=p_hat,
            alpha_eff=a_eff_val,
            n_reps=n_reps,
        )
        for mname in ("B0", "B1", "B4", "B5", "B6"):
            row[f"{mname}_nll"] = float(np.mean(acc[mname]["nll"]))
            row[f"{mname}_bias"] = float(np.mean(acc[mname]["bias"]))
            row[f"{mname}_rmse"] = float(np.mean(acc[mname]["rmse"]))
            row[f"{mname}_shift_rmse"] = float(np.sqrt(np.mean(np.square(acc[mname]["shift_err"]))))

        row["dNLL_B4_minus_B0"] = row["B4_nll"] - row["B0_nll"]
        row["dNLL_B5_minus_B0"] = row["B5_nll"] - row["B0_nll"]
        row["dNLL_B6_minus_B0"] = row["B6_nll"] - row["B0_nll"]
        row["dNLL_B5_minus_B4"] = row["B5_nll"] - row["B4_nll"]
        row["dNLL_B6_minus_B5"] = row["B6_nll"] - row["B5_nll"]
        row["best_model"] = min(("B0", "B1", "B4", "B5", "B6"), key=lambda m: row[f"{m}_nll"])
        row["thinning_beats_B0"] = bool(min(row["B4_nll"], row["B5_nll"], row["B6_nll"]) < row["B0_nll"])
        rows.append(row)

        if (ci + 1) % 32 == 0:
            print(f"Synthetic sweep {ci + 1}/{len(combos)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    save_csv(df, "synthetic_regime_sweep")
    print("\n=== Synthetic Sweep Summary (eps_p = 0.0) ===")
    s0 = df[df["p_hat_bias"] == 0.0]
    print(f"Thinning beats B0 in {s0['thinning_beats_B0'].sum()}/{len(s0)} unbiased regimes")
    print(s0.pivot_table(index=["drift_delta", "rho_true"], columns="p_true", values="dNLL_B5_minus_B0").round(5).to_string())
    print(f"Done in {time.perf_counter() - t0:.2f}s")
    return df


if __name__ == "__main__":
    run_synthetic_sweep()
