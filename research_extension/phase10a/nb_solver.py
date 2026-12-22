"""Phase 10A Task 1: Custom NB2 Maximum Likelihood Solver (Observed Newton vs Fisher Scoring).

Standard NB2 log-link parameterization:
    mu_i = exp(eta_i),  eta_i = x_i^T beta,  alpha > 0 (r = 1 / alpha)
    E[Y_i | X_i] = mu_i,  Var(Y_i | X_i) = mu_i + alpha * mu_i^2.

Implemented strictly in float64 using NumPy/SciPy primitives (gammaln, digamma, polygamma, linalg).
Supports:
  - Kernel A: Fisher Scoring (IRLS) with expected negative Hessian weight w_exp = mu / (1 + alpha * mu)
  - Kernel B: Observed Newton-Raphson with observed negative Hessian weight w_obs = mu * (1 + alpha * y) / (1 + alpha * mu)^2
  - Armijo backtracking line search & Hessian singularity protection
  - Optional mean-scale L2 numerical damping (lambda_mean >= 0; lambda_mean = 0 for exact MLE)
  - Exact Profile MLE over theta = log(alpha) using 1D damped Newton-Raphson with bounded Brent fallback
  - Smooth boundary handling as alpha -> 0+ (degenerating to Poisson MLE)
  - Both arbitrary dense design matrices X and fast block-structured categorical fixed effects (group_ids)
"""
from __future__ import annotations

import time
import numpy as np
from scipy import linalg as sp_linalg
from scipy.optimize import minimize_scalar
from scipy.special import digamma, gammaln, polygamma, xlogy

ALPHA_POISSON_TOL = 1e-12
ETA_CLIP = 500.0


def _is_nonneg_int_array(y: np.ndarray) -> bool:
    if y.size == 0:
        return False
    return bool(np.all(y >= 0) and np.all(y == np.floor(y)) and np.max(y) <= 20000)


def nb2_loglik_elements(y: np.ndarray, mu: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """Exact elementwise NB2 log-likelihood including -ln(y!) constant (float64).

    Supports scalar alpha >= 0 or 1D array alpha_i >= 0 of the same length as y.
    Smoothly reduces to exact Poisson log-likelihood when alpha <= ALPHA_POISSON_TOL.
    """
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    mu_safe = np.maximum(mu, 1e-300)
    log_y_fact = gammaln(y + 1.0)

    if np.ndim(alpha) == 0:
        a = float(alpha)
        if a <= ALPHA_POISSON_TOL:
            return xlogy(y, mu_safe) - mu_safe - log_y_fact

        am = a * mu_safe
        # log(1 + a*mu) without overflow even for huge a*mu
        log_1_am = np.where(am > 1e8, np.log(am) + np.log1p(1.0 / np.maximum(am, 1.0)), np.log1p(am))
        r = 1.0 / a

        if _is_nonneg_int_array(y) and int(y.max()) <= 2000:
            y_int = y.astype(np.int64)
            max_y = int(y_int.max())
            lut = np.empty(max_y + 1, dtype=np.float64)
            lut[0] = 0.0
            if max_y > 0:
                lut[1:] = np.cumsum(np.log1p(np.arange(max_y, dtype=np.float64) * a))
            gamma_plus_ylogalpha = lut[y_int]
            # r * log(1 + a*mu) = mu * (log1p(a*mu) / (a*mu))
            ratio = np.where(am > 1e-12, log_1_am / am, 1.0 - 0.5 * am + (am * am) / 3.0)
            return gamma_plus_ylogalpha - log_y_fact + xlogy(y, mu_safe) - y * log_1_am - mu_safe * ratio

        return (
            gammaln(y + r)
            - gammaln(r)
            - log_y_fact
            + xlogy(y, a * mu_safe)
            - (y + r) * log_1_am
        )

    # Vector alpha_i
    a = np.asarray(alpha, dtype=np.float64)
    out = np.empty_like(y, dtype=np.float64)
    pois_mask = a <= ALPHA_POISSON_TOL
    if np.any(pois_mask):
        yp = y[pois_mask]
        mp = mu_safe[pois_mask]
        out[pois_mask] = xlogy(yp, mp) - mp - log_y_fact[pois_mask]
    nb_mask = ~pois_mask
    if np.any(nb_mask):
        yn = y[nb_mask]
        mn = mu_safe[nb_mask]
        an = a[nb_mask]
        r = 1.0 / an
        am = an * mn
        log_1_am = np.where(am > 1e8, np.log(am) + np.log1p(1.0 / np.maximum(am, 1.0)), np.log1p(am))
        out[nb_mask] = (
            gammaln(yn + r)
            - gammaln(r)
            - log_y_fact[nb_mask]
            + xlogy(yn, am)
            - (yn + r) * log_1_am
        )
    return out


def nb2_loglik(y: np.ndarray, mu: np.ndarray, alpha: float | np.ndarray) -> float:
    return float(np.sum(nb2_loglik_elements(y, mu, alpha)))


def nb2_theta_terms(y: np.ndarray, mu: np.ndarray, theta: float) -> tuple[float, float, float]:
    """Exact profile log-likelihood, 1st derivative d(ll)/d(theta), and 2nd derivative d^2(ll)/d(theta^2)
    where theta = log(alpha), r = exp(-theta) = 1 / alpha, for fixed mu.
    """
    y = np.asarray(y, dtype=np.float64)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 1e-300)
    alpha = float(np.exp(theta))
    r = float(np.exp(-theta))
    am = alpha * mu
    log_1_am = np.where(am > 1e8, np.log(am) + np.log1p(1.0 / np.maximum(am, 1.0)), np.log1p(am))
    inv_1_am = 1.0 / (1.0 + am)
    ll = nb2_loglik(y, mu, alpha)

    if alpha < 1e-4 and _is_nonneg_int_array(y):
        y_int = y.astype(np.int64)
        max_y = int(y_int.max())
        j = np.arange(max_y, dtype=np.float64)
        denom = 1.0 + j * alpha
        d_lut = np.empty(max_y + 1, dtype=np.float64)
        t_lut = np.empty(max_y + 1, dtype=np.float64)
        d_lut[0] = 0.0
        t_lut[0] = 0.0
        if max_y > 0:
            # psi(y+r) - psi(r) = alpha * sum_{j=0}^{y-1} 1/(1 + j*alpha)
            d_lut[1:] = alpha * np.cumsum(1.0 / denom)
            # psi_1(y+r) - psi_1(r) = -alpha^2 * sum_{j=0}^{y-1} 1/(1 + j*alpha)^2
            t_lut[1:] = -(alpha * alpha) * np.cumsum(1.0 / (denom * denom))
        diff_psi = d_lut[y_int]
        diff_psi1 = t_lut[y_int]
    else:
        diff_psi = digamma(y + r) - digamma(r)
        diff_psi1 = polygamma(1, y + r) - polygamma(1, r)

    # d(ll_i)/dr = (psi(y_i + r) - psi(r)) - log(1 + a*mu_i) + a*(mu_i - y_i)/(1 + a*mu_i)
    dl_dr = diff_psi - log_1_am + alpha * (mu - y) * inv_1_am

    # d^2(ll_i)/dr^2 = (psi_1(y_i + r) - psi_1(r)) + 1/r - 1/(r + mu_i) + (y_i - mu_i)/(r + mu_i)^2
    # Note: 1/r - 1/(r + mu_i) = alpha * am / (1 + am),  (y_i - mu_i)/(r + mu_i)^2 = alpha^2 * (y_i - mu_i) / (1 + am)^2
    d2l_dr2 = diff_psi1 + alpha * am * inv_1_am + (alpha * alpha) * (y - mu) * (inv_1_am * inv_1_am)

    # Chain rule: r = exp(-theta), dr/dtheta = -r, d^2r/dtheta^2 = r
    # d(ll)/d(theta) = -r * d(ll)/dr
    # d^2(ll)/d(theta^2) = r^2 * d^2(ll)/dr^2 + r * d(ll)/dr
    d1 = float(np.sum(-r * dl_dr))
    d2 = float(np.sum((r * r) * d2l_dr2 + r * dl_dr))
    return ll, d1, d2


def solve_alpha_profile(
    y: np.ndarray,
    mu: np.ndarray,
    theta_init: float | None = None,
    theta_bounds: tuple[float, float] = (-18.0, 8.0),
    tol: float = 1e-10,
    maxiter: int = 60,
) -> dict:
    """Profile MLE for dispersion alpha = exp(theta) given fixed mu.

    Uses damped 1D Newton-Raphson in theta = log(alpha) with Armijo backtracking
    and automatic fallback to bounded Brent optimization. Handles alpha -> 0+
    boundary cleanly (smooth reduction to Poisson when data are not overdispersed).
    """
    y = np.asarray(y, dtype=np.float64)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 1e-300)
    lo, hi = float(theta_bounds[0]), float(theta_bounds[1])

    # Cameron-Trivedi score test statistic for overdispersion at alpha = 0+
    # d(ll)/d(alpha)|_{alpha=0+} = 0.5 * sum((y - mu)^2 - y)
    score_zero = 0.5 * float(np.sum((y - mu) ** 2 - y))
    ll_pois = nb2_loglik(y, mu, 0.0)

    # Coarse grid check to ensure global bracket & safe initialization
    grid = np.linspace(lo, hi, 17)
    grid_lls = np.array([nb2_loglik(y, mu, float(np.exp(th))) for th in grid])
    best_grid_idx = int(np.argmax(grid_lls))
    best_grid_ll = float(grid_lls[best_grid_idx])

    if score_zero <= 0.0 and best_grid_ll <= ll_pois + 1e-12:
        return dict(
            alpha=0.0,
            theta=-np.inf,
            ll=ll_pois,
            grad_theta=0.0,
            iterations=0,
            backtracks=0,
            used_brent=False,
            boundary_poisson=True,
            converged=True,
        )

    if theta_init is None or not np.isfinite(theta_init):
        denom = float(np.sum(mu * mu))
        mom = max((float(np.sum((y - mu) ** 2 - mu))) / max(denom, 1e-12), 1e-4)
        th_mom = float(np.clip(np.log(mom), lo + 0.5, hi - 0.5))
        ll_mom = nb2_loglik(y, mu, float(np.exp(th_mom)))
        theta = th_mom if ll_mom >= best_grid_ll else float(grid[best_grid_idx])
    else:
        theta = float(np.clip(theta_init, lo + 1e-3, hi - 1e-3))
        if nb2_loglik(y, mu, float(np.exp(theta))) < best_grid_ll - 1.0:
            theta = float(grid[best_grid_idx])

    backtracks = 0
    used_brent = False
    converged = False
    it = 0
    ll, d1, d2 = nb2_theta_terms(y, mu, theta)

    for it in range(1, maxiter + 1):
        scale_g = max(1.0, abs(ll))
        if abs(d1) <= tol * scale_g:
            converged = True
            break

        # Check boundary optimality
        if (theta <= lo + 1e-9 and d1 <= 0.0) or (theta >= hi - 1e-9 and d1 >= 0.0):
            converged = True
            break

        # Damped 1D Newton step for maximization: step = -d1 / d2 when d2 < 0
        if np.isfinite(d2) and d2 < -1e-12:
            step = -d1 / d2
        else:
            # Non-concave region: damped gradient ascent step
            step = np.sign(d1) * min(1.0, abs(d1) / max(1.0, abs(d2) + 1.0))

        # Trust region cap on theta step
        step = float(np.clip(step, -3.0, 3.0))
        if d1 * step <= 0.0:
            step = float(np.sign(d1) * 0.5)

        accepted = False
        for j in range(30):
            h = 0.5 ** j
            th_new = float(np.clip(theta + h * step, lo, hi))
            actual_step = th_new - theta
            if abs(actual_step) < 1e-15:
                break
            ll_new = nb2_loglik(y, mu, float(np.exp(th_new)))
            if np.isfinite(ll_new) and ll_new >= ll + 1e-4 * actual_step * d1 - 1e-12 * max(1.0, abs(ll)):
                backtracks += j
                theta = th_new
                ll, d1, d2 = nb2_theta_terms(y, mu, theta)
                accepted = True
                break
        if not accepted:
            break
        if abs(actual_step) <= 1e-11 * (1.0 + abs(theta)) and abs(d1) <= 1e-7 * scale_g:
            converged = True
            break

    # Safe fallback to bounded Brent if Newton did not reach tight gradient optimality
    if not converged or not np.isfinite(ll):
        used_brent = True
        res = minimize_scalar(
            lambda th: -nb2_loglik(y, mu, float(np.exp(th))),
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-10, "maxiter": 200},
        )
        if res.success and -float(res.fun) >= ll - 1e-10:
            theta = float(res.x)
            ll, d1, d2 = nb2_theta_terms(y, mu, theta)
            converged = True

    # Final comparison against Poisson boundary (alpha = 0)
    if ll_pois >= ll - 1e-12 and theta <= lo + 1e-3:
        return dict(
            alpha=0.0,
            theta=-np.inf,
            ll=ll_pois,
            grad_theta=0.0,
            iterations=it,
            backtracks=backtracks,
            used_brent=used_brent,
            boundary_poisson=True,
            converged=True,
        )

    return dict(
        alpha=float(np.exp(theta)),
        theta=float(theta),
        ll=float(ll),
        grad_theta=float(d1),
        iterations=it,
        backtracks=backtracks,
        used_brent=used_brent,
        boundary_poisson=False,
        converged=bool(converged),
    )


def _linear_predictor(
    X: np.ndarray,
    beta: np.ndarray,
    group_ids: np.ndarray | None = None,
    n_groups: int = 0,
    add_intercept: bool = False,
) -> np.ndarray:
    p = X.shape[1]
    eta = X @ beta[:p]
    offset = p
    if group_ids is not None and n_groups > 0:
        eta = eta + beta[offset + group_ids]
        offset += n_groups
    if add_intercept:
        eta = eta + beta[offset]
    return eta


def nb2_beta_terms(
    X: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
    alpha: float,
    l2_mean: float = 0.0,
    pen_mask: np.ndarray | None = None,
    group_ids: np.ndarray | None = None,
    n_groups: int = 0,
    add_intercept: bool = False,
    kernel: str = "both",
) -> dict:
    """Compute penalized NB2 log-likelihood, score gradient, and negative Hessian(s) w.r.t. beta.

    Objective maximized:
        Q(beta) = ll(beta, alpha) - 0.5 * n * l2_mean * sum_{j in pen} beta_j^2

    Negative Hessian weights:
        w_obs = mu * (1 + alpha * y) / (1 + alpha * mu)^2   (Observed Newton-Raphson)
        w_exp = mu / (1 + alpha * mu)                        (Fisher Scoring / IRLS)
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    n, p = X.shape
    total_dim = p + (n_groups if group_ids is not None else 0) + (1 if add_intercept else 0)
    assert beta.shape == (total_dim,), f"beta dim {beta.shape} != {total_dim}"

    eta = _linear_predictor(X, beta, group_ids, n_groups, add_intercept)
    if not np.isfinite(eta).all() or float(np.max(np.abs(eta))) > ETA_CLIP:
        raise FloatingPointError("eta_range")

    mu = np.exp(eta)
    ll = nb2_loglik(y, mu, alpha)

    if pen_mask is None:
        pen_mask = np.zeros(total_dim, dtype=np.float64)
    else:
        pen_mask = np.asarray(pen_mask, dtype=np.float64)

    lam_sum = float(n * l2_mean)
    pen_val = 0.5 * lam_sum * float(np.sum(pen_mask * (beta ** 2)))
    obj = ll - pen_val

    denom = 1.0 + alpha * mu
    r_score = (y - mu) / denom  # d(ll_i)/d(eta_i)

    # Gradient of Q(beta)
    g_parts = [X.T @ r_score]
    if group_ids is not None and n_groups > 0:
        g_parts.append(np.bincount(group_ids, weights=r_score, minlength=n_groups))
    if add_intercept:
        g_parts.append(np.array([float(np.sum(r_score))], dtype=np.float64))
    grad = np.concatenate(g_parts) - lam_sum * pen_mask * beta

    def _build_hess(w: np.ndarray) -> np.ndarray:
        H = np.zeros((total_dim, total_dim), dtype=np.float64)
        wX = w[:, None] * X
        H[:p, :p] = X.T @ wX
        off = p
        if group_ids is not None and n_groups > 0:
            # Block (F, G): sum_{i: g_i = c} w_i * X_i
            # Fast matrix multiply via bincount / sparse-like accumulation
            H_fg = np.zeros((p, n_groups), dtype=np.float64)
            # Vectorized along feature dimension using bincount (p=75, super fast!)
            for j in range(p):
                H_fg[j] = np.bincount(group_ids, weights=wX[:, j], minlength=n_groups)
            H[:p, off : off + n_groups] = H_fg
            H[off : off + n_groups, :p] = H_fg.T
            h_gg = np.bincount(group_ids, weights=w, minlength=n_groups)
            H[off : off + n_groups, off : off + n_groups] = np.diag(h_gg)
            if add_intercept:
                H[off : off + n_groups, -1] = h_gg
                H[-1, off : off + n_groups] = h_gg
            off += n_groups
        if add_intercept:
            h_f1 = wX.sum(axis=0)
            H[:p, -1] = h_f1
            H[-1, :p] = h_f1
            H[-1, -1] = float(np.sum(w))
        if lam_sum > 0.0:
            H[np.arange(total_dim), np.arange(total_dim)] += lam_sum * pen_mask
        return H

    out = dict(ll=ll, obj=obj, grad=grad, mu=mu, eta=eta)
    if kernel in ("newton", "both"):
        w_obs = mu * (1.0 + alpha * y) / (denom * denom)
        out["H_obs"] = _build_hess(w_obs)
    if kernel in ("fisher", "both"):
        w_exp = mu / denom
        out["H_exp"] = _build_hess(w_exp)
    return out


def _safe_solve_spd(H: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Solve H * delta = g with Cholesky + adaptive diagonal ridge singularity protection."""
    d = H.shape[0]
    H_sym = 0.5 * (H + H.T)
    ridge = 0.0

    # Fast path: direct Cholesky on SPD matrix
    try:
        c, low = sp_linalg.cho_factor(H_sym, lower=True, check_finite=False)
        delta = sp_linalg.cho_solve((c, low), g, check_finite=False)
        if np.isfinite(delta).all() and float(g @ delta) > 0.0:
            diag_abs = np.abs(np.diag(c))
            cond_est = float((diag_abs.max() / max(diag_abs.min(), 1e-30)) ** 2)
            return delta, ridge, cond_est
    except sp_linalg.LinAlgError:
        pass

    # Fallback: adaptive diagonal damping (Levenberg-Marquardt safeguard)
    diag_scale = max(float(np.mean(np.diag(H_sym))), 1.0)
    for exp in range(-10, 4):
        ridge = diag_scale * (10.0 ** exp)
        H_reg = H_sym.copy()
        H_reg[np.arange(d), np.arange(d)] += ridge
        try:
            c, low = sp_linalg.cho_factor(H_reg, lower=True, check_finite=False)
            delta = sp_linalg.cho_solve((c, low), g, check_finite=False)
            if np.isfinite(delta).all() and float(g @ delta) > 0.0:
                cond_est = float(np.linalg.cond(H_reg))
                return delta, ridge, cond_est
        except sp_linalg.LinAlgError:
            continue

    # Last resort: minimum-norm least squares
    delta = np.linalg.lstsq(H_sym, g, rcond=None)[0]
    if float(g @ delta) <= 0.0:
        delta = g / max(float(np.linalg.norm(g)), 1.0)
    return delta, float("nan"), float("inf")


def _solve_beta_fixed_alpha(
    X: np.ndarray,
    y: np.ndarray,
    beta_init: np.ndarray,
    alpha: float,
    kernel: str = "newton",
    l2_mean: float = 0.0,
    pen_mask: np.ndarray | None = None,
    group_ids: np.ndarray | None = None,
    n_groups: int = 0,
    add_intercept: bool = False,
    tol_grad: float = 1e-8,
    tol_param: float = 1e-9,
    tol_ll: float = 1e-10,
    maxiter: int = 60,
    outer_iter: int = 0,
    trace_list: list | None = None,
) -> dict:
    """Maximize penalized NB2 log-likelihood over beta for fixed alpha using Observed Newton or Fisher Scoring."""
    assert kernel in ("newton", "fisher")
    n = len(y)
    beta = beta_init.copy()
    backtracks = 0
    ridge_events = 0
    converged = False
    reason = "limit"
    cond_est = np.nan
    scale_y = max(1.0, float(np.sum(y)))

    terms = nb2_beta_terms(
        X, y, beta, alpha, l2_mean=l2_mean, pen_mask=pen_mask,
        group_ids=group_ids, n_groups=n_groups, add_intercept=add_intercept, kernel=kernel,
    )
    k = 0
    for k in range(1, maxiter + 1):
        grad = terms["grad"]
        obj = terms["obj"]
        g_inf = float(np.max(np.abs(grad)))
        H = terms["H_obs"] if kernel == "newton" else terms["H_exp"]
        delta, ridge, cond_est = _safe_solve_spd(H, grad)
        if ridge > 0.0 or not np.isfinite(ridge):
            ridge_events += 1
        slope = float(grad @ delta)
        if slope <= 0.0:
            delta = grad / max(float(np.linalg.norm(grad)), 1.0)
            slope = float(grad @ delta)

        # Armijo backtracking line search
        accepted = False
        lam_sum = float(n * l2_mean)
        step_eta = _linear_predictor(X, delta, group_ids, n_groups, add_intercept)
        for j in range(40):
            h = 0.5 ** j
            eta_new = terms["eta"] + h * step_eta
            if float(np.max(np.abs(eta_new))) > ETA_CLIP:
                continue
            beta_new = beta + h * delta
            mu_new = np.exp(eta_new)
            ll_new = nb2_loglik(y, mu_new, alpha)
            pen_new = 0.5 * lam_sum * float(np.sum(pen_mask * (beta_new ** 2))) if pen_mask is not None else 0.0
            obj_new = ll_new - pen_new
            gain = obj_new - obj
            if np.isfinite(obj_new) and gain >= 1e-4 * h * slope - 1e-11 * max(1.0, abs(obj)):
                backtracks += j
                step_inf = float(np.max(np.abs(h * delta)))
                beta = beta_new
                accepted = True
                break

        if not accepted:
            reason = "line_search"
            break

        terms = nb2_beta_terms(
            X, y, beta, alpha, l2_mean=l2_mean, pen_mask=pen_mask,
            group_ids=group_ids, n_groups=n_groups, add_intercept=add_intercept, kernel=kernel,
        )
        g_inf_new = float(np.max(np.abs(terms["grad"])))
        if trace_list is not None:
            trace_list.append(
                dict(
                    outer_iter=int(outer_iter),
                    inner_iter=int(k),
                    alpha=float(alpha),
                    ll=float(terms["ll"]),
                    obj=float(terms["obj"]),
                    grad_inf=g_inf_new,
                    step_inf=step_inf,
                    backtracks_step=int(j),
                )
            )

        if (
            g_inf_new <= tol_grad * scale_y
            and step_inf <= tol_param * (1.0 + float(np.max(np.abs(beta))))
            and abs(gain) <= tol_ll * (1.0 + abs(obj))
        ):
            converged = True
            reason = "ok"
            break

    if not converged and reason == "limit":
        g_inf_final = float(np.max(np.abs(terms["grad"])))
        if g_inf_final <= 1e-6 * scale_y:
            converged = True
            reason = "ok_relaxed"

    return dict(
        beta=beta,
        ll=float(terms["ll"]),
        obj=float(terms["obj"]),
        mu=terms["mu"],
        grad_inf=float(np.max(np.abs(terms["grad"]))),
        iterations=int(k),
        backtracks=int(backtracks),
        ridge_events=int(ridge_events),
        cond_est=float(cond_est),
        converged=bool(converged),
        reason=reason,
    )


def solve_nb2(
    X: np.ndarray,
    y: np.ndarray,
    kernel: str = "newton",
    l2_mean: float = 0.0,
    pen_mask: np.ndarray | None = None,
    group_ids: np.ndarray | None = None,
    n_groups: int = 0,
    add_intercept: bool = False,
    tol_grad: float = 1e-8,
    tol_param: float = 1e-9,
    tol_ll: float = 1e-10,
    max_outer: int = 40,
    max_inner: int = 60,
    record_trace: bool = False,
    alpha_fixed: float | None = None,
) -> dict:
    """Joint NB2 Maximum Likelihood Estimation via alternating Profile MLE.

    Alternates between:
      1. Inner beta update (Observed Newton-Raphson or Fisher Scoring) with Armijo backtracking
      2. Outer theta = log(alpha) Profile MLE (1D damped Newton with bounded Brent fallback)
    until both parameter change and gradient norm criteria are satisfied.
    """
    t0 = time.perf_counter()
    assert kernel in ("newton", "fisher"), f"Unknown kernel: {kernel}"
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    total_dim = p + (n_groups if group_ids is not None else 0) + (1 if add_intercept else 0)

    if pen_mask is None:
        if l2_mean > 0.0:
            pen_mask = np.ones(total_dim, dtype=np.float64)
            if add_intercept:
                pen_mask[-1] = 0.0
            elif np.all(X[:, 0] == 1.0):
                pen_mask[0] = 0.0
        else:
            pen_mask = np.zeros(total_dim, dtype=np.float64)
    else:
        pen_mask = np.asarray(pen_mask, dtype=np.float64)

    # Smart initialization: log(mean(y)) on intercept
    beta = np.zeros(total_dim, dtype=np.float64)
    mean_y = max(float(np.mean(y)), 1e-6)
    if add_intercept:
        beta[-1] = np.log(mean_y)
    elif np.all(X[:, 0] == 1.0):
        beta[0] = np.log(mean_y)

    trace = [] if record_trace else None
    total_inner_iters = 0
    total_beta_bt = 0
    total_alpha_iters = 0
    total_alpha_bt = 0
    total_ridge_events = 0
    brent_fallbacks = 0

    if alpha_fixed is not None:
        # Fixed-alpha mode (useful for pure kernel trajectory comparisons)
        alpha = float(alpha_fixed)
        b_res = _solve_beta_fixed_alpha(
            X, y, beta, alpha, kernel=kernel, l2_mean=l2_mean, pen_mask=pen_mask,
            group_ids=group_ids, n_groups=n_groups, add_intercept=add_intercept,
            tol_grad=tol_grad, tol_param=tol_param, tol_ll=tol_ll,
            maxiter=max_inner, outer_iter=1, trace_list=trace,
        )
        return dict(
            beta=b_res["beta"],
            alpha=alpha,
            ll=b_res["ll"],
            obj=b_res["obj"],
            grad_beta_inf=b_res["grad_inf"],
            grad_theta=np.nan,
            outer_iterations=1,
            inner_iterations=b_res["iterations"],
            alpha_iterations=0,
            backtracks=b_res["backtracks"],
            alpha_backtracks=0,
            ridge_events=b_res["ridge_events"],
            brent_fallbacks=0,
            cond_est=b_res["cond_est"],
            converged=b_res["converged"],
            reason=b_res["reason"],
            kernel=kernel,
            l2_mean=float(l2_mean),
            seconds=time.perf_counter() - t0,
            trace=trace,
        )

    # Warm-start beta via quick Poisson fit (alpha = 0)
    pois_res = _solve_beta_fixed_alpha(
        X, y, beta, 0.0, kernel=kernel, l2_mean=l2_mean, pen_mask=pen_mask,
        group_ids=group_ids, n_groups=n_groups, add_intercept=add_intercept,
        tol_grad=max(tol_grad * 100.0, 1e-6), tol_param=1e-6, tol_ll=1e-8,
        maxiter=min(25, max_inner), outer_iter=0, trace_list=trace,
    )
    beta = pois_res["beta"]
    mu = pois_res["mu"]
    total_inner_iters += pois_res["iterations"]
    total_beta_bt += pois_res["backtracks"]
    total_ridge_events += pois_res["ridge_events"]

    alpha = 0.1
    theta = None
    prev_obj = -np.inf
    converged = False
    reason = "outer_limit"
    scale_y = max(1.0, float(np.sum(y)))
    grad_theta = np.nan
    cond_est = pois_res["cond_est"]
    outer = 0

    for outer in range(1, max_outer + 1):
        beta_prev = beta.copy()
        alpha_prev = alpha
        theta_prev = theta if theta is not None else np.nan

        # Step 1: Optimize alpha = exp(theta) given current mu
        a_res = solve_alpha_profile(y, mu, theta_init=theta, tol=1e-10)
        alpha = a_res["alpha"]
        theta = a_res["theta"] if np.isfinite(a_res["theta"]) else None
        grad_theta = a_res["grad_theta"]
        total_alpha_iters += a_res["iterations"]
        total_alpha_bt += a_res["backtracks"]
        if a_res["used_brent"]:
            brent_fallbacks += 1

        # Step 2: Optimize beta given current alpha
        b_res = _solve_beta_fixed_alpha(
            X, y, beta, alpha, kernel=kernel, l2_mean=l2_mean, pen_mask=pen_mask,
            group_ids=group_ids, n_groups=n_groups, add_intercept=add_intercept,
            tol_grad=tol_grad, tol_param=tol_param, tol_ll=tol_ll,
            maxiter=max_inner, outer_iter=outer, trace_list=trace,
        )
        beta = b_res["beta"]
        mu = b_res["mu"]
        obj = b_res["obj"]
        ll = b_res["ll"]
        cond_est = b_res["cond_est"]
        total_inner_iters += b_res["iterations"]
        total_beta_bt += b_res["backtracks"]
        total_ridge_events += b_res["ridge_events"]

        # Re-evaluate theta gradient at updated mu for joint optimality check
        if alpha > ALPHA_POISSON_TOL:
            _, grad_theta, _ = nb2_theta_terms(y, mu, float(np.log(alpha)))
        else:
            grad_theta = 0.0

        d_beta = float(np.max(np.abs(beta - beta_prev))) / (1.0 + float(np.max(np.abs(beta))))
        if alpha > ALPHA_POISSON_TOL and alpha_prev > ALPHA_POISSON_TOL and np.isfinite(theta_prev):
            d_theta = abs(float(np.log(alpha)) - theta_prev) / (1.0 + abs(float(np.log(alpha))))
        else:
            d_theta = abs(alpha - alpha_prev)
        d_obj = abs(obj - prev_obj) / (1.0 + abs(obj)) if np.isfinite(prev_obj) else np.inf
        prev_obj = obj

        g_beta_ok = b_res["grad_inf"] <= max(tol_grad * scale_y, 1e-6)
        g_theta_ok = abs(grad_theta) <= max(1e-6 * max(1.0, abs(ll)), 1e-5)
        param_ok = (d_beta <= 1e-8) and (d_theta <= 1e-8) and (d_obj <= 1e-10)

        if param_ok and g_beta_ok and g_theta_ok:
            converged = True
            reason = "ok"
            break

    # Compute final observed information SEs if small/moderate dense problem (no group_ids)
    se_beta = None
    se_alpha = None
    if group_ids is None and total_dim <= 200:
        final_terms = nb2_beta_terms(
            X, y, beta, alpha, l2_mean=l2_mean, pen_mask=pen_mask,
            group_ids=None, n_groups=0, add_intercept=add_intercept, kernel="newton",
        )
        try:
            cov_b = sp_linalg.inv(final_terms["H_obs"])
            diag_b = np.diag(cov_b)
            if np.all(diag_b > 0):
                se_beta = np.sqrt(diag_b)
        except sp_linalg.LinAlgError:
            pass
        if alpha > ALPHA_POISSON_TOL:
            _, _, d2_th = nb2_theta_terms(y, mu, float(np.log(alpha)))
            if d2_th < -1e-12:
                se_theta = float(np.sqrt(-1.0 / d2_th))
                se_alpha = alpha * se_theta

    return dict(
        beta=beta,
        alpha=float(alpha),
        ll=float(ll),
        obj=float(obj),
        grad_beta_inf=float(b_res["grad_inf"]),
        grad_theta=float(grad_theta),
        outer_iterations=int(outer),
        inner_iterations=int(total_inner_iters),
        alpha_iterations=int(total_alpha_iters),
        backtracks=int(total_beta_bt),
        alpha_backtracks=int(total_alpha_bt),
        ridge_events=int(total_ridge_events),
        brent_fallbacks=int(brent_fallbacks),
        cond_est=float(cond_est),
        converged=bool(converged),
        reason=reason,
        kernel=kernel,
        l2_mean=float(l2_mean),
        se_beta=se_beta,
        se_alpha=se_alpha,
        seconds=time.perf_counter() - t0,
        trace=trace,
    )


def nb2_predict(
    X: np.ndarray,
    beta: np.ndarray,
    group_ids: np.ndarray | None = None,
    n_groups: int = 0,
    add_intercept: bool = False,
) -> np.ndarray:
    eta = _linear_predictor(np.asarray(X, dtype=np.float64), np.asarray(beta, dtype=np.float64), group_ids, n_groups, add_intercept)
    return np.exp(np.clip(eta, -50.0, 50.0))


def simulate_nb2_dataset(
    n: int = 5000,
    p: int = 6,
    alpha_true: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Generate synthetic NB2 count data via Gamma-Poisson mixture with known (beta_true, alpha_true)."""
    rng = np.random.default_rng(seed)
    X_cov = rng.normal(0.0, 1.0, size=(n, p - 1))
    X = np.column_stack([np.ones(n, dtype=np.float64), X_cov])
    beta_true = np.array([0.30, 0.55, -0.40, 0.25, -0.30, 0.15][:p], dtype=np.float64)
    if len(beta_true) < p:
        extra = rng.uniform(-0.3, 0.3, size=p - len(beta_true))
        beta_true = np.concatenate([beta_true, extra])
    mu = np.exp(X @ beta_true)
    if alpha_true <= ALPHA_POISSON_TOL:
        y = rng.poisson(mu).astype(np.float64)
    else:
        r = 1.0 / alpha_true
        # Gamma(shape=r, scale=mu/r) has mean mu and variance mu^2 / r = alpha * mu^2
        lam = rng.gamma(shape=r, scale=mu / r)
        y = rng.poisson(lam).astype(np.float64)
    return X, y, beta_true, float(alpha_true)


def fit_statsmodels_nb2(X: np.ndarray, y: np.ndarray) -> dict:
    """Reference fit using statsmodels.discrete.discrete_model.NegativeBinomial (loglink NB2)."""
    import statsmodels.api as sm
    from statsmodels.discrete.discrete_model import NegativeBinomial

    t0 = time.perf_counter()
    model = NegativeBinomial(np.asarray(y, dtype=np.float64), np.asarray(X, dtype=np.float64), loglike_method="nb2")
    res = model.fit(method="bfgs", maxiter=500, disp=False)
    # Polish with Newton if needed for maximum float64 precision
    try:
        res_n = model.fit(start_params=res.params, method="newton", maxiter=100, tol=1e-12, disp=False)
        if np.isfinite(res_n.llf) and res_n.llf >= res.llf - 1e-10:
            res = res_n
    except Exception:
        pass
    sec = time.perf_counter() - t0
    params = np.asarray(res.params, dtype=np.float64)
    return dict(
        beta=params[:-1],
        alpha=float(params[-1]),
        ll=float(res.llf),
        converged=bool(res.mle_retvals.get("converged", True)),
        iterations=int(res.mle_retvals.get("iterations", -1)),
        seconds=sec,
    )
