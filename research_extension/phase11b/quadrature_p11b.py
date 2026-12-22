"""Phase 11B Step 2: Beta-NB2 marginal likelihood numerical quadrature benchmark & core kernels.

Target integral (float64 + logsumexp):
    P(Y_obs = k) = int_0^1 P_NB2(k; u * mu, alpha) * f_Beta(u; a, b) du
    where a = ((1 - rho) / rho) * p, b = ((1 - rho) / rho) * (1 - p).

Compares:
  1. Adaptive Quadrature (scipy.integrate.quad, high-precision reference)
  2. Gauss-Jacobi Quadrature: u = (1+x)/2, roots_jacobi(n, alpha=b-1, beta=a-1)
     with finiteness/underflow check + local fallback, AND Golub-Welsch tridiagonal verification
  3. Gauss-Legendre Quadrature (global [0,1] vs local [p-6*sigma, p+6*sigma])
  4. Moment Matching (B5): alpha_eff = alpha + (1 + alpha) * rho * (1 - p) / p

Exports reusable vectorized Beta-NB2 likelihood/gradient/Hessian functions for B6.
"""
from __future__ import annotations

import time
import warnings
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
from scipy.special import betaln, gammaln, logsumexp, roots_jacobi, roots_legendre, xlogy

from common_p11b import O, save_csv


def beta_ab(p: float | np.ndarray, rho: float | np.ndarray):
    m = (1.0 - rho) / rho
    return m * p, m * (1.0 - p)


def alpha_eff_moment_matching(alpha: float | np.ndarray, p: float | np.ndarray, rho: float | np.ndarray):
    """Exact variance-matching effective dispersion alpha_eff(p, rho)."""
    return alpha + (1.0 + alpha) * rho * (1.0 - p) / p


def nb2_logpmf_scalar_or_vec(k: np.ndarray, mu: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Exact float64 NB2 log PMF supporting broadcasting across quadrature nodes."""
    mu_safe = np.maximum(mu, 1e-300)
    log_kf = gammaln(k + 1.0)
    pois = alpha <= 1e-12
    a_safe = np.where(pois, 1.0, alpha)
    r = 1.0 / a_safe
    am = a_safe * mu_safe
    log_1_am = np.where(am > 1e8, np.log(am) + np.log1p(1.0 / np.maximum(am, 1.0)), np.log1p(am))
    ll_nb = gammaln(k + r) - gammaln(r) - log_kf + xlogy(k, am) - (k + r) * log_1_am
    ll_p = xlogy(k, mu_safe) - mu_safe - log_kf
    return np.where(pois, ll_p, ll_nb)


def log_beta_pdf(u: np.ndarray, a: float, b: float) -> np.ndarray:
    u_c = np.clip(u, 1e-300, 1.0 - 1e-16)
    return (a - 1.0) * np.log(u_c) + (b - 1.0) * np.log1p(-u_c) - betaln(a, b)


# ---- 1. Adaptive Quadrature Reference (Logit-Transformed, Singularity-Free) ----
def beta_nb2_logpmf_adaptive(k: int, mu: float, alpha: float, p: float, rho: float) -> float:
    """High-precision adaptive quadrature reference in float64 using logit change of variable.

    With u = sigmoid(z), du = u*(1-u) dz, so f_Beta(u; a, b) du = exp(a*log(u) + b*log(1-u) - betaln(a,b)) dz.
    Because a > 0 and b > 0, the integrand is C^inf smooth with exponential decay at +-inf and ZERO
    endpoint singularities even when a < 1 or b < 1.
    """
    if p >= 1.0 - 1e-12 or rho <= 1e-12:
        return float(nb2_logpmf_scalar_or_vec(np.array(k, float), np.array(p * mu), np.array(alpha)))
    a, b = beta_ab(p, rho)
    lbeta = float(betaln(a, b))

    def log_integrand_z(z: np.ndarray | float) -> np.ndarray | float:
        # log(sigmoid(z)) = -logaddexp(0, -z), log(1 - sigmoid(z)) = -logaddexp(0, z)
        log_u = -np.logaddexp(0.0, -z)
        log_1mu = -np.logaddexp(0.0, z)
        u = np.exp(log_u)
        return nb2_logpmf_scalar_or_vec(float(k), u * mu, float(alpha)) + a * log_u + b * log_1mu - lbeta

    z0 = float(np.log(p / (1.0 - p)))
    # Width in z-space scales ~ 1 / sqrt(min(a, b)), tail decay is exp(-a|z|) at -inf and exp(-b z) at +inf
    z_scale = max(1.0 / np.sqrt(min(a, b)), 0.05)
    z_lo = min(z0 - 25.0 * z_scale, -50.0 / min(a, 1.0))
    z_hi = max(z0 + 25.0 * z_scale, 50.0 / min(b, 1.0))
    z_grid = np.unique(
        np.concatenate(
            [
                np.linspace(z_lo, z_hi, 1025),
                np.linspace(z0 - 8.0 * z_scale, z0 + 8.0 * z_scale, 513),
            ]
        )
    )
    lv_grid = log_integrand_z(z_grid)
    c_shift = float(np.max(lv_grid))
    peak_z = float(z_grid[int(np.argmax(lv_grid))])
    # Bracket where log integrand is within 40 of peak (exp(-40) ~ 4e-18)
    active = z_grid[lv_grid > c_shift - 45.0]
    a_int = float(max(z_lo, active[0] - 2.0 * z_scale)) if len(active) else z_lo
    b_int = float(min(z_hi, active[-1] + 2.0 * z_scale)) if len(active) else z_hi

    def integrand_z(z: float) -> float:
        lv = float(log_integrand_z(z)) - c_shift
        if lv < -740.0:
            return 0.0
        return float(np.exp(lv))

    pts = sorted({x for x in [peak_z - z_scale, peak_z, peak_z + z_scale, z0] if a_int < x < b_int})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        val, _err = quad(integrand_z, a_int, b_int, points=pts, epsabs=1e-14, epsrel=1e-13, limit=400)
    return float(c_shift + np.log(max(val, 1e-300)))


# ---- 2. Gauss-Jacobi Nodes & Weights (SciPy + Overflow Detection + Golub-Welsch) ----
def gauss_jacobi_beta_nodes_weights(
    a: float,
    b: float,
    n: int,
    method: str = "scipy_with_fallback",
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return (u_nodes in (0,1), log_weights summing to 1 in prob space, used_fallback).

    Strict mapping for u = (1 + x) / 2:
      int_0^1 u^{a-1} (1-u)^{b-1} g(u) du = 2^{-(a+b-1)} int_{-1}^1 (1-x)^{b-1} (1+x)^{a-1} g((1+x)/2) dx
      => scipy.special.roots_jacobi(n, alpha=b - 1, beta=a - 1).
    """
    if method == "golub_welsch":
        # Exact symmetric tridiagonal Jacobi matrix for Beta(a, b) on [0, 1]
        # Never overflows or underflows for any a, b > 0!
        k = np.arange(n, dtype=np.float64)
        ab = a + b
        # Recurrence for monic Jacobi on [0, 1]:
        # diag[k] = E[U] shifted, offdiag[k] = sqrt(beta_{k+1})
        # Using standard Jacobi (alpha_j = b-1, beta_j = a-1) on [-1, 1], then u = (1+x)/2:
        aj = b - 1.0
        bj = a - 1.0
        apb = aj + bj  # a + b - 2
        # Diagonal on [-1, 1]: (bj^2 - aj^2) / ((2k + apb)(2k + apb + 2))
        d = np.empty(n, dtype=np.float64)
        d[0] = (bj - aj) / (apb + 2.0)
        if n > 1:
            kk = k[1:]
            denom = (2.0 * kk + apb) * (2.0 * kk + apb + 2.0)
            d[1:] = (bj * bj - aj * aj) / denom
        # Off-diagonal on [-1, 1]:
        kk = np.arange(1, n, dtype=np.float64)
        num = 4.0 * kk * (kk + aj) * (kk + bj) * (kk + apb)
        den = (2.0 * kk + apb) ** 2 * ((2.0 * kk + apb) ** 2 - 1.0)
        # Note: for k=1 and apb=0 (a=b=1, Legendre), 4*1*1*1*0 / (4 * 3) has 0/0 if naive; handle special case!
        if abs(apb) < 1e-12:
            # Uniform Beta(1,1) -> Legendre on [-1, 1]
            e = kk / np.sqrt(4.0 * kk * kk - 1.0)
        elif abs(apb + 1.0) < 1e-12:
            # a + b = 1
            e = np.sqrt(np.maximum(num / np.maximum(den, 1e-300), 0.0))
            if n > 1:
                e[0] = np.sqrt(a * b)
        else:
            e = np.sqrt(np.maximum(num / den, 0.0))
        evals, evecs = eigh_tridiagonal(d, e)
        u = np.clip(0.5 * (1.0 + evals), 1e-15, 1.0 - 1e-15)
        w = evecs[0, :] ** 2
        w = np.maximum(w, 1e-300)
        w /= w.sum()
        return u, np.log(w), False

    # SciPy roots_jacobi(n, alpha=b-1, beta=a-1) with overflow/underflow detection
    used_fallback = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x, w = roots_jacobi(n, b - 1.0, a - 1.0)
        w_sum = float(np.sum(w))
        if (
            np.all(np.isfinite(x))
            and np.all(np.isfinite(w))
            and np.all(w > 0.0)
            and np.isfinite(w_sum)
            and w_sum > 0.0
        ):
            u = np.clip(0.5 * (1.0 + x), 1e-15, 1.0 - 1e-15)
            w_norm = w / w_sum
            if np.all(np.isfinite(w_norm)) and abs(w_norm.sum() - 1.0) < 1e-10:
                return u, np.log(np.maximum(w_norm, 1e-300)), False
        used_fallback = True
    except Exception:
        used_fallback = True

    # Fallback: local Gauss-Legendre on [p - 8*sigma, p + 8*sigma] clipped to [0, 1]
    u, log_w = gauss_legendre_beta_nodes_weights(a, b, n, local=True, n_sigma=8.0)
    return u, log_w, used_fallback


# ---- 3. Gauss-Legendre Global vs Local ----
_LEGENDRE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    if n not in _LEGENDRE_CACHE:
        _LEGENDRE_CACHE[n] = roots_legendre(n)
    return _LEGENDRE_CACHE[n]


def gauss_legendre_beta_nodes_weights(
    a: float,
    b: float,
    n: int,
    local: bool = False,
    n_sigma: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    x, w = _get_legendre(n)
    if local:
        p = a / (a + b)
        sigma = float(np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0))))
        lo = max(0.0, p - n_sigma * sigma)
        hi = min(1.0, p + n_sigma * sigma)
    else:
        lo, hi = 0.0, 1.0
    half = 0.5 * (hi - lo)
    u = lo + half * (x + 1.0)
    log_w = np.log(half * w) + log_beta_pdf(u, a, b)
    # Note: do NOT renormalize global/local weights blindly so benchmark detects missing tail mass!
    return u, log_w


def beta_nb2_logpmf_quad(
    k: int | np.ndarray,
    mu: float | np.ndarray,
    alpha: float | np.ndarray,
    u: np.ndarray,
    log_w: np.ndarray,
) -> np.ndarray:
    """Evaluate log P(Y_obs = k) = logsumexp_m(log_w_m + log P_NB2(k; u_m * mu, alpha))."""
    k_arr = np.asarray(k, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    a_arr = np.asarray(alpha, dtype=np.float64)
    # u, log_w have shape (M,) or (N, M)
    if u.ndim == 1:
        ll = nb2_logpmf_scalar_or_vec(k_arr[..., None], mu_arr[..., None] * u, a_arr[..., None])
        return logsumexp(ll + log_w, axis=-1)
    ll = nb2_logpmf_scalar_or_vec(k_arr[:, None], mu_arr[:, None] * u, a_arr[:, None])
    return logsumexp(ll + log_w, axis=1)


# ---- Fast Vectorized Precomputation & Derivatives for B6 (XGBoost & PyTorch) ----
def precompute_beta_quadrature_table(
    p_arr: np.ndarray,
    rho: float,
    n_quad: int = 32,
    p_round: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute (u_nodes, log_weights) of shape (N, n_quad) using deduplicated p values.

    Uses exact Golub-Welsch Gauss-Jacobi (identical to roots_jacobi where finite, zero overflow).
    For p >= 1 - 1e-12 or rho <= 1e-12, sets u = p and single mass weight (caller handles mature fast path).
    """
    p_arr = np.asarray(p_arr, dtype=np.float64)
    p_key = np.round(p_arr, p_round)
    uniq_p, inv = np.unique(p_key, return_inverse=True)
    u_tab = np.empty((len(uniq_p), n_quad), dtype=np.float64)
    lw_tab = np.empty((len(uniq_p), n_quad), dtype=np.float64)
    for i, pv in enumerate(uniq_p):
        if pv >= 1.0 - 1e-9 or rho <= 1e-10:
            u_tab[i, :] = min(float(pv), 1.0)
            lw_tab[i, :] = -np.log(n_quad)
        else:
            a, b = beta_ab(float(pv), rho)
            u_i, lw_i, _ = gauss_jacobi_beta_nodes_weights(a, b, n_quad, method="golub_welsch")
            u_tab[i] = u_i
            lw_tab[i] = lw_i
    return u_tab[inv], lw_tab[inv]


def beta_nb2_loss_grad_hess_wrt_f(
    y: np.ndarray,
    f: np.ndarray,
    alpha: np.ndarray | float,
    u_nodes: np.ndarray,
    log_w: np.ndarray,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Beta-NB2 NLL, 1st derivative dL/df, and exact observed 2nd derivative d^2L/df^2.

    f = log(mu), so mu_m = u_m * exp(f).
    Exact identities:
      q_m = softmax_m(log_w_m + ll_m)
      g_m = (mu_m - y) / (1 + alpha * mu_m)
      h_m = mu_m * (1 + alpha * y) / (1 + alpha * mu_m)^2
      g = sum_m q_m g_m
      h_obs = sum_m q_m h_m - Var_q(g_m)
    """
    y = np.asarray(y, dtype=np.float64)
    f = np.clip(np.asarray(f, dtype=np.float64), -20.0, 20.0)
    n = len(y)
    a_arr = np.full(n, float(alpha), dtype=np.float64) if np.ndim(alpha) == 0 else np.asarray(alpha, dtype=np.float64)

    nll = np.empty(n, dtype=np.float64)
    grad = np.empty(n, dtype=np.float64)
    hess = np.empty(n, dtype=np.float64)

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        yc = y[s:e, None]
        fc = f[s:e, None]
        ac = a_arr[s:e, None]
        uc = u_nodes[s:e]
        lwc = log_w[s:e]

        mu_m = np.exp(fc) * uc
        ll_m = nb2_logpmf_scalar_or_vec(yc, mu_m, ac) + lwc
        lse = logsumexp(ll_m, axis=1, keepdims=True)
        q_m = np.exp(ll_m - lse)

        denom = 1.0 + ac * mu_m
        g_m = (mu_m - yc) / denom
        h_m = mu_m * (1.0 + ac * yc) / (denom * denom)

        g = np.sum(q_m * g_m, axis=1)
        h_complete = np.sum(q_m * h_m, axis=1)
        var_g = np.sum(q_m * (g_m - g[:, None]) ** 2, axis=1)

        nll[s:e] = -lse[:, 0]
        grad[s:e] = g
        hess[s:e] = h_complete - var_g

    return nll, grad, hess


# ---- Benchmark Runner ----
def run_quadrature_benchmark() -> pd.DataFrame:
    t0 = time.perf_counter()
    p_vals = [0.1, 0.5, 0.8, 0.95]
    rho_vals = [0.002, 0.01, 0.05, 0.15]
    mu_alpha_pairs = [(0.5, 0.5), (2.0, 0.2), (10.0, 0.5)]
    k_vals = [0, 2, 20]
    orders = [16, 32, 64, 128]

    # Step A: Compute Adaptive Quadrature reference across all 144 regimes
    regimes = []
    for p in p_vals:
        for rho in rho_vals:
            a, b = beta_ab(p, rho)
            for mu, alpha in mu_alpha_pairs:
                for k in k_vals:
                    ref_ll = beta_nb2_logpmf_adaptive(k, mu, alpha, p, rho)
                    regimes.append(dict(p=p, rho=rho, a=a, b=b, mu=mu, alpha=alpha, k=k, ref_ll=ref_ll))
    reg_df = pd.DataFrame(regimes)

    # Step B: Evaluate all quadrature methods & orders + Moment Matching
    bench_rows = []
    # Check Jensen inequality & PMF normalization on a representative subset of (p, rho, mu, alpha)
    pmf_k = np.arange(0, 121, dtype=np.float64)

    # Pre-test batch speed on 10,000 samples (p=0.8, rho=0.05, mu=2.0, alpha=0.5, k=2)
    rng = np.random.default_rng(42)
    y_batch = rng.integers(0, 10, size=10000).astype(np.float64)
    mu_batch = rng.uniform(0.2, 5.0, size=10000)
    a_batch = np.full(10000, 0.3)

    methods = [
        "gauss_jacobi_scipy",
        "gauss_jacobi_gw",
        "gauss_legendre_global",
        "gauss_legendre_local_6s",
    ]
    for mname in methods:
        for n_ord in orders:
            abs_errs = []
            rel_errs = []
            pmf_norm_errs = []
            fallback_count = 0
            tail_abs_errs = []
            zero_abs_errs = []

            # Cache nodes per (p, rho)
            node_cache = {}
            for p in p_vals:
                for rho in rho_vals:
                    a, b = beta_ab(p, rho)
                    if mname == "gauss_jacobi_scipy":
                        u, lw, fb = gauss_jacobi_beta_nodes_weights(a, b, n_ord, method="scipy_with_fallback")
                        if fb:
                            fallback_count += 1
                    elif mname == "gauss_jacobi_gw":
                        u, lw, _ = gauss_jacobi_beta_nodes_weights(a, b, n_ord, method="golub_welsch")
                    elif mname == "gauss_legendre_global":
                        u, lw = gauss_legendre_beta_nodes_weights(a, b, n_ord, local=False)
                    else:
                        u, lw = gauss_legendre_beta_nodes_weights(a, b, n_ord, local=True, n_sigma=6.0)
                    node_cache[(p, rho)] = (u, lw)

            for r in regimes:
                u, lw = node_cache[(r["p"], r["rho"])]
                ll = float(beta_nb2_logpmf_quad(r["k"], r["mu"], r["alpha"], u, lw))
                ae = abs(ll - r["ref_ll"])
                re = ae / max(abs(r["ref_ll"]), 1e-12)
                abs_errs.append(ae)
                rel_errs.append(re)
                if r["k"] == 20:
                    tail_abs_errs.append(ae)
                if r["k"] == 0:
                    zero_abs_errs.append(ae)

            # PMF normalization check across all (p, rho) with (mu=2.0, alpha=0.2)
            for p in p_vals:
                for rho in rho_vals:
                    u, lw = node_cache[(p, rho)]
                    log_pmf = beta_nb2_logpmf_quad(pmf_k, np.full_like(pmf_k, 2.0), np.full_like(pmf_k, 0.2), u, lw)
                    pmf_sum = float(np.sum(np.exp(log_pmf)))
                    pmf_norm_errs.append(abs(pmf_sum - 1.0))

            # Batch timing (10,000 samples, precomputed nodes for single p=0.8, rho=0.05)
            u_b, lw_b = node_cache[(0.8, 0.05)]
            t_start = time.perf_counter()
            _ = beta_nb2_logpmf_quad(y_batch, mu_batch, a_batch, u_b, lw_b)
            batch_ms = 1000.0 * (time.perf_counter() - t_start)

            bench_rows.append(
                dict(
                    method=mname,
                    order=n_ord,
                    n_regimes=len(regimes),
                    max_abs_ll_err=float(np.max(abs_errs)),
                    median_abs_ll_err=float(np.median(abs_errs)),
                    max_rel_ll_err=float(np.max(rel_errs)),
                    max_zero_ll_err=float(np.max(zero_abs_errs)),
                    max_tail_k20_ll_err=float(np.max(tail_abs_errs)),
                    max_pmf_norm_err=float(np.max(pmf_norm_errs)),
                    fallback_pairs=fallback_count,
                    batch_10k_ms=batch_ms,
                )
            )

    # Adaptive quadrature timing (100 samples scaled to 10,000)
    t_start = time.perf_counter()
    for i in range(100):
        _ = beta_nb2_logpmf_adaptive(int(y_batch[i]), float(mu_batch[i]), 0.3, 0.8, 0.05)
    adapt_10k_ms = 100.0 * 1000.0 * (time.perf_counter() - t_start)
    bench_rows.append(
        dict(
            method="adaptive_quad_ref",
            order=0,
            n_regimes=len(regimes),
            max_abs_ll_err=0.0,
            median_abs_ll_err=0.0,
            max_rel_ll_err=0.0,
            max_zero_ll_err=0.0,
            max_tail_k20_ll_err=0.0,
            max_pmf_norm_err=0.0,
            fallback_pairs=0,
            batch_10k_ms=adapt_10k_ms,
        )
    )

    # Moment Matching (B5) evaluation
    mm_abs_errs = []
    mm_rel_errs = []
    mm_zero_errs = []
    mm_tail_errs = []
    jensen_rows = []

    t_start = time.perf_counter()
    a_eff_b = alpha_eff_moment_matching(a_batch, 0.8, 0.05)
    _ = nb2_logpmf_scalar_or_vec(y_batch, 0.8 * mu_batch, a_eff_b)
    mm_10k_ms = 1000.0 * (time.perf_counter() - t_start)

    for r in regimes:
        a_eff = float(alpha_eff_moment_matching(r["alpha"], r["p"], r["rho"]))
        ll_mm = float(nb2_logpmf_scalar_or_vec(float(r["k"]), r["p"] * r["mu"], a_eff))
        ae = abs(ll_mm - r["ref_ll"])
        re = ae / max(abs(r["ref_ll"]), 1e-12)
        mm_abs_errs.append(ae)
        mm_rel_errs.append(re)
        if r["k"] == 20:
            mm_tail_errs.append(ae)
        if r["k"] == 0:
            mm_zero_errs.append(ae)
            # Jensen check: E[P_NB2(0; U*mu, alpha)] >= P_NB2(0; p*mu, alpha)
            p0_exact = float(np.exp(r["ref_ll"]))
            p0_b4 = float(np.exp(nb2_logpmf_scalar_or_vec(0.0, r["p"] * r["mu"], r["alpha"])))
            p0_mm = float(np.exp(ll_mm))
            assert p0_exact >= p0_b4 - 1e-12, f"Jensen violated: {p0_exact} < {p0_b4}"
            jensen_rows.append(
                dict(
                    p=r["p"],
                    rho=r["rho"],
                    mu=r["mu"],
                    alpha=r["alpha"],
                    alpha_eff=a_eff,
                    p0_exact_beta_nb2=p0_exact,
                    p0_b4_binomial_thin=p0_b4,
                    p0_b5_moment_match=p0_mm,
                    jensen_gap_exact_minus_b4=p0_exact - p0_b4,
                    mm_minus_exact_p0=p0_mm - p0_exact,
                    jensen_holds=bool(p0_exact >= p0_b4 - 1e-12),
                )
            )

    bench_rows.append(
        dict(
            method="moment_matching_b5",
            order=1,
            n_regimes=len(regimes),
            max_abs_ll_err=float(np.max(mm_abs_errs)),
            median_abs_ll_err=float(np.median(mm_abs_errs)),
            max_rel_ll_err=float(np.max(mm_rel_errs)),
            max_zero_ll_err=float(np.max(mm_zero_errs)),
            max_tail_k20_ll_err=float(np.max(mm_tail_errs)),
            max_pmf_norm_err=0.0,
            fallback_pairs=0,
            batch_10k_ms=mm_10k_ms,
        )
    )

    bench_df = pd.DataFrame(bench_rows)
    save_csv(bench_df, "quadrature_benchmark")
    pd.DataFrame(jensen_rows).to_csv(O / "cache" / "quadrature_pmf_jensen.csv", index=False)
    # Also save per-regime breakdown for Moment Matching vs Exact (for report/plots)
    mm_detail = []
    for r in regimes:
        a_eff = float(alpha_eff_moment_matching(r["alpha"], r["p"], r["rho"]))
        ll_mm = float(nb2_logpmf_scalar_or_vec(float(r["k"]), r["p"] * r["mu"], a_eff))
        mm_detail.append({**r, "alpha_eff": a_eff, "mm_ll": ll_mm, "mm_abs_err": abs(ll_mm - r["ref_ll"])})
    pd.DataFrame(mm_detail).to_csv(O / "cache" / "quadrature_regime_detail.csv", index=False)

    print("=== Quadrature Benchmark Summary ===")
    print(bench_df.to_string(index=False))
    print(f"\nAll {len(jensen_rows)} Jensen checks passed! Max (p0_exact - p0_b4) = {max(x['jensen_gap_exact_minus_b4'] for x in jensen_rows):.6f}")
    print(f"Done in {time.perf_counter() - t0:.2f}s")
    return bench_df


if __name__ == "__main__":
    run_quadrature_benchmark()
