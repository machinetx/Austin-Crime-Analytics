"""Phase 10A Task 2: Unified Discrete Probabilistic Forecasting Evaluation Suite (shared by Phase 10A & 10B).

Supports both Poisson (alpha = 0 or None) and NB2 (scalar or per-sample vector alpha_i >= 0)
strictly in float64, with optional PyTorch CUDA acceleration for the exact discrete CDF sweep.

Metrics:
  1. Mean Negative Log-Likelihood (Mean NLL, including exact ln(y!) constant)
  2. Exact Discrete Ranked Probability Score (Discrete RPS / CRPS) with adaptive truncation K
     satisfying 1 - F_i(K) < 1e-8 and K >= max(y_i + 20, 120)
  3. Central Prediction Interval Coverage & Mean Width at 50%, 80%, 90%, 95%
  4. Randomized Probability Integral Transform (PIT): 20-bin histogram, KS stat, mean & variance
     (with fixed seed=42 and multi-seed sensitivity check)
  5. Out-of-sample Zero Probability Calibration: exact sample-averaged P(Y_i = 0 | mu_i, alpha_i)
     overall and stratified by As-of historical intensity
  6. Paired Moving-Block Bootstrap reusing phase8a/indices.npz (block=13 primary, 4/26 sensitivity, 5,000 draws)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln, xlogy
from scipy.stats import kstest

from nb_solver import ALPHA_POISSON_TOL, nb2_loglik_elements

QUANTILE_LEVELS = (0.025, 0.05, 0.10, 0.25, 0.75, 0.90, 0.95, 0.975)
INTERVAL_SPECS = [
    ("50", 0.25, 0.75),
    ("80", 0.10, 0.90),
    ("90", 0.05, 0.95),
    ("95", 0.025, 0.975),
]
DEFAULT_INTENSITY_BINS = [0.0, 0.25, 0.5, 1.0, 2.0, np.inf]
DEFAULT_INTENSITY_LABELS = ["[0, 0.25)", "[0.25, 0.5)", "[0.5, 1.0)", "[1.0, 2.0)", "[2.0, +inf)"]


def _normalize_alpha(alpha: float | np.ndarray | None, n: int) -> np.ndarray:
    if alpha is None:
        return np.zeros(n, dtype=np.float64)
    if np.ndim(alpha) == 0:
        return np.full(n, float(alpha), dtype=np.float64)
    arr = np.asarray(alpha, dtype=np.float64)
    assert arr.shape == (n,), f"alpha shape {arr.shape} != ({n},)"
    assert np.all(np.isfinite(arr)) and np.all(arr >= 0.0)
    return arr


def zero_prob(mu: np.ndarray, alpha: float | np.ndarray | None = None) -> np.ndarray:
    """Exact per-sample P(Y_i = 0 | mu_i, alpha_i) in float64."""
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 1e-300)
    a = _normalize_alpha(alpha, len(mu))
    out = np.empty_like(mu, dtype=np.float64)
    pm = a <= ALPHA_POISSON_TOL
    if np.any(pm):
        out[pm] = np.exp(-mu[pm])
    nm = ~pm
    if np.any(nm):
        an = a[nm]
        mn = mu[nm]
        am = an * mn
        log_1_am = np.where(am > 1e8, np.log(am) + np.log1p(1.0 / np.maximum(am, 1.0)), np.log1p(am))
        out[nm] = np.exp(-log_1_am / an)
    return out


def discrete_cdf_sweep(
    y: np.ndarray,
    mu: np.ndarray,
    alpha: float | np.ndarray | None = None,
    tail_tol: float = 1e-8,
    min_k_floor: int = 120,
    y_margin: int = 20,
    max_k_cap: int = 10000,
    use_cuda: bool = True,
) -> dict:
    """Exact float64 single-pass CDF sweep computing per-sample:
      - rps: Discrete Ranked Probability Score sum_{k=0}^{K_i} (F_i(k) - 1{y_i <= k})^2
      - p0: P(Y_i = 0)
      - F_y_minus_1: F_i(y_i - 1) (0 if y_i == 0)
      - p_y: P(Y_i = y_i)
      - quantiles: dict mapping tau in QUANTILE_LEVELS to integer array q_tau of shape (N,)
      - max_k_used: int, actual adaptive upper bound K reached
      - max_tail_prob: float, max_i (1 - F_i(K_i))
    """
    y_arr = np.asarray(y, dtype=np.int64)
    mu_arr = np.maximum(np.asarray(mu, dtype=np.float64), 1e-15)
    n = len(y_arr)
    a_arr = _normalize_alpha(alpha, n)

    # Check if any sample has p(0) underflowing float64 (only happens for huge mu > 680 under Poisson)
    log_p0 = np.where(
        a_arr <= ALPHA_POISSON_TOL,
        -mu_arr,
        -np.log1p(a_arr * mu_arr) / np.where(a_arr <= ALPHA_POISSON_TOL, 1.0, a_arr),
    )
    if np.any(log_p0 < -680.0):
        # Safe log-space fallback on CPU for extreme means
        return _discrete_cdf_sweep_logspace_cpu(y_arr, mu_arr, a_arr, tail_tol, min_k_floor, y_margin, max_k_cap)

    min_k = max(int(y_arr.max()) + y_margin, min_k_floor) if n > 0 else min_k_floor

    cuda_ok = False
    if use_cuda and n >= 4096:
        try:
            import torch
            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False

    if cuda_ok:
        return _discrete_cdf_sweep_cuda(y_arr, mu_arr, a_arr, log_p0, min_k, tail_tol, max_k_cap)
    return _discrete_cdf_sweep_numpy(y_arr, mu_arr, a_arr, log_p0, min_k, tail_tol, max_k_cap)


def _discrete_cdf_sweep_numpy(
    y: np.ndarray,
    mu: np.ndarray,
    a: np.ndarray,
    log_p0: np.ndarray,
    min_k: int,
    tail_tol: float,
    max_k_cap: int,
) -> dict:
    n = len(y)
    is_pois = a <= ALPHA_POISSON_TOL
    r = np.where(is_pois, 0.0, 1.0 / np.where(is_pois, 1.0, a))
    q_nb = np.where(is_pois, 0.0, (a * mu) / (1.0 + a * mu))

    p_k = np.exp(log_p0)
    p0 = p_k.copy()
    F = np.minimum(p_k, 1.0)

    F_ym1 = np.zeros(n, dtype=np.float64)
    p_y = np.zeros(n, dtype=np.float64)
    hit0 = y == 0
    p_y[hit0] = p_k[hit0]

    rps = (F - hit0.astype(np.float64)) ** 2

    q_out = {tau: np.full(n, -1, dtype=np.int64) for tau in QUANTILE_LEVELS}
    for tau in QUANTILE_LEVELS:
        q_out[tau][F >= tau] = 0

    # Active index tracking for tail beyond min_k
    active = np.arange(n, dtype=np.int64)
    p_act = p_k
    F_act = F
    y_act = y
    mu_act = mu
    is_pois_act = is_pois
    r_act = r
    q_nb_act = q_nb

    k = 0
    while k < max_k_cap:
        if k >= min_k:
            rem = (1.0 - F_act) >= tail_tol
            if not np.any(rem):
                break
            if not np.all(rem):
                active = active[rem]
                p_act = p_act[rem]
                F_act = F_act[rem]
                y_act = y_act[rem]
                mu_act = mu_act[rem]
                is_pois_act = is_pois_act[rem]
                r_act = r_act[rem]
                q_nb_act = q_nb_act[rem]

        k += 1
        # Recurrence: Poisson p(k) = p(k-1)*mu/k; NB2 p(k) = p(k-1)*(r+k-1)/k * q_nb
        mult = np.where(is_pois_act, mu_act / float(k), ((r_act + float(k - 1)) / float(k)) * q_nb_act)
        p_act = p_act * mult

        hit = y_act == k
        if np.any(hit):
            idx_h = active[hit]
            F_ym1[idx_h] = F_act[hit]
            p_y[idx_h] = p_act[hit]

        F_act = np.minimum(F_act + p_act, 1.0)
        ind = (y_act <= k).astype(np.float64)
        rps[active] += (F_act - ind) ** 2

        for tau in QUANTILE_LEVELS:
            unset = q_out[tau][active] < 0
            if np.any(unset):
                reach = unset & (F_act >= tau)
                if np.any(reach):
                    q_out[tau][active[reach]] = k

    max_tail = float(np.max(1.0 - F_act)) if len(F_act) > 0 else 0.0
    for tau in QUANTILE_LEVELS:
        q_out[tau][q_out[tau] < 0] = k

    return dict(
        rps=rps,
        p0=p0,
        F_y_minus_1=F_ym1,
        p_y=p_y,
        quantiles=q_out,
        max_k_used=int(k),
        max_tail_prob=max_tail,
    )


def _discrete_cdf_sweep_cuda(
    y: np.ndarray,
    mu: np.ndarray,
    a: np.ndarray,
    log_p0: np.ndarray,
    min_k: int,
    tail_tol: float,
    max_k_cap: int,
) -> dict:
    import torch

    dev = torch.device("cuda")
    n = len(y)
    y_t = torch.as_tensor(y, dtype=torch.int64, device=dev)
    mu_t = torch.as_tensor(mu, dtype=torch.float64, device=dev)
    a_t = torch.as_tensor(a, dtype=torch.float64, device=dev)
    log_p0_t = torch.as_tensor(log_p0, dtype=torch.float64, device=dev)

    is_pois = a_t <= ALPHA_POISSON_TOL
    safe_a = torch.where(is_pois, torch.ones_like(a_t), a_t)
    r_t = torch.where(is_pois, torch.zeros_like(a_t), 1.0 / safe_a)
    q_nb_t = torch.where(is_pois, torch.zeros_like(a_t), (a_t * mu_t) / (1.0 + a_t * mu_t))

    p_k = torch.exp(log_p0_t)
    p0_t = p_k.clone()
    F = torch.clamp(p_k, max=1.0)

    F_ym1 = torch.zeros(n, dtype=torch.float64, device=dev)
    p_y = torch.zeros(n, dtype=torch.float64, device=dev)
    hit0 = y_t == 0
    p_y = torch.where(hit0, p_k, p_y)

    rps = (F - hit0.to(torch.float64)).square()

    taus = torch.tensor(QUANTILE_LEVELS, dtype=torch.float64, device=dev)
    n_q = len(QUANTILE_LEVELS)
    q_mat = torch.full((n_q, n), -1, dtype=torch.int64, device=dev)
    q_mat = torch.where(F.unsqueeze(0) >= taus.unsqueeze(1), torch.zeros_like(q_mat), q_mat)

    active = torch.arange(n, dtype=torch.int64, device=dev)
    p_act = p_k
    F_act = F
    y_act = y_t
    mu_act = mu_t
    is_pois_act = is_pois
    r_act = r_t
    q_nb_act = q_nb_t

    k = 0
    while k < max_k_cap:
        if k >= min_k:
            rem = (1.0 - F_act) >= tail_tol
            if not bool(rem.any().item()):
                break
            if not bool(rem.all().item()):
                active = active[rem]
                p_act = p_act[rem]
                F_act = F_act[rem]
                y_act = y_act[rem]
                mu_act = mu_act[rem]
                is_pois_act = is_pois_act[rem]
                r_act = r_act[rem]
                q_nb_act = q_nb_act[rem]

        k += 1
        inv_k = 1.0 / float(k)
        mult = torch.where(is_pois_act, mu_act * inv_k, ((r_act + float(k - 1)) * inv_k) * q_nb_act)
        p_act = p_act * mult

        hit = y_act == k
        if bool(hit.any().item()):
            idx_h = active[hit]
            F_ym1[idx_h] = F_act[hit]
            p_y[idx_h] = p_act[hit]

        F_act = torch.clamp(F_act + p_act, max=1.0)
        ind = (y_act <= k).to(torch.float64)
        rps[active] += (F_act - ind).square()

        cur_q = q_mat[:, active]
        reach = (cur_q < 0) & (F_act.unsqueeze(0) >= taus.unsqueeze(1))
        if bool(reach.any().item()):
            cur_q = torch.where(reach, torch.full_like(cur_q, k), cur_q)
            q_mat[:, active] = cur_q

    max_tail = float((1.0 - F_act).max().item()) if F_act.numel() > 0 else 0.0
    q_mat = torch.where(q_mat < 0, torch.full_like(q_mat, k), q_mat)
    q_np = q_mat.cpu().numpy()

    return dict(
        rps=rps.cpu().numpy(),
        p0=p0_t.cpu().numpy(),
        F_y_minus_1=F_ym1.cpu().numpy(),
        p_y=p_y.cpu().numpy(),
        quantiles={tau: q_np[i] for i, tau in enumerate(QUANTILE_LEVELS)},
        max_k_used=int(k),
        max_tail_prob=max_tail,
    )


def _discrete_cdf_sweep_logspace_cpu(
    y: np.ndarray,
    mu: np.ndarray,
    a: np.ndarray,
    tail_tol: float,
    min_k_floor: int,
    y_margin: int,
    max_k_cap: int,
) -> dict:
    """Log-space fallback when mu is extremely large (> 680) so exp(-mu) underflows float64."""
    from scipy.stats import nbinom, poisson

    n = len(y)
    rps = np.zeros(n, dtype=np.float64)
    p0 = zero_prob(mu, a)
    F_ym1 = np.zeros(n, dtype=np.float64)
    p_y = np.zeros(n, dtype=np.float64)
    q_out = {tau: np.zeros(n, dtype=np.int64) for tau in QUANTILE_LEVELS}
    max_k_used = 0
    max_tail = 0.0

    for i in range(n):
        yi = int(y[i])
        mi = float(mu[i])
        ai = float(a[i])
        if ai <= ALPHA_POISSON_TOL:
            dist = poisson(mi)
        else:
            r = 1.0 / ai
            p = r / (r + mi)
            dist = nbinom(r, p)
        K = max(int(dist.ppf(1.0 - tail_tol)) + 5, yi + y_margin, min_k_floor)
        K = min(K, max_k_cap)
        ks = np.arange(K + 1)
        cdf = dist.cdf(ks)
        rps[i] = float(np.sum((cdf - (yi <= ks).astype(np.float64)) ** 2))
        F_ym1[i] = 0.0 if yi == 0 else float(dist.cdf(yi - 1))
        p_y[i] = float(dist.pmf(yi))
        for tau in QUANTILE_LEVELS:
            q_out[tau][i] = int(dist.ppf(tau))
        max_k_used = max(max_k_used, K)
        max_tail = max(max_tail, float(1.0 - cdf[-1]))

    return dict(
        rps=rps,
        p0=p0,
        F_y_minus_1=F_ym1,
        p_y=p_y,
        quantiles=q_out,
        max_k_used=int(max_k_used),
        max_tail_prob=max_tail,
    )


def compute_randomized_pit(
    F_y_minus_1: np.ndarray,
    p_y: np.ndarray,
    seed: int = 42,
    n_bins: int = 20,
) -> dict:
    """Randomized PIT for discrete count distributions: U_i = F_i(y_i - 1) + V_i * P_i(Y = y_i)."""
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.0, 1.0, size=len(p_y))
    u = np.clip(F_y_minus_1 + v * p_y, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts, _ = np.histogram(u, bins=edges)
    prop = counts / float(len(u))
    density = prop * float(n_bins)
    ks_res = kstest(u, "uniform")
    return dict(
        u=u,
        edges=edges,
        counts=counts,
        proportions=prop,
        density=density,
        pit_mean=float(np.mean(u)),
        pit_var=float(np.var(u)),
        ks_stat=float(ks_res.statistic),
        ks_pvalue=float(ks_res.pvalue),
        seed=int(seed),
    )


def evaluate_probabilistic_predictions(
    y: np.ndarray,
    mu: np.ndarray,
    alpha: float | np.ndarray | None = None,
    seed: int = 42,
    sensitivity_seeds: tuple[int, ...] = (42, 100, 2024, 7, 99),
    intensity: np.ndarray | None = None,
    use_cuda: bool = True,
) -> dict:
    """Compute complete discrete probabilistic + point evaluation for a single model.

    Returns dict with:
      - summary: flat dict of scalar metrics
      - per_sample: dict of 1D float64 arrays (nll, rps, p0, is_zero, cov50/80/90/95, width50/80/90/95, dev, se, ae, signed)
      - pit: Randomized PIT dict (seed=42)
      - pit_seed_sensitivity: list of dicts across sensitivity_seeds
      - zero_by_intensity: DataFrame if intensity is provided else None
    """
    y_arr = np.asarray(y, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    n = len(y_arr)
    a_arr = _normalize_alpha(alpha, n)

    # 1. Exact Mean NLL (including ln(y!) constant)
    nll_elem = -nb2_loglik_elements(y_arr, mu_arr, a_arr)

    # 2. Single-pass exact CDF sweep for RPS, quantiles, PIT components, P(Y=0)
    sweep = discrete_cdf_sweep(y_arr.astype(np.int64), mu_arr, a_arr, use_cuda=use_cuda)
    rps_elem = sweep["rps"]
    p0_elem = sweep["p0"]
    is_zero = (y_arr == 0.0).astype(np.float64)

    # 3. Prediction interval coverage & sharpness (mean width)
    cov_dict = {}
    width_dict = {}
    for label, q_lo, q_hi in INTERVAL_SPECS:
        lo = sweep["quantiles"][q_lo]
        hi = sweep["quantiles"][q_hi]
        cov_dict[label] = ((y_arr >= lo) & (y_arr <= hi)).astype(np.float64)
        width_dict[label] = (hi - lo).astype(np.float64)

    # 4. Randomized PIT + multi-seed sensitivity
    pit_main = compute_randomized_pit(sweep["F_y_minus_1"], sweep["p_y"], seed=seed, n_bins=20)
    pit_sens = []
    for s in sensitivity_seeds:
        ps = compute_randomized_pit(sweep["F_y_minus_1"], sweep["p_y"], seed=s, n_bins=20)
        pit_sens.append(
            dict(
                seed=int(s),
                pit_mean=ps["pit_mean"],
                pit_var=ps["pit_var"],
                ks_stat=ps["ks_stat"],
                ks_pvalue=ps["ks_pvalue"],
                max_bin_dev=float(np.max(np.abs(ps["density"] - 1.0))),
            )
        )

    # 5. Point metrics (identical convention to Phase 8A/9)
    err = mu_arr - y_arr
    ae = np.abs(err)
    se = err * err
    u_dev = np.maximum(mu_arr, 1e-6)
    dev_elem = 2.0 * (xlogy(y_arr, y_arr / u_dev) - y_arr + u_dev)

    actual_zero_rate = float(np.mean(is_zero))
    pred_zero_rate = float(np.mean(p0_elem))
    zero_gap = pred_zero_rate - actual_zero_rate

    summary = dict(
        n=int(n),
        mean_nll=float(np.mean(nll_elem)),
        discrete_rps=float(np.mean(rps_elem)),
        actual_zero_rate=actual_zero_rate,
        pred_zero_rate=pred_zero_rate,
        zero_gap=zero_gap,
        abs_zero_gap=abs(zero_gap),
        cov50=float(np.mean(cov_dict["50"])),
        width50=float(np.mean(width_dict["50"])),
        cov80=float(np.mean(cov_dict["80"])),
        width80=float(np.mean(width_dict["80"])),
        cov90=float(np.mean(cov_dict["90"])),
        width90=float(np.mean(width_dict["90"])),
        cov95=float(np.mean(cov_dict["95"])),
        width95=float(np.mean(width_dict["95"])),
        pit_mean=pit_main["pit_mean"],
        pit_var=pit_main["pit_var"],
        pit_ks=pit_main["ks_stat"],
        pit_ks_pvalue=pit_main["ks_pvalue"],
        pit_ks_seed_sd=float(np.std([r["ks_stat"] for r in pit_sens])),
        mae=float(np.mean(ae)),
        rmse=float(np.sqrt(np.mean(se))),
        poisson_deviance=float(np.mean(dev_elem)),
        bias=float(np.mean(err)),
        calibration_ratio=float(np.sum(y_arr) / np.sum(mu_arr)),
        alpha_mean=float(np.mean(a_arr)),
        alpha_min=float(np.min(a_arr)),
        alpha_max=float(np.max(a_arr)),
        max_k_used=int(sweep["max_k_used"]),
        max_tail_prob=float(sweep["max_tail_prob"]),
    )

    per_sample = dict(
        nll=nll_elem,
        rps=rps_elem,
        p0=p0_elem,
        is_zero=is_zero,
        cov50=cov_dict["50"],
        cov80=cov_dict["80"],
        cov90=cov_dict["90"],
        cov95=cov_dict["95"],
        width50=width_dict["50"],
        width80=width_dict["80"],
        width90=width_dict["90"],
        width95=width_dict["95"],
        ae=ae,
        se=se,
        dev=dev_elem,
        signed=err,
    )

    zero_strat = None
    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float64)
        bin_idx = pd.cut(inten, bins=DEFAULT_INTENSITY_BINS, labels=DEFAULT_INTENSITY_LABELS, right=False, include_lowest=True)
        rows = []
        for lbl in DEFAULT_INTENSITY_LABELS:
            m = np.asarray(bin_idx == lbl)
            if not np.any(m):
                continue
            az = float(np.mean(is_zero[m]))
            pz = float(np.mean(p0_elem[m]))
            rows.append(
                dict(
                    intensity_bin=lbl,
                    n=int(np.sum(m)),
                    share=float(np.mean(m)),
                    mean_y=float(np.mean(y_arr[m])),
                    mean_mu=float(np.mean(mu_arr[m])),
                    actual_zero_rate=az,
                    pred_zero_rate=pz,
                    zero_gap=pz - az,
                    mean_nll=float(np.mean(nll_elem[m])),
                    discrete_rps=float(np.mean(rps_elem[m])),
                    cov90=float(np.mean(cov_dict["90"][m])),
                )
            )
        zero_strat = pd.DataFrame(rows)

    return dict(
        summary=summary,
        per_sample=per_sample,
        pit=pit_main,
        pit_seed_sensitivity=pit_sens,
        zero_by_intensity=zero_strat,
    )


def weekly_aggregate_prob(week_start: np.ndarray, per_sample: dict, n_cbg: int = 603) -> pd.DataFrame:
    """Pre-aggregate per-sample probabilistic & point loss terms by week for vectorized block bootstrap."""
    df_tmp = pd.DataFrame({"week_start": week_start})
    for k in ["nll", "rps", "p0", "is_zero", "ae", "se", "dev", "signed", "cov50", "cov80", "cov90", "cov95"]:
        df_tmp[k] = per_sample[k]
    g = df_tmp.groupby("week_start", sort=True, as_index=False).agg(
        n=("nll", "size"),
        sum_nll=("nll", "sum"),
        sum_rps=("rps", "sum"),
        sum_p0=("p0", "sum"),
        sum_z=("is_zero", "sum"),
        sae=("ae", "sum"),
        sse=("se", "sum"),
        dev=("dev", "sum"),
        signed=("signed", "sum"),
        sum_cov50=("cov50", "sum"),
        sum_cov80=("cov80", "sum"),
        sum_cov90=("cov90", "sum"),
        sum_cov95=("cov95", "sum"),
    )
    if n_cbg is not None:
        assert (g["n"] == n_cbg).all(), "Expected fixed CBG count per week"
    return g


def _weekly_to_metrics(w: pd.DataFrame, idx: np.ndarray | None = None) -> dict:
    def tot(col: str) -> np.ndarray | float:
        a = w[col].to_numpy(dtype=np.float64)
        return a.sum() if idx is None else a[idx].sum(axis=-1)

    n = tot("n")
    zero_gap = (tot("sum_p0") - tot("sum_z")) / n
    return dict(
        mean_nll=tot("sum_nll") / n,
        discrete_rps=tot("sum_rps") / n,
        zero_gap=zero_gap,
        abs_zero_gap=np.abs(zero_gap),
        rmse=np.sqrt(tot("sse") / n),
        poisson_deviance=tot("dev") / n,
        mae=tot("sae") / n,
        bias=tot("signed") / n,
        cov90=tot("sum_cov90") / n,
    )


def paired_block_bootstrap(
    weekly_by_model: dict[str, pd.DataFrame],
    comparisons: list[tuple[str, str, str]],
    indices_npz_path,
    blocks: tuple[int, ...] = (13, 4, 26),
    metrics: tuple[str, ...] = (
        "mean_nll",
        "discrete_rps",
        "zero_gap",
        "abs_zero_gap",
        "rmse",
        "poisson_deviance",
        "mae",
        "bias",
        "cov90",
    ),
) -> pd.DataFrame:
    """Paired moving-block Bootstrap reusing phase8a/indices.npz (5,000 draws)."""
    indices_npz = np.load(indices_npz_path)
    sorted_w = {m: g.sort_values("week_start").reset_index(drop=True) for m, g in weekly_by_model.items()}
    # Verify aligned week_start across all models
    ref_weeks = None
    for m, g in sorted_w.items():
        if ref_weeks is None:
            ref_weeks = g["week_start"].to_numpy()
        else:
            assert np.array_equal(g["week_start"].to_numpy(), ref_weeks), f"Week alignment mismatch for {m}"

    rows = []
    pt_cache = {m: _weekly_to_metrics(g, idx=None) for m, g in sorted_w.items()}
    for blk in blocks:
        idx = indices_npz[str(blk)].astype(np.int64)
        boot_cache = {m: _weekly_to_metrics(g, idx=idx) for m, g in sorted_w.items()}
        for comp_name, ma, mb in comparisons:
            for met in metrics:
                d_draws = boot_cache[ma][met] - boot_cache[mb][met]
                lo, hi = np.quantile(d_draws, [0.025, 0.975])
                pa = float(pt_cache[ma][met])
                pb = float(pt_cache[mb][met])
                rows.append(
                    dict(
                        comparison=comp_name,
                        model_a=ma,
                        model_b=mb,
                        block=int(blk),
                        metric=met,
                        draws=int(len(idx)),
                        point_a=pa,
                        point_b=pb,
                        delta=pa - pb,
                        lower=float(lo),
                        upper=float(hi),
                        excludes_zero=bool(lo > 0.0 or hi < 0.0),
                    )
                )
    return pd.DataFrame(rows)
