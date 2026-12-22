"""Phase 13 (Streamlined Finale): Pre-registered Out-of-Time Quarterly Expanding-Window Blind Test (2024-07-01+).

Two strictly separated execution modes:
  1. --freeze (Phase 13A):
       - Reads ONLY timestamp metadata (Occurred Date, Report Date) from the raw CSV to determine
         valid 2024-07-01+ blind-test quarters under the frozen 180-day maturity gate.
       - Verifies 2020-2024H1 bridge week continuity from processed metadata (strictly < 2024-07-01).
       - Fits & freezes R6 exact probability mixture weight w* strictly on 2017-2019 validation (N=94,671).
       - Computes unified 2017-2019 historical validation scorecard & paired block bootstrap (13w/4w/26w).
       - Writes preregistration_p13.json and historical_validation_scorecard_p13.csv.
       - NEVER computes blind-test crime volume statistics, features, labels, training, or inference.
  2. --unseal [--resume] (Phase 13B, requires explicit user approval):
       - Loads frozen preregistration_p13.json, constructs the leak-free extended panel (2003-01-06..end),
         verifies bit-for-bit parity on 2004-01-05..2024-06-24, runs frozen R0-R6 + Four-week Mean with
         atomic caching, and writes blind-test scorecards, bootstrap CIs, cross-era table & parquet.

Zero new third-party packages; zero modifications to Phase 1-12 files.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    OMP_NUM_THREADS="6",
    OPENBLAS_NUM_THREADS="6",
    MKL_NUM_THREADS="6",
    PYTHONDONTWRITEBYTECODE="1",
)

O = Path(__file__).resolve().parent
RE = O.parent
ROOT = RE.parent

for _p in (
    O,
    RE / "phase12",
    RE / "phase11b",
    RE / "phase11a",
    RE / "phase10b",
    RE / "phase10a",
    RE / "phase9",
    RE / "phase8c",
    RE / "phase8a",
    RE / "phase8d",
    RE,
):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln, logsumexp, xlogy
from threadpoolctl import threadpool_limits
import torch
import xgboost as xgb

from config import P as PROCESSED_DIR, RAW as RAW_CSV, SEED, spec
import prob_metrics as pm
from nb_solver import ALPHA_POISSON_TOL, nb2_loglik_elements, solve_alpha_profile

# =============================================================================
# Constants & Frozen Protocol Definitions
# =============================================================================
TZ = "America/Chicago"
G = 603
MATURITY_DAYS = 180
READY_WEEKS = (MATURITY_DAYS + 13) // 7  # 27 weeks: w + 187 days <= as_of
SEEDS = [42, 123, 2026]
BLIND_START = pd.Timestamp("2024-07-01")
BRIDGE_START = pd.Timestamp("2020-01-06")
BRIDGE_END = pd.Timestamp("2024-06-24")
MODEL_START = pd.Timestamp("2004-01-05")
FIRST_FULL_WEEK = pd.Timestamp("2003-01-06")
VAL_START = pd.Timestamp("2017-01-02")
VAL_END = pd.Timestamp("2019-12-30")
VAL_QUARTERS = [f"{yr}Q{qt}" for yr in range(2017, 2020) for qt in range(1, 5)]

PREREG_PATH = O / "preregistration_p13.json"
HIST_SCORECARD_PATH = O / "historical_validation_scorecard_p13.csv"
HIST_BOOTSTRAP_PATH = O / "historical_bootstrap_p13.csv"
CACHE_DIR = O / "cache"

PRIMARY_COMPARISONS = [
    ("R2_vs_R0", "R2", "R0", "primary"),
    ("R2_vs_R1", "R2", "R1", "primary"),
    ("R4_vs_R3", "R4", "R3", "primary"),
    ("R5_vs_R0", "R5", "R0", "primary"),
    ("R6_vs_R2", "R6", "R2", "primary"),
    ("R6_vs_R5", "R6", "R5", "primary"),
    ("R5_vs_R2", "R5", "R2", "secondary"),
    ("R3_vs_R0", "R3", "R0", "secondary"),
    ("R4_vs_R0", "R4", "R0", "secondary"),
    ("R6_vs_R0", "R6", "R0", "secondary"),
]

MODEL_META = {
    "R0": dict(
        label="XGB-Poisson + Global NB (B0_Global)",
        source_phase="Phase 9 / 10A / 10B (B)",
        distribution="single_nb2",
        seeds=[42],
        features="S0(53) + S1(W_dist_decay, 13) + M1(9) = 75",
        mean_spec="XGBRegressor(count:poisson, n_estimators=120, max_depth=4, lr=0.08, hist, seed=42)",
        disp_spec="Profile MLE global alpha_q on trailing 52 mature OOF weeks",
    ),
    "R1": dict(
        label="XGB-Linear NB (Phase 10B D)",
        source_phase="Phase 10B (D)",
        distribution="single_nb2",
        seeds=[0],
        features="Mean: R0 (75); Disp: log1p-scaled [mu, roll_mean(4,13,52), roll_std(4,13,52), zero52, sin/cos, S1, M1] = 32",
        mean_spec="Frozen R0 mean",
        disp_spec="L-BFGS-B linear Softplus dispersion head (ridge=1e-4) on trailing 52 mature OOF weeks",
    ),
    "R2": dict(
        label="XGB-Dynamic NB E3 (3-seed exact mixture)",
        source_phase="Phase 10B (E3)",
        distribution="mixture_3seed_nb2",
        seeds=SEEDS,
        features="Mean: R0 (75); Disp: [mu, roll_mean(4,13,52), roll_std(4,13,52), zero52, sin/cos] = 10",
        mean_spec="Frozen R0 mean",
        disp_spec="3-seed 16-unit SiLU MLP dispersion head (20 epochs, lr=0.01, wd=0.01, batch=4096) on trailing 52 mature OOF weeks; exact 3-seed equal-weight mixture",
    ),
    "R3": dict(
        label="XGB F4 + B0_NB2",
        source_phase="Phase 11A (F4) / 11B (B0_NB2_F4)",
        distribution="single_nb2",
        seeds=[42],
        features="F0(75) + eb_F2(65) + unc(18) = 158 (delay CDF D1_strat trailing 156 mature weeks)",
        mean_spec="Custom NB2-objective XGB (120 rounds, max_depth=4, lr=0.08, hist, seed=42) on mature rows",
        disp_spec="Frozen R0 global alpha_q",
    ),
    "R4": dict(
        label="XGB F4 + B5",
        source_phase="Phase 11A (F4) / 11B (B5_F4)",
        distribution="single_nb2",
        seeds=[42],
        features="F4 (158) + 26 immature weeks (lag 1..26, R < as_of, D1_strat & rho_q trailing 156 mature weeks)",
        mean_spec="Custom NB2-objective XGB with base_margin=log(p_hat) and closed-form Beta-Binomial moment-matching alpha_eff = alpha + (1+alpha)*rho*(1-p)/p; predict with base_margin=0",
        disp_spec="Frozen R0 global alpha_q",
    ),
    "R5": dict(
        label="ST-GNN G4 (3-seed exact mixture)",
        source_phase="Phase 12 (G4)",
        distribution="mixture_3seed_nb2",
        seeds=SEEDS,
        features="L=13 as-of 5ch sequence + 10 non-spatial local cols + 9 E3-style disp cols + Queen graph + Haversine d_ij + 52w shrinkage Pearson s_ij",
        mean_spec="AdaptiveSTGNN(G4): GRU(32)+Emb(8)+d_model(48)+4-head Dist/Sim Attn+Adaptive Gate+Anti-drift NB2 Dual-Head (batch_weeks=64, max_ep=40, pat=6, lr=1.5e-3, wd=1e-2/5e-2)",
        disp_spec="Anti-drift local dispersion head anchored at log(alpha_q); exact 3-seed equal-weight mixture",
    ),
    "R6": dict(
        label="R2 + R5 Fixed Exact Probability Mixture",
        source_phase="Phase 13 (Frozen on 2017-2019 validation)",
        distribution="mixture_6comp_nb2",
        seeds=SEEDS,
        features="Exact predictive distribution fusion: P_mix(y) = w* P_E3(y) + (1 - w*) P_G4(y)",
        mean_spec="Analytical mixture mean: mu_mix = w* mu_1 + (1 - w*) mu_2",
        disp_spec="Exact mixture PMF/CDF (NO single-NB2 moment collapse); Var = w* sigma_1^2 + (1-w*) sigma_2^2 + w*(1-w*)(mu_1 - mu_2)^2",
    ),
}

PHASE12_RIGOR_CAVEATS = [
    "Real geographic topology (G4 vs G5 rewired control) demonstrates predictive value of neighborhood adjacency rather than causal proof of spatial crime transmission.",
    "Isolated degree-0 CBGs exhibiting adaptive gate g=1.0 is a deterministic code-fallback correctness verification (has_nbr mask), not an empirically learned behavior.",
]


# =============================================================================
# Atomic File I/O Helpers
# =============================================================================
def atomic_write_json(obj: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.json")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.csv")
    try:
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            df.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_savez_compressed(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# =============================================================================
# Exact Weighted NB2 Mixture Math (R2, R5, R6) - Zero Single-NB2 Collapse
# =============================================================================
def _normalize_components(
    mus: np.ndarray,
    alphas: np.ndarray,
    weights: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure mus [C, N], alphas [C, N], weights [C] (sum=1, all >= 0) in float64."""
    m = np.asarray(mus, dtype=np.float64)
    a = np.asarray(alphas, dtype=np.float64)
    if m.ndim == 1:
        m = m[None, :]
    if a.ndim == 0:
        a = np.full_like(m, float(a))
    elif a.ndim == 1:
        if len(a) == m.shape[1] and m.shape[0] == 1:
            a = a[None, :]
        elif len(a) == m.shape[0]:
            a = np.broadcast_to(a[:, None], m.shape).copy()
        else:
            raise ValueError(f"Incompatible alpha shape {a.shape} for mus {m.shape}")
    assert m.shape == a.shape, f"mus {m.shape} != alphas {a.shape}"
    w = np.asarray(weights, dtype=np.float64)
    assert w.ndim == 1 and len(w) == m.shape[0], f"weights {w.shape} != C={m.shape[0]}"
    assert np.all(np.isfinite(w)) and np.all(w >= 0.0) and abs(float(w.sum()) - 1.0) < 1e-10
    assert np.all(np.isfinite(m)) and np.all(m > 0.0)
    assert np.all(np.isfinite(a)) and np.all(a >= 0.0)
    return m, a, w


def mixture_mean_var(
    mus: np.ndarray,
    alphas: np.ndarray,
    weights: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical mean and variance of any weighted NB2 mixture:
      mu_mix  = sum_c w_c mu_c
      var_mix = sum_c w_c (mu_c + alpha_c * mu_c^2) + sum_c w_c (mu_c - mu_mix)^2
    For 2 components with weights (w, 1-w), identically equals:
      w * sigma_1^2 + (1-w) * sigma_2^2 + w * (1-w) * (mu_1 - mu_2)^2.
    """
    m, a, w = _normalize_components(mus, alphas, weights)
    w2 = w[:, None]
    mu_mix = np.sum(w2 * m, axis=0)
    comp_var = m + a * (m * m)
    within = np.sum(w2 * comp_var, axis=0)
    between = np.sum(w2 * ((m - mu_mix[None, :]) ** 2), axis=0)
    return mu_mix, within + between


def mixture_loglik_elements(
    y: np.ndarray,
    mus: np.ndarray,
    alphas: np.ndarray,
    weights: np.ndarray | list[float],
) -> np.ndarray:
    """Exact float64 per-sample log P_mix(Y = y_i) via logsumexp / logaddexp."""
    y_arr = np.asarray(y, dtype=np.float64)
    m, a, w = _normalize_components(mus, alphas, weights)
    active = w > 0.0
    m, a, w = m[active], a[active], w[active]
    lls = np.stack([nb2_loglik_elements(y_arr, m[c], a[c]) for c in range(len(w))], axis=0)
    if len(w) == 1:
        return lls[0]
    if len(w) == 2:
        return np.logaddexp(np.log(w[0]) + lls[0], np.log(w[1]) + lls[1])
    return logsumexp(np.log(w)[:, None] + lls, axis=0)


def fit_r6_mixture_weight(
    ll_r2: np.ndarray,
    ll_r5: np.ndarray,
) -> dict:
    """Minimize exact mixture NLL over w in [0, 1] strictly using logaddexp in float64."""
    ll1 = np.asarray(ll_r2, dtype=np.float64)
    ll2 = np.asarray(ll_r5, dtype=np.float64)
    assert ll1.shape == ll2.shape and np.isfinite(ll1).all() and np.isfinite(ll2).all()

    def obj(w: float) -> float:
        if w <= 0.0:
            return -float(np.mean(ll2))
        if w >= 1.0:
            return -float(np.mean(ll1))
        return -float(np.mean(np.logaddexp(math.log(w) + ll1, math.log(1.0 - w) + ll2)))

    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-10})
    w_star = float(res.x)
    nll_star = float(res.fun)
    nll_0 = obj(0.0)
    nll_1 = obj(1.0)
    if nll_0 < nll_star:
        w_star, nll_star = 0.0, nll_0
    if nll_1 < nll_star:
        w_star, nll_star = 1.0, nll_1

    # Also verify convexity / 1D grid profile for audit transparency
    grid_w = np.linspace(0.0, 1.0, 11)
    grid_nll = [obj(float(gw)) for gw in grid_w]
    return dict(
        w_star=w_star,
        nll_star=nll_star,
        nll_r2_w1=nll_1,
        nll_r5_w0=nll_0,
        gain_vs_r2=nll_star - nll_1,
        gain_vs_r5=nll_star - nll_0,
        grid_profile={f"{gw:.1f}": round(gn, 6) for gw, gn in zip(grid_w, grid_nll)},
    )


def discrete_mixture_cdf_sweep(
    y: np.ndarray,
    mus: np.ndarray,
    alphas: np.ndarray,
    weights: np.ndarray | list[float],
    tail_tol: float = 1e-8,
    min_k_floor: int = 120,
    y_margin: int = 20,
    max_k_cap: int = 10000,
    use_cuda: bool = True,
) -> dict:
    """Exact float64 discrete CDF sweep for an arbitrary C-component weighted NB2 mixture.

    Recurses each component PMF p_c(k) independently, forms exact p_mix(k) = sum_c w_c p_c(k)
    and F_mix(k) = sum_{j=0}^k p_mix(j), and computes exact RPS, P(Y=0), PIT terms, and quantiles.
    """
    y_arr = np.asarray(y, dtype=np.int64)
    m, a, w = _normalize_components(mus, alphas, weights)
    active = w > 0.0
    m, a, w = m[active], a[active], w[active]
    C, n = m.shape

    # Fast exact delegation when C == 1
    if C == 1:
        return pm.discrete_cdf_sweep(
            y_arr, m[0], a[0],
            tail_tol=tail_tol, min_k_floor=min_k_floor, y_margin=y_margin,
            max_k_cap=max_k_cap, use_cuda=use_cuda,
        )

    # Check underflow safety (same threshold as prob_metrics)
    p0_comp = np.stack([pm.zero_prob(m[c], a[c]) for c in range(C)], axis=0)
    min_k = max(int(y_arr.max()) + y_margin, min_k_floor) if n > 0 else min_k_floor

    cuda_ok = False
    if use_cuda and n >= 2048 and torch.cuda.is_available():
        cuda_ok = True

    if cuda_ok:
        dev = torch.device("cuda")
        y_t = torch.as_tensor(y_arr, dtype=torch.int64, device=dev)
        m_t = torch.as_tensor(m, dtype=torch.float64, device=dev)
        a_t = torch.as_tensor(a, dtype=torch.float64, device=dev)
        w_t = torch.as_tensor(w, dtype=torch.float64, device=dev)[:, None]
        p_t = torch.as_tensor(p0_comp, dtype=torch.float64, device=dev)  # [C, N]

        p0_mix = (w_t * p_t).sum(dim=0)
        cdf = p0_mix.clamp(max=1.0)
        hit0 = y_t == 0
        rps = (cdf - hit0.to(torch.float64)).square()
        F_ym1 = torch.zeros(n, dtype=torch.float64, device=dev)
        p_y = torch.where(hit0, p0_mix, torch.zeros_like(p0_mix))

        taus = torch.tensor(pm.QUANTILE_LEVELS, dtype=torch.float64, device=dev)[:, None]
        q_mat = (cdf[None, :] < taus).to(torch.int64)

        ratio = m_t / (1.0 + a_t * m_t)  # [C, N]; reduces smoothly to m_t when a_t == 0
        k = 0
        for k in range(1, max_k_cap + 1):
            p_t = p_t * ratio * ((1.0 + float(k - 1) * a_t) / float(k))
            pk_mix = (w_t * p_t).sum(dim=0)
            at = y_t == k
            if bool(at.any().item()):
                F_ym1 = torch.where(at, cdf, F_ym1)
                p_y = torch.where(at, pk_mix, p_y)
            cdf = (cdf + pk_mix).clamp(max=1.0)
            rps = rps + (cdf - (y_t <= k).to(torch.float64)).square()
            q_mat = q_mat + (cdf[None, :] < taus).to(torch.int64)
            if k >= min_k and (k % 16 == 0 or k == min_k):
                if float((1.0 - cdf).max().item()) < tail_tol:
                    break

        max_tail = float((1.0 - cdf).max().item())
        q_np = q_mat.cpu().numpy()
        return dict(
            rps=rps.cpu().numpy(),
            p0=p0_mix.cpu().numpy(),
            F_y_minus_1=F_ym1.cpu().numpy(),
            p_y=p_y.cpu().numpy(),
            quantiles={tau: q_np[i] for i, tau in enumerate(pm.QUANTILE_LEVELS)},
            max_k_used=int(k),
            max_tail_prob=max_tail,
        )

    # Pure NumPy float64 exact path (used on CPU and unit tests)
    p_c = p0_comp.copy()
    w2 = w[:, None]
    p0_mix = np.sum(w2 * p_c, axis=0)
    cdf = np.minimum(p0_mix, 1.0)
    hit0 = y_arr == 0
    rps = (cdf - hit0.astype(np.float64)) ** 2
    F_ym1 = np.zeros(n, dtype=np.float64)
    p_y = np.where(hit0, p0_mix, 0.0)

    taus = np.asarray(pm.QUANTILE_LEVELS, dtype=np.float64)[:, None]
    q_mat = (cdf[None, :] < taus).astype(np.int64)

    ratio = m / (1.0 + a * m)
    k = 0
    for k in range(1, max_k_cap + 1):
        p_c = p_c * ratio * ((1.0 + float(k - 1) * a) / float(k))
        pk_mix = np.sum(w2 * p_c, axis=0)
        at = y_arr == k
        if np.any(at):
            F_ym1[at] = cdf[at]
            p_y[at] = pk_mix[at]
        cdf = np.minimum(cdf + pk_mix, 1.0)
        rps += (cdf - (y_arr <= k).astype(np.float64)) ** 2
        q_mat += (cdf[None, :] < taus).astype(np.int64)
        if k >= min_k and float(np.max(1.0 - cdf)) < tail_tol:
            break

    max_tail = float(np.max(1.0 - cdf)) if n > 0 else 0.0
    return dict(
        rps=rps,
        p0=p0_mix,
        F_y_minus_1=F_ym1,
        p_y=p_y,
        quantiles={tau: q_mat[i] for i, tau in enumerate(pm.QUANTILE_LEVELS)},
        max_k_used=int(k),
        max_tail_prob=max_tail,
    )


def ranking_masks(mu: np.ndarray, n_cbg: int = G) -> dict[int, np.ndarray]:
    rank = np.argsort(np.argsort(-mu.reshape(-1, n_cbg), kind="stable"), axis=1).flatten()
    return {k: rank < ((n_cbg * k + 99) // 100) for k in (5, 10, 20)}


def summarize_per_sample(
    per: dict,
    idx: np.ndarray | None = None,
    ranks: dict[int, np.ndarray] | None = None,
    n_cbg: int = G,
) -> dict:
    if idx is None:
        idx = np.arange(len(per["y"]))
    if ranks is None:
        ranks = ranking_masks(per["mu"], n_cbg=n_cbg)

    def avg(k: str) -> float:
        return float(np.mean(per[k][idx]))

    y = per["y"][idx]
    n = len(y)
    out = dict(
        n=int(n),
        mean_y=float(np.mean(y)),
        mean_mu=avg("mu"),
        mean_var=avg("var") if "var" in per else np.nan,
        mae=avg("ae"),
        rmse=float(np.sqrt(avg("se"))),
        poisson_deviance=avg("dev"),
        mean_bias=avg("signed"),
        calibration_ratio=float(np.sum(y) / max(float(np.sum(per["mu"][idx])), 1e-12)),
    )
    if "nll" in per:
        pit_sub = np.sort(per["pit"][idx])
        grid = np.arange(n, dtype=np.float64) / n
        ks = float(max(np.max(pit_sub - grid), np.max(grid + 1.0 / n - pit_sub)))
        out.update(
            mean_nll=avg("nll"),
            discrete_rps=avg("rps"),
            actual_zero_rate=avg("is_zero"),
            pred_zero_rate=avg("p0"),
            zero_bias=avg("p0") - avg("is_zero"),
            pit_mean=float(np.mean(pit_sub)),
            pit_var=float(np.var(pit_sub)),
            pit_ks=ks,
            right_tail_pit_height=float(20.0 * np.mean(pit_sub >= 0.95)),
        )
        for level, *_ in pm.INTERVAL_SPECS:
            out[f"cov{level}"] = avg(f"cov{level}")
            out[f"width{level}"] = avg(f"width{level}")
    else:
        for k in (
            "mean_nll", "discrete_rps", "actual_zero_rate", "pred_zero_rate", "zero_bias",
            "pit_mean", "pit_var", "pit_ks", "right_tail_pit_height",
            "cov50", "width50", "cov80", "width80", "cov90", "width90", "cov95", "width95",
        ):
            out[k] = np.nan

    weeks = idx // n_cbg
    total = np.bincount(weeks, weights=y)
    valid = total > 0
    for k in (5, 10, 20):
        hit = np.bincount(weeks, weights=y * ranks[k][idx])
        rate = float(np.mean(hit[valid] / total[valid])) if valid.any() else np.nan
        out[f"hit{k}"] = rate
        out[f"lift{k}"] = rate * n_cbg / ((n_cbg * k + 99) // 100)
    return out


def evaluate_exact_mixture(
    y: np.ndarray,
    mus: np.ndarray,
    alphas: np.ndarray,
    weights: np.ndarray | list[float],
    seed: int = SEED,
    use_cuda: bool = True,
) -> tuple[dict, dict]:
    """Full float64 probabilistic evaluation for any single NB2 or exact weighted NB2 mixture."""
    y_arr = np.asarray(y, dtype=np.float64)
    mu_mix, var_mix = mixture_mean_var(mus, alphas, weights)
    ll = mixture_loglik_elements(y_arr, mus, alphas, weights)
    sweep = discrete_mixture_cdf_sweep(y_arr.astype(np.int64), mus, alphas, weights, use_cuda=use_cuda)
    assert sweep["max_tail_prob"] < 1e-7, f"tail_prob={sweep['max_tail_prob']}"
    pit = pm.compute_randomized_pit(sweep["F_y_minus_1"], sweep["p_y"], seed=seed, n_bins=20)["u"]
    u = np.maximum(mu_mix, 1e-6)
    per = dict(
        y=y_arr,
        mu=mu_mix,
        var=var_mix,
        nll=-ll,
        rps=sweep["rps"],
        pit=pit,
        p0=sweep["p0"],
        is_zero=(y_arr == 0.0).astype(np.float64),
        ae=np.abs(mu_mix - y_arr),
        se=(mu_mix - y_arr) ** 2,
        signed=mu_mix - y_arr,
        dev=2.0 * (xlogy(y_arr, y_arr / u) - y_arr + u),
    )
    for level, q_lo, q_hi in pm.INTERVAL_SPECS:
        lo, hi = sweep["quantiles"][q_lo], sweep["quantiles"][q_hi]
        per[f"lo{level}"] = lo.astype(np.int32)
        per[f"hi{level}"] = hi.astype(np.int32)
        per[f"cov{level}"] = ((lo <= y_arr) & (y_arr <= hi)).astype(np.float64)
        per[f"width{level}"] = (hi - lo).astype(np.float64)
    summ = summarize_per_sample(per)
    summ["max_k_used"] = int(sweep["max_k_used"])
    summ["max_tail_prob"] = float(sweep["max_tail_prob"])
    return per, summ


def evaluate_point_anchor(y: np.ndarray, mu: np.ndarray) -> tuple[dict, dict]:
    """Point-only evaluation for Four-week Mean descriptive baseline."""
    y_arr = np.asarray(y, dtype=np.float64)
    m_arr = np.asarray(mu, dtype=np.float64)
    u = np.maximum(m_arr, 1e-6)
    per = dict(
        y=y_arr,
        mu=m_arr,
        ae=np.abs(m_arr - y_arr),
        se=(m_arr - y_arr) ** 2,
        signed=m_arr - y_arr,
        dev=2.0 * (xlogy(y_arr, y_arr / u) - y_arr + u),
    )
    return per, summarize_per_sample(per)


# =============================================================================
# Paired Moving-Block Bootstrap (Arbitrary Week Length, 13w / 4w / 26w x 5,000)
# =============================================================================
def generate_block_bootstrap_indices(
    n_weeks: int,
    blocks: tuple[int, ...] = (13, 4, 26),
    draws: int = 5000,
    seed: int = SEED,
) -> dict[int, np.ndarray]:
    """Identical moving-block sampling scheme to Phase 8A/10A/11B/12, valid for any n_weeks >= max(blocks)."""
    rng = np.random.default_rng(seed)
    out = {}
    for b in blocks:
        assert n_weeks >= b, f"n_weeks={n_weeks} < block={b}"
        n_blocks = (n_weeks + b - 1) // b
        starts = rng.integers(0, n_weeks - b + 1, size=(draws, n_blocks))
        ix = (starts[:, :, None] + np.arange(b)).reshape(draws, -1)[:, :n_weeks]
        out[int(b)] = ix.astype(np.int32)
    return out


def run_paired_bootstrap(
    per_by_model: dict[str, dict],
    n_weeks: int,
    comparisons: list[tuple[str, str, str, str]] = PRIMARY_COMPARISONS,
    blocks: tuple[int, ...] = (13, 4, 26),
    draws: int = 5000,
    seed: int = SEED,
    indices_map: dict[int, np.ndarray] | None = None,
    n_cbg: int = G,
) -> pd.DataFrame:
    """Paired whole-week moving-block bootstrap across 13w (primary) + 4w/26w (sensitivity)."""
    if indices_map is None:
        indices_map = generate_block_bootstrap_indices(n_weeks, blocks=blocks, draws=draws, seed=seed)

    def _weekly_means(per: dict) -> dict[str, np.ndarray]:
        return dict(
            nll=per["nll"].reshape(n_weeks, n_cbg).mean(axis=1),
            rps=per["rps"].reshape(n_weeks, n_cbg).mean(axis=1),
            mae=per["ae"].reshape(n_weeks, n_cbg).mean(axis=1),
            mse=per["se"].reshape(n_weeks, n_cbg).mean(axis=1),
            dev=per["dev"].reshape(n_weeks, n_cbg).mean(axis=1),
            bias=per["signed"].reshape(n_weeks, n_cbg).mean(axis=1),
            zero_gap=(per["p0"] - per["is_zero"]).reshape(n_weeks, n_cbg).mean(axis=1),
            cov90=per["cov90"].reshape(n_weeks, n_cbg).mean(axis=1),
        )

    w_cache = {m: _weekly_means(per) for m, per in per_by_model.items() if "nll" in per}
    rows = []
    for comp_name, cand, ref, tier in comparisons:
        if cand not in w_cache or ref not in w_cache:
            continue
        wc, wr = w_cache[cand], w_cache[ref]
        for blk in blocks:
            ix = indices_map[int(blk)]
            for met in ("nll", "rps", "rmse", "mae", "dev", "bias", "zero_gap", "cov90"):
                if met == "rmse":
                    c_pt = float(np.sqrt(wc["mse"].mean()))
                    r_pt = float(np.sqrt(wr["mse"].mean()))
                    diffs = np.sqrt(wc["mse"][ix].mean(axis=1)) - np.sqrt(wr["mse"][ix].mean(axis=1))
                else:
                    c_pt = float(wc[met].mean())
                    r_pt = float(wr[met].mean())
                    diffs = wc[met][ix].mean(axis=1) - wr[met][ix].mean(axis=1)
                delta = c_pt - r_pt
                lo, hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
                rel_pct = float(-100.0 * delta / abs(r_pt)) if met in ("nll", "rps", "rmse", "mae", "dev") and abs(r_pt) > 1e-12 else np.nan
                rows.append(
                    dict(
                        tier=tier,
                        comparison=comp_name,
                        candidate=cand,
                        reference=ref,
                        block=int(blk),
                        draws=int(ix.shape[0]),
                        metric=met,
                        point_cand=c_pt,
                        point_ref=r_pt,
                        delta=delta,
                        relative_gain_pct=rel_pct,
                        ci_lower=lo,
                        ci_upper=hi,
                        excludes_zero=bool(lo > 0.0 or hi < 0.0),
                    )
                )
    return pd.DataFrame(rows)


# =============================================================================
# Phase 13A (--freeze): Timestamp Metadata Inspection & 180d Maturity Gate
# =============================================================================
def inspect_raw_timestamp_metadata_only(raw_csv: Path = RAW_CSV) -> dict:
    """Strictly read ONLY ['Occurred Date', 'Report Date'] from raw CSV.

    NEVER reads crime category, CBG, or computes crime volume counts for 2024-07-01+.
    """
    raw_csv = Path(raw_csv)
    assert raw_csv.exists(), f"Raw CSV not found: {raw_csv}"
    max_o = pd.NaT
    min_o = pd.NaT
    max_r = pd.NaT
    min_r = pd.NaT
    o_days: set[pd.Timestamp] = set()
    r_days: set[pd.Timestamp] = set()
    n_rows = 0

    for chunk in pd.read_csv(
        raw_csv,
        usecols=["Occurred Date", "Report Date"],
        dtype="string",
        chunksize=250_000,
        keep_default_na=False,
    ):
        n_rows += len(chunk)
        o = pd.to_datetime(chunk["Occurred Date"], format="%m/%d/%Y", errors="coerce").dropna()
        r = pd.to_datetime(chunk["Report Date"], format="%m/%d/%Y", errors="coerce").dropna()
        if len(o):
            c_min, c_max = o.min(), o.max()
            min_o = c_min if pd.isna(min_o) else min(min_o, c_min)
            max_o = c_max if pd.isna(max_o) else max(max_o, c_max)
            o_days.update(o.unique())
        if len(r):
            c_min, c_max = r.min(), r.max()
            min_r = c_min if pd.isna(min_r) else min(min_r, c_min)
            max_r = c_max if pd.isna(max_r) else max(max_r, c_max)
            r_days.update(r.unique())

    cap = min(max_o, max_r)
    daily = pd.date_range("2003-01-01", cap, freq="D")
    report_gaps = [str(d.date()) for d in daily if d not in r_days]
    occurred_gaps = [str(d.date()) for d in daily if d not in o_days]
    coverage_through = (
        pd.Timestamp(report_gaps[0]) - pd.Timedelta(days=1) if report_gaps else cap
    )

    return dict(
        raw_csv_name=raw_csv.name,
        raw_total_rows=int(n_rows),
        min_occurred_date=str(min_o.date()),
        max_occurred_date=str(max_o.date()),
        min_report_date=str(min_r.date()),
        max_report_date=str(max_r.date()),
        coverage_through=str(coverage_through.date()),
        daily_report_gaps_2003_to_cap=len(report_gaps),
        daily_occurred_gaps_2003_to_cap=len(occurred_gaps),
    )


def inspect_bridge_continuity(processed_dir: Path = PROCESSED_DIR) -> dict:
    """Read-only check of 2020-2024H1 bridge continuity from processed parquet (< 2024-07-01)."""
    feat = pd.read_parquet(
        Path(processed_dir) / spec.FILES[1],
        columns=["week_start", "geoid", "eligible_a"],
    )
    feat_a = feat.loc[feat["eligible_a"]]
    all_wks = pd.DatetimeIndex(sorted(feat_a["week_start"].unique()))
    assert all_wks[-1] < BLIND_START, "Processed features must stay strictly before 2024-07-01"
    bridge_wks = all_wks[(all_wks >= BRIDGE_START) & (all_wks <= BRIDGE_END)]
    wk_counts = feat_a.loc[feat_a["week_start"].isin(bridge_wks)].groupby("week_start").size()
    steps = bridge_wks.to_series().diff().dropna().unique()
    assert len(steps) == 1 and steps[0] == pd.Timedelta(days=7), "Gap detected in 2020-2024H1 bridge!"
    assert (wk_counts == G).all(), "CBG count mismatch in 2020-2024H1 bridge!"
    assert bridge_wks[0] == VAL_END + pd.Timedelta(days=7)
    assert bridge_wks[-1] + pd.Timedelta(days=7) == BLIND_START
    return dict(
        bridge_start=str(bridge_wks[0].date()),
        bridge_end=str(bridge_wks[-1].date()),
        bridge_n_weeks=int(len(bridge_wks)),
        bridge_n_rows=int(len(bridge_wks) * G),
        n_cbg=int(feat_a["geoid"].nunique()),
        contiguous_7d_steps=True,
        connects_val_end_to_blind_start=True,
    )


def determine_valid_blind_quarters(
    coverage_through: str | pd.Timestamp,
    blind_start: str | pd.Timestamp = BLIND_START,
    maturity_days: int = MATURITY_DAYS,
    n_cbg: int = G,
) -> dict:
    """Strictly apply the 180-day maturity gate (week_start + 6 + D <= coverage_through) to define blind quarters."""
    cov = pd.Timestamp(coverage_through)
    b_start = pd.Timestamp(blind_start)
    assert b_start.day_of_week == 0, f"blind_start {b_start} must be a Monday"
    max_eligible_monday = cov - pd.Timedelta(days=6 + maturity_days)
    wks = pd.date_range(b_start, max_eligible_monday, freq="W-MON")
    assert len(wks) > 0, "No eligible blind-test weeks under maturity gate!"

    # Verify boundary exactness
    assert (wks[-1] + pd.Timedelta(days=6 + maturity_days)) <= cov
    assert (wks[-1] + pd.Timedelta(days=7 + 6 + maturity_days)) > cov

    ready_w = (maturity_days + 13) // 7  # 27 weeks for D=180
    quarters = []
    q_series = wks.to_period("Q")
    for q_per in q_series.unique():
        qw = wks[q_series == q_per]
        full_q_mondays = pd.date_range(q_per.start_time, q_per.end_time, freq="W-MON")
        as_of = qw[0]
        last_mat = as_of - pd.Timedelta(weeks=ready_w)
        last_mat_usable = (last_mat + pd.Timedelta(days=7 + maturity_days)).tz_localize(TZ)
        as_of_local = as_of.tz_localize(TZ)
        assert last_mat_usable <= as_of_local, f"Maturity gate violation in {q_per}"
        assert last_mat < qw[0], f"Temporal overlap in {q_per}"

        oof_52_start = last_mat - pd.Timedelta(weeks=51)
        delay_156_start = last_mat - pd.Timedelta(weeks=155)
        inner_val_start = last_mat - pd.Timedelta(weeks=12)
        inner_tr_last = inner_val_start - pd.Timedelta(weeks=ready_w)
        assert (inner_tr_last + pd.Timedelta(days=7 + maturity_days)).tz_localize(TZ) <= inner_val_start.tz_localize(TZ)

        quarters.append(
            dict(
                quarter=str(q_per),
                start_week=str(qw[0].date()),
                end_week=str(qw[-1].date()),
                n_weeks=int(len(qw)),
                n_rows=int(len(qw) * n_cbg),
                complete_quarter=bool(len(qw) == len(full_q_mondays)),
                full_quarter_mondays=int(len(full_q_mondays)),
                as_of=str(as_of.date()),
                last_mature_train_week=str(last_mat.date()),
                last_mature_usable_local=str(last_mat_usable),
                oof_52_start=str(oof_52_start.date()),
                oof_52_end=str(last_mat.date()),
                delay_156_start=str(delay_156_start.date()),
                delay_156_end=str(last_mat.date()),
                inner_val_13_start=str(inner_val_start.date()),
                inner_val_13_end=str(last_mat.date()),
                inner_tr_last_week=str(inner_tr_last.date()),
            )
        )

    full_qs = [q for q in quarters if q["complete_quarter"]]
    return dict(
        blind_start_week=str(wks[0].date()),
        blind_end_week=str(wks[-1].date()),
        last_week_maturity_end=str((wks[-1] + pd.Timedelta(days=6 + maturity_days)).date()),
        last_week_usable_local=str((wks[-1] + pd.Timedelta(days=7 + maturity_days)).tz_localize(TZ)),
        next_excluded_week=str((wks[-1] + pd.Timedelta(days=7)).date()),
        total_weeks=int(len(wks)),
        total_quarters=int(len(quarters)),
        complete_quarters_count=int(len(full_qs)),
        complete_quarters_weeks=int(sum(q["n_weeks"] for q in full_qs)),
        complete_quarters_rows=int(sum(q["n_rows"] for q in full_qs)),
        total_rows=int(len(wks) * n_cbg),
        quarters=quarters,
    )


def load_historical_validation_components() -> tuple[pd.DataFrame, dict]:
    """Read-only loader of archived 2017-2019 validation predictions (N=94,671) for R0-R5 + Four-week Mean."""
    base = pd.read_parquet(RE / "validation_baselines.parquet").sort_values(["week_start", "geoid"], ignore_index=True)
    assert len(base) == 94671
    y_val = base["target"].to_numpy(dtype=np.float64)
    fwm = base["rolling_4w_average"].to_numpy(dtype=np.float64)

    # Phase 10B: B (R0), D (R1), E3 (R2, 3 seeds)
    p10b = pd.read_parquet(
        RE / "phase10b" / "validation_predictions.parquet",
        filters=[("model", "in", ["B", "D", "E3"])],
        columns=["week_start", "geoid", "model", "seed", "y", "mu", "alpha"],
    )

    def _extract_10b(code: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        sub = p10b[(p10b["model"] == code) & (p10b["seed"] == seed)].sort_values(["week_start", "geoid"], ignore_index=True)
        assert len(sub) == 94671
        np.testing.assert_array_equal(sub["week_start"].to_numpy(), base["week_start"].to_numpy())
        np.testing.assert_array_equal(sub["geoid"].to_numpy(), base["geoid"].to_numpy())
        np.testing.assert_array_equal(sub["y"].to_numpy(dtype=np.float64), y_val)
        return sub["mu"].to_numpy(dtype=np.float64), sub["alpha"].to_numpy(dtype=np.float64)

    r0_mu, r0_al = _extract_10b("B", 0)
    r1_mu, r1_al = _extract_10b("D", 0)
    r2_mus, r2_als = zip(*[_extract_10b("E3", s) for s in SEEDS])
    r2_mus = np.stack(r2_mus, axis=0)
    r2_als = np.stack(r2_als, axis=0)

    # Phase 11B: B0_NB2_F4 (R3), B5_F4 (R4)
    p11b_cache = RE / "phase11b" / "cache" / "ablations"
    r3_mu = np.concatenate([np.load(p11b_cache / f"B0_NB2_F4_{q}.npz")["mu"].astype(np.float64) for q in VAL_QUARTERS])
    r4_mu = np.concatenate([np.load(p11b_cache / f"B5_F4_{q}.npz")["mu"].astype(np.float64) for q in VAL_QUARTERS])
    assert len(r3_mu) == 94671 and len(r4_mu) == 94671

    # Phase 12: G4 (R5, 3 seeds from verified cache)
    p12_cache = RE / "phase12" / "cache"
    r5_mus_list, r5_als_list = [], []
    for s in SEEDS:
        ms, als = [], []
        for q in VAL_QUARTERS:
            with np.load(p12_cache / f"G4_{q}_s{s}.npz") as z:
                ms.append(z["mu"].ravel().astype(np.float64))
                als.append(z["alpha"].ravel().astype(np.float64))
        r5_mus_list.append(np.concatenate(ms))
        r5_als_list.append(np.concatenate(als))
    r5_mus = np.stack(r5_mus_list, axis=0)
    r5_als = np.stack(r5_als_list, axis=0)

    # Sanity alignment check against Phase 12 consolidated parquet
    vp12 = pd.read_parquet(RE / "phase12" / "validation_predictions_p12.parquet").sort_values(["week_start", "geoid"], ignore_index=True)
    np.testing.assert_array_equal(vp12["target"].to_numpy(dtype=np.float64), y_val)
    np.testing.assert_allclose(r5_mus.mean(axis=0), vp12["G4_mu"].to_numpy(dtype=np.float64), rtol=1e-12)

    comps = dict(
        y=y_val,
        FourWeekMean=dict(mu=fwm),
        R0=dict(mus=r0_mu[None, :], alphas=r0_al[None, :], weights=[1.0]),
        R1=dict(mus=r1_mu[None, :], alphas=r1_al[None, :], weights=[1.0]),
        R2=dict(mus=r2_mus, alphas=r2_als, weights=[1.0 / 3.0] * 3),
        R3=dict(mus=r3_mu[None, :], alphas=r0_al[None, :], weights=[1.0]),
        R4=dict(mus=r4_mu[None, :], alphas=r0_al[None, :], weights=[1.0]),
        R5=dict(mus=r5_mus, alphas=r5_als, weights=[1.0 / 3.0] * 3),
    )
    return base, comps


def run_freeze() -> dict:
    """Phase 13A (--freeze): Freeze protocol, blind-quarter schedule, R6 weight w*, and historical scorecard."""
    t0 = time.perf_counter()
    print("=== Phase 13A (--freeze): Pre-registration & Historical Validation Freeze ===", flush=True)
    print("  [1/4] Reading ONLY timestamp metadata from raw CSV (zero blind crime counts)...", flush=True)
    raw_meta = inspect_raw_timestamp_metadata_only(RAW_CSV)
    print(
        f"        Raw rows={raw_meta['raw_total_rows']:,} | Occurred: {raw_meta['min_occurred_date']}..{raw_meta['max_occurred_date']} | "
        f"Report: {raw_meta['min_report_date']}..{raw_meta['max_report_date']} | Coverage through: {raw_meta['coverage_through']} (0 gaps)",
        flush=True,
    )

    print("  [2/4] Verifying 2020-2024H1 bridge week continuity (< 2024-07-01)...", flush=True)
    bridge_meta = inspect_bridge_continuity(PROCESSED_DIR)
    print(
        f"        Bridge: {bridge_meta['bridge_start']}..{bridge_meta['bridge_end']} "
        f"({bridge_meta['bridge_n_weeks']} weeks, {bridge_meta['bridge_n_rows']:,} rows, contiguous=True)",
        flush=True,
    )

    blind_schedule = determine_valid_blind_quarters(raw_meta["coverage_through"], BLIND_START, MATURITY_DAYS, G)
    print(
        f"        Valid blind window (180d gate): {blind_schedule['blind_start_week']}..{blind_schedule['blind_end_week']} "
        f"({blind_schedule['total_weeks']} weeks, {blind_schedule['total_quarters']} quarters "
        f"[{blind_schedule['complete_quarters_count']} complete + {blind_schedule['total_quarters'] - blind_schedule['complete_quarters_count']} partial], "
        f"{blind_schedule['total_rows']:,} rows)",
        flush=True,
    )

    print("  [3/4] Fitting frozen R6 exact mixture weight w* strictly on 2017-2019 validation (N=94,671)...", flush=True)
    _, comps = load_historical_validation_components()
    y_val = comps["y"]
    ll_r2 = mixture_loglik_elements(y_val, comps["R2"]["mus"], comps["R2"]["alphas"], comps["R2"]["weights"])
    ll_r5 = mixture_loglik_elements(y_val, comps["R5"]["mus"], comps["R5"]["alphas"], comps["R5"]["weights"])
    r6_fit = fit_r6_mixture_weight(ll_r2, ll_r5)
    w_star = r6_fit["w_star"]
    print(
        f"        Frozen w* = {w_star:.6f} (1 - w* = {1.0 - w_star:.6f}) | "
        f"Val NLL: R6={r6_fit['nll_star']:.6f} vs R2={r6_fit['nll_r2_w1']:.6f} ({r6_fit['gain_vs_r2']:+.6f}) "
        f"vs R5={r6_fit['nll_r5_w0']:.6f} ({r6_fit['gain_vs_r5']:+.6f})",
        flush=True,
    )

    # Assemble R6 6-component exact mixture weights: [w*/3, w*/3, w*/3, (1-w*)/3, (1-w*)/3, (1-w*)/3]
    r6_mus = np.concatenate([comps["R2"]["mus"], comps["R5"]["mus"]], axis=0)
    r6_als = np.concatenate([comps["R2"]["alphas"], comps["R5"]["alphas"]], axis=0)
    r6_w = [w_star / 3.0] * 3 + [(1.0 - w_star) / 3.0] * 3
    comps["R6"] = dict(mus=r6_mus, alphas=r6_als, weights=r6_w)

    print("  [4/4] Computing unified 2017-2019 historical scorecard & paired block bootstrap...", flush=True)
    scorecard_rows = []
    per_by_model: dict[str, dict] = {}
    use_cuda = torch.cuda.is_available()

    for code in ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]:
        per, summ = evaluate_exact_mixture(
            y_val, comps[code]["mus"], comps[code]["alphas"], comps[code]["weights"], seed=SEED, use_cuda=use_cuda
        )
        per_by_model[code] = per
        row = dict(era="validation_2017_2019", model=code, label=MODEL_META[code]["label"], **summ)
        # Also record 3-seed arithmetic mean NLL/RPS for R2 and R5 for 100% traceability to Phase 10B & 12
        if code in ("R2", "R5"):
            s_nlls, s_rpss = [], []
            for s_idx in range(3):
                _, s_sum = evaluate_exact_mixture(
                    y_val, comps[code]["mus"][s_idx], comps[code]["alphas"][s_idx], [1.0], seed=SEED, use_cuda=use_cuda
                )
                s_nlls.append(s_sum["mean_nll"])
                s_rpss.append(s_sum["discrete_rps"])
            row["seed_mean_nll_ref"] = float(np.mean(s_nlls))
            row["seed_mean_rps_ref"] = float(np.mean(s_rpss))
        else:
            row["seed_mean_nll_ref"] = np.nan
            row["seed_mean_rps_ref"] = np.nan
        scorecard_rows.append(row)

    # Four-week Mean descriptive point anchor
    _, fwm_summ = evaluate_point_anchor(y_val, comps["FourWeekMean"]["mu"])
    scorecard_rows.append(
        dict(
            era="validation_2017_2019",
            model="FourWeekMean",
            label="Four-week Mean (Point Anchor)",
            **fwm_summ,
            max_k_used=0,
            max_tail_prob=np.nan,
            seed_mean_nll_ref=np.nan,
            seed_mean_rps_ref=np.nan,
        )
    )

    hist_df = pd.DataFrame(scorecard_rows)
    atomic_write_csv(hist_df, HIST_SCORECARD_PATH)

    # Historical 2017-2019 paired block bootstrap reusing exact phase8a/indices.npz
    p8a_idx_npz = np.load(RE / "phase8a" / "indices.npz")
    hist_idx_map = {b: p8a_idx_npz[str(b)].astype(np.int32) for b in (13, 4, 26)}
    hist_boot = run_paired_bootstrap(
        per_by_model, n_weeks=157, comparisons=PRIMARY_COMPARISONS, blocks=(13, 4, 26), indices_map=hist_idx_map
    )
    atomic_write_csv(hist_boot, HIST_BOOTSTRAP_PATH)

    # Write compact preregistration_p13.json
    prereg = dict(
        phase="13",
        status="FROZEN_BLIND_SEALED",
        frozen_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        methodology="Pre-registered Out-of-Time Quarterly Expanding Window (A/180, zero post-freeze tuning)",
        scenario="A",
        n_cbg=G,
        maturity_days=MATURITY_DAYS,
        ready_weeks=READY_WEEKS,
        timezone=TZ,
        delay_and_rho_rolling_weeks=156,
        oof_dispersion_rolling_weeks=52,
        inner_val_weeks=13,
        seeds=SEEDS,
        raw_metadata_audit=raw_meta,
        bridge_2020_2024H1_audit=bridge_meta,
        blind_schedule=blind_schedule,
        frozen_models=MODEL_META,
        r6_mixture_freeze=dict(
            formula="P_mix(Y=y) = w* P_E3(Y=y) + (1 - w*) P_G4(Y=y); exact 6-component NB2 mixture (no single-NB2 moment collapse)",
            fitted_on="validation_2017_2019 (N=94,671, strictly zero blind-test access)",
            w_star=r6_fit["w_star"],
            one_minus_w_star=1.0 - r6_fit["w_star"],
            val_nll_r6=r6_fit["nll_star"],
            val_nll_r2_exact_mix=r6_fit["nll_r2_w1"],
            val_nll_r5_exact_mix=r6_fit["nll_r5_w0"],
            val_nll_gain_vs_r2=r6_fit["gain_vs_r2"],
            val_nll_gain_vs_r5=r6_fit["gain_vs_r5"],
            grid_nll_profile=r6_fit["grid_profile"],
        ),
        historical_validation_summary={
            r["model"]: {
                "mean_nll": None if pd.isna(r["mean_nll"]) else round(float(r["mean_nll"]), 6),
                "discrete_rps": None if pd.isna(r["discrete_rps"]) else round(float(r["discrete_rps"]), 6),
                "rmse": round(float(r["rmse"]), 6),
                "mae": round(float(r["mae"]), 6),
                "poisson_deviance": round(float(r["poisson_deviance"]), 6),
                "mean_bias": round(float(r["mean_bias"]), 6),
                "zero_bias": None if pd.isna(r["zero_bias"]) else round(float(r["zero_bias"]), 6),
                "pit_ks": None if pd.isna(r["pit_ks"]) else round(float(r["pit_ks"]), 6),
                "cov90": None if pd.isna(r["cov90"]) else round(float(r["cov90"]), 6),
                "seed_mean_nll_ref": None if pd.isna(r["seed_mean_nll_ref"]) else round(float(r["seed_mean_nll_ref"]), 6),
            }
            for _, r in hist_df.iterrows()
        },
        primary_hypothesis_tests=[
            dict(name=c[0], candidate=c[1], reference=c[2], tier=c[3]) for c in PRIMARY_COMPARISONS
        ],
        bootstrap_protocol=dict(
            paired=True,
            unit="whole_week",
            primary_block_weeks=13,
            sensitivity_block_weeks=[4, 26],
            draws=5000,
            interval="percentile_95",
            seed=SEED,
        ),
        report_rigor_caveats=PHASE12_RIGOR_CAVEATS,
        estimated_unseal_runtime_minutes=dict(
            hardware="NVIDIA RTX 5070 Ti Laptop (12 GiB) + Ryzen 9 7845HX (6 threads)",
            data_and_features="0.3 - 0.5 min",
            r0_r1_r2_tabular_and_disp="0.8 - 1.2 min",
            r3_r4_f4_and_b5="1.4 - 1.8 min",
            r5_stgnn_g4_8q_3seeds="7.5 - 9.5 min (24 runs x ~20s)",
            r6_mixture_and_bootstrap_and_plots="0.4 - 0.6 min",
            total_estimated_minutes="10.5 - 13.5 min",
        ),
    )
    atomic_write_json(prereg, PREREG_PATH)

    show_cols = ["model", "mean_nll", "discrete_rps", "rmse", "mae", "mean_bias", "zero_bias", "pit_ks", "cov90"]
    print("\n=== Historical 2017-2019 Unified Scorecard (N=94,671) ===", flush=True)
    print(hist_df[show_cols].to_string(index=False), flush=True)
    print("\n=== Historical 2017-2019 Key 13w Bootstrap (R6 vs R2 / R5) ===", flush=True)
    hb_key = hist_boot[(hist_boot["block"] == 13) & (hist_boot["comparison"].isin(["R6_vs_R2", "R6_vs_R5", "R2_vs_R0", "R2_vs_R1"])) & (hist_boot["metric"].isin(["nll", "rps"]))]
    print(hb_key[["comparison", "metric", "delta", "ci_lower", "ci_upper", "excludes_zero"]].to_string(index=False), flush=True)
    print(f"\nPhase 13A (--freeze) completed in {time.perf_counter() - t0:.2f}s. Wrote {PREREG_PATH.name}.", flush=True)
    return prereg


# =============================================================================
# Phase 13B (--unseal --resume): Extended Out-of-Time Blind Rolling Pipeline
# =============================================================================
def _build_extended_events_and_panel(prereg: dict) -> dict:
    """Build leak-free extended panel & events (2003-01-06..blind_end) for --unseal ONLY.

    Verifies exact numerical parity with processed 2004-01-05..2024-06-24 artifacts before proceeding.
    """
    from weights_p9 import load_p9_weights
    from features_p9 import M1_COLS, S1_COLS, build_m1_features, build_s1_features
    from train_p9 import S0_TREE_COLS

    t0 = time.perf_counter()
    blind_end = pd.Timestamp(prereg["blind_schedule"]["blind_end_week"])
    cov_through = pd.Timestamp(prereg["raw_metadata_audit"]["coverage_through"])
    weeks_full = pd.date_range(FIRST_FULL_WEEK, blind_end, freq="W-MON")
    n_full = len(weeks_full)
    start_idx = int(weeks_full.get_loc(MODEL_START))
    assert start_idx == 52
    weeks_mod = weeks_full[start_idx:]
    n_mod = len(weeks_mod)

    weights_p9, geoids, _ = load_p9_weights()
    geoids = pd.Index(geoids.astype(str), name="geoid")
    assert len(geoids) == G
    id_set = set(geoids)
    crime_types = ["Theft", "Burglary", "Auto Theft", "Robbery"]
    cat_slug = ["theft", "burglary", "auto_theft", "robbery"]

    # 1. Static spatial attributes from frozen processed file (strictly static 2020 Census table)
    static_src = pd.read_parquet(
        PROCESSED_DIR / spec.FILES[1],
        columns=["geoid", "eligible_a", *spec.SPATIAL],
        filters=[("week_start", "==", MODEL_START)],
    )
    static_src = static_src.loc[static_src["eligible_a"]].drop(columns=["eligible_a"]).set_index("geoid").loc[geoids]
    static_arr = static_src[spec.SPATIAL].to_numpy(dtype=np.float32)

    # 2. Extract qualifying events from RAW CSV strictly through coverage_through
    cols = ["Occurred Date", "Report Date", "Category Description", "Census Block Group"]
    max_occ_need = blind_end + pd.Timedelta(days=6)
    parts = []
    for ch in pd.read_csv(RAW_CSV, usecols=cols, dtype="string", chunksize=250_000, keep_default_na=False):
        o = pd.to_datetime(ch[cols[0]], format="%m/%d/%Y", errors="coerce")
        r = pd.to_datetime(ch[cols[1]], format="%m/%d/%Y", errors="coerce")
        g = "48" + ch[cols[3]]
        ok = o.between(FIRST_FULL_WEEK, max_occ_need) & r.notna() & (r <= cov_through) & g.isin(id_set) & ch[cols[2]].isin(crime_types)
        if ok.any():
            parts.append(pd.DataFrame(dict(o=o[ok], r=r[ok], geoid=g[ok], crime=ch.loc[ok, cols[2]])))
    ev = pd.concat(parts, ignore_index=True)
    ev["w"] = ((ev["o"] - FIRST_FULL_WEEK).dt.days // 7).astype(np.int32)
    ev["g"] = geoids.get_indexer(ev["geoid"]).astype(np.int32)
    ev["dow"] = ev["o"].dt.weekday.astype(np.int8)
    ev["j"] = pd.Categorical(ev["crime"], categories=crime_types).codes.astype(np.int8)
    ev["delay"] = (ev["r"] - ev["o"]).dt.days.astype(np.int32)
    ev["age"] = (ev["delay"] + ev["dow"]).astype(np.int32)

    # Valid non-negative delay events for as-of history & mature 180d labels
    ev_valid = ev.loc[ev["delay"] >= 0].copy()
    ev_valid["avail_w"] = ((ev_valid["r"] - FIRST_FULL_WEEK).dt.days // 7 + 1).astype(np.int32)

    # 3. Single-pass as-of history cube + 52-week 4-type sequence tensor [n_mod, G, 52, 4]
    hist_4 = np.zeros((n_full, G, 4), dtype=np.int32)
    lag_list = spec.LAGS
    roll_list = (4, 8, 13, 52)
    hist_names = [f"{cat}_lag_{lag}" for lag in lag_list for cat in ("total", *cat_slug)] + [
        f"total_rolling_{st}_{win}" for win in roll_list for st in ("mean", "std")
    ]
    cube = np.zeros((n_mod, G, len(hist_names)), dtype=np.float32)
    zero52 = np.zeros((n_mod, G), dtype=np.float32)
    seq52_4 = np.zeros((n_mod, G, 52, 4), dtype=np.float32)

    arrivals = ev_valid.loc[ev_valid["avail_w"] < n_full].groupby("avail_w", sort=False)
    for origin in range(1, n_full):
        if origin in arrivals.indices:
            batch = arrivals.get_group(origin)
            np.add.at(hist_4, (batch["w"].to_numpy(), batch["g"].to_numpy(), batch["j"].to_numpy()), 1)
        if origin >= start_idx:
            mi = origin - start_idx
            for idx_l, lag in enumerate(lag_list):
                c4 = hist_4[origin - lag]
                f0 = idx_l * 5
                cube[mi, :, f0] = c4.sum(axis=1)
                cube[mi, :, f0 + 1 : f0 + 5] = c4
            win52 = hist_4[origin - 52 : origin]  # [52, G, 4]
            seq52_4[mi] = np.transpose(win52, (1, 0, 2)).astype(np.float32)
            tot52 = win52.sum(axis=2)  # [52, G]
            zero52[mi] = (tot52 == 0).mean(axis=0, dtype=np.float32)
            for idx_w, win in enumerate(roll_list):
                sub = tot52[-win:]
                f0 = len(lag_list) * 5 + idx_w * 2
                cube[mi, :, f0] = sub.mean(axis=0)
                cube[mi, :, f0 + 1] = sub.std(axis=0, ddof=0)

    # 4. Mature 180d target tensor + cumulative observed count tensor by lag (0..27)
    ev_mat = ev_valid.loc[ev_valid["age"] <= MATURITY_DAYS + 6].copy()
    lag_vis = (ev_mat["age"].to_numpy() // 7) + 1  # in 1..27
    inc = np.zeros((28, n_full, G), dtype=np.int16)
    np.add.at(inc, (lag_vis, ev_mat["w"].to_numpy(), ev_mat["g"].to_numpy()), 1)
    cum_counts = np.cumsum(inc, axis=0)  # cum_counts[27] == mature 180d count
    mature_y_full = cum_counts[27].astype(np.int32)

    # Full-horizon intensity (52w as-of rolling mean across all n_full weeks, matching base11.py)
    i_ev = ev_valid.loc[ev_valid["age"] < 364]
    add_w = i_ev["w"].to_numpy() + (i_ev["age"].to_numpy() // 7) + 1
    rem_w = i_ev["w"].to_numpy() + 53
    diff = np.zeros((n_full + 55, G), dtype=np.int32)
    np.add.at(diff, (add_w, i_ev["g"].to_numpy()), 1)
    np.add.at(diff, (rem_w, i_ev["g"].to_numpy()), -1)
    intensity_full = (diff.cumsum(axis=0)[:n_full] / 52.0).astype(np.float64)
    ev_mat["bin"] = np.digitize(intensity_full[ev_mat["w"].to_numpy(), ev_mat["g"].to_numpy()], [0.25, 0.5, 1.0, 2.0])

    # 5. Assemble DataFrame d [n_mod * G, ...] matching Phase 9/10B/11B/12 schema
    wk_rep = np.repeat(weeks_mod.to_numpy(), G)
    geo_rep = np.tile(geoids.to_numpy(), n_mod)
    d = pd.DataFrame(cube.reshape(n_mod * G, len(hist_names)), columns=hist_names)
    d.insert(0, "geoid", geo_rep)
    d.insert(0, "week_start", wk_rep)
    iso = d["week_start"].dt.isocalendar()
    d["calendar_year"] = d["week_start"].dt.year.astype(np.float32)
    d["calendar_month"] = d["week_start"].dt.month.astype(np.float32)
    d["iso_week"] = iso.week.astype(np.float32)
    d["week_of_year_sin"] = np.sin(2.0 * np.pi * iso.week.astype(float) / 52.1775).astype(np.float32)
    d["week_of_year_cos"] = np.cos(2.0 * np.pi * iso.week.astype(float) / 52.1775).astype(np.float32)
    for j_sp, col_sp in enumerate(spec.SPATIAL):
        d[col_sp] = np.tile(static_arr[:, j_sp], n_mod)
    d["target"] = mature_y_full[start_idx:].ravel().astype(np.int32)
    d["forecast_origin_local"] = d["week_start"].dt.tz_localize(TZ)
    d["usable_from_local"] = (d["week_start"] + pd.Timedelta(days=MATURITY_DAYS + 7)).dt.tz_localize(TZ)
    d["zero52"] = zero52.ravel()
    d["bin"] = np.digitize(d["total_rolling_mean_52"].to_numpy(), pm.DEFAULT_INTENSITY_BINS) - 1
    d["geo"] = np.tile(np.arange(G, dtype=np.int64), n_mod)

    # Parity check against L/results/processed/ on 2004-01-05..2024-06-24
    ref_f = pd.read_parquet(
        PROCESSED_DIR / spec.FILES[1],
        columns=["week_start", "geoid", "eligible_a", "total_lag_1", "total_rolling_mean_52"],
        filters=[("week_start", ">=", MODEL_START), ("week_start", "<=", BRIDGE_END)],
    )
    ref_f = ref_f.loc[ref_f["eligible_a"]].sort_values(["week_start", "geoid"], ignore_index=True)
    ref_l = pd.read_parquet(
        PROCESSED_DIR / spec.FILES[2],
        columns=["week_start", "geoid", "target_count_180d"],
        filters=[("week_start", ">=", MODEL_START), ("week_start", "<=", BRIDGE_END)],
    )
    ref_l = ref_l.loc[ref_l["geoid"].isin(id_set)].sort_values(["week_start", "geoid"], ignore_index=True)
    sub_d = d.loc[d["week_start"] <= BRIDGE_END]
    assert len(sub_d) == len(ref_f) == len(ref_l)
    np.testing.assert_array_equal(sub_d["target"].to_numpy(), ref_l["target_count_180d"].to_numpy(dtype=np.int32))
    np.testing.assert_allclose(sub_d["total_lag_1"].to_numpy(), ref_f["total_lag_1"].to_numpy(), atol=1e-5)
    np.testing.assert_allclose(sub_d["total_rolling_mean_52"].to_numpy(), ref_f["total_rolling_mean_52"].to_numpy(), atol=1e-5)

    # Build frozen S1(W_dist_decay) and M1 across full extended timeline
    s1_df = build_s1_features(d, weights_p9["W_dist_decay"], geoids)
    m1_df = build_m1_features(d, geoids)
    d = pd.concat([d, s1_df, m1_df], axis=1)

    print(
        f"  Extended panel built & verified against 2004-2024H1 processed parquet in {time.perf_counter() - t0:.2f}s "
        f"({n_mod} modeling weeks x {G} CBGs = {len(d):,} rows).",
        flush=True,
    )
    return dict(
        d=d,
        weeks_full=weeks_full,
        weeks_mod=weeks_mod,
        start_idx=start_idx,
        geoids=geoids,
        weights_p9=weights_p9,
        ev_mat=ev_mat,
        cum_counts=cum_counts,
        mature_y_full=mature_y_full,
        intensity_full=intensity_full,
        seq52_4=seq52_4,
        s0_cols=list(S0_TREE_COLS),
        s1_cols=list(S1_COLS),
        m1_cols=list(M1_COLS),
    )


def _build_extended_f4_and_delay_snapshots(pack: dict) -> tuple[np.ndarray, dict, dict]:
    """Build strictly leak-free quarterly D1_strat snapshots, F4 feature matrix [n_mod*G, 158], and blind rho_q."""
    from delay11 import effective, empirical
    from priors import dispersion, eb
    from rho_est_p11b import fit_beta_binomial_mle
    from features_p9 import build_m1_features, build_s1_features

    t0 = time.perf_counter()
    d = pack["d"]
    weeks_full = pack["weeks_full"]
    n_full = len(weeks_full)
    start_idx = pack["start_idx"]
    n_mod = n_full - start_idx
    geoids = pack["geoids"]
    ev_mat = pack["ev_mat"]
    intensity_full = pack["intensity_full"]
    bins_full = np.digitize(intensity_full, [0.25, 0.5, 1.0, 2.0])
    q_full = weeks_full.to_period("Q")

    # Mature 4-type x 7-weekday count tensor [n_full, G, 4, 7]
    shape_4d = (n_full, G, 4, 7)
    counts_4d = np.bincount(
        np.ravel_multi_index(
            (ev_mat["w"].to_numpy(), ev_mat["g"].to_numpy(), ev_mat["j"].to_numpy(), ev_mat["dow"].to_numpy()),
            shape_4d,
        ),
        minlength=int(np.prod(shape_4d)),
    ).reshape(shape_4d)
    y_mat_2d = counts_4d.sum(axis=(2, 3))

    # Quarterly strictly leak-free delay & prior snapshots (2003Q1..blind_end)
    snapshots = {}
    mu_p1_all = np.ones((n_full, G), dtype=np.float64)
    p_lag_52 = np.ones((n_full, G, 52), dtype=np.float32)
    pj_lags = {k: np.empty((n_full, G, 4), dtype=np.float32) for k in spec.LAGS}
    wt_all = np.empty((n_full, G, 4), dtype=np.float64)
    a1_all = np.empty((n_full, G), dtype=np.float64)
    lags_1_27 = list(range(1, 28))

    for q_per in q_full.unique():
        qs = str(q_per)
        wk = np.flatnonzero(q_full == q_per)
        t_q = int(wk[0])
        end_w = max(0, t_q - READY_WEEKS + 1)
        begin_w = max(0, end_w - 156)

        # Leak-free D1_strat on trailing 156 mature weeks (strictly R < W[t_q])
        sub_e = ev_mat.loc[(ev_mat["w"] >= begin_w) & (ev_mat["w"] < end_w) & (ev_mat["r"] < weeks_full[t_q])]
        _, d1 = empirical(sub_e, MATURITY_DAYS)

        # Leak-free prior weights (104w) & monthly seasonality (260w), matching phase11a/priors.py
        z = counts_4d[max(0, end_w - 104) : end_w].sum(axis=0).astype(np.float64)
        city = z.sum(axis=0) + 1.0
        w_q = z + 25.0 * city / city.sum()
        w_q /= w_q.sum(axis=(1, 2), keepdims=True)
        citymu = z.sum() / max(1, min(end_w, 104) * G) if end_w else 1.0
        p0 = (z.sum(axis=(1, 2)) + 4.0 * citymu) / (min(end_w, 104) + 4.0)
        city_ser = counts_4d[max(0, end_w - 260) : end_w].sum(axis=(1, 2, 3))
        months = weeks_full[max(0, end_w - 260) : end_w].month
        level = float(city_ser.mean()) if end_w else 1.0
        factor = np.array(
            [(city_ser[months == mo].sum() + 10.0 * level) / (level * ((months == mo).sum() + 10.0)) for mo in range(1, 13)]
        )
        p1 = p0[None, :] * factor[weeks_full[wk].month - 1, None]
        mu_p1_all[wk] = p1
        hist_sl = slice(max(0, end_w - 104), end_w)
        _, a1 = dispersion(y_mat_2d[hist_sl], mu_p1_all[hist_sl], bins_full[hist_sl])

        snapshots[qs] = dict(D1=d1, weights=w_q, wk=wk, bins=bins_full[wk], fit=t_q, end=end_w)

        # Effective completeness for lags 1..27
        eff_27 = effective(d1, np.repeat(np.arange(5), G), np.tile(w_q, (5, 1, 1)), lags_1_27)
        u_q = eff_27.reshape(5, G, 27, 4)[bins_full[wk], np.arange(G)]
        p_lag_52[wk, :, :27] = u_q.sum(axis=3).clip(0.0, 1.0)
        w_type = w_q.sum(axis=-1)
        wt_all[wk] = w_type[None, :, :]
        for k_lag in pj_lags:
            pj_lags[k_lag][wk] = u_q[:, :, k_lag - 1] if k_lag <= 27 else w_type[None, :, :]
        a1_all[wk] = a1[bins_full[wk]]

    # Build EB-corrected F2 histories & unc matrix across all modeling weeks (matching phase11a/downstream.py)
    curr_4 = np.zeros((n_full, G, 4), dtype=np.int16)
    delay_w = (ev_mat["age"].to_numpy() // 7) + 1
    f2_cols: dict[str, np.ndarray] = {}
    unc_cols: dict[str, np.ndarray] = {}
    sum_f2 = np.zeros((n_mod, G), dtype=np.float64)
    sq_f2 = np.zeros((n_mod, G), dtype=np.float64)
    sum_unc = np.zeros((n_mod, G), dtype=np.float64)

    for lag in range(1, 53):
        r_ev = ev_mat.loc[delay_w == lag]
        if len(r_ev):
            np.add.at(curr_4, (r_ev["w"].to_numpy(), r_ev["g"].to_numpy(), r_ev["j"].to_numpy()), 1)
        sl = slice(start_idx - lag, n_full - lag)
        prob = p_lag_52[sl, :, lag - 1].astype(np.float64)
        z4 = curr_4[sl].astype(np.float64)
        raw = z4.sum(axis=2)
        pred, v_unc, _, _ = eb(raw, prob, mu_p1_all[sl], a1_all[sl])
        if lag in spec.LAGS:
            typ = pj_lags[lag][sl].astype(np.float64)
            post = mu_p1_all[sl] * (1.0 + a1_all[sl] * raw) / (1.0 + a1_all[sl] * mu_p1_all[sl] * prob)
            missing = np.maximum(wt_all[sl] - typ, 0.0)
            ec = z4 + missing * post[..., None]
            f2_cols[f"total_lag_{lag}"] = pred.ravel().astype(np.float32)
            for j_c, cname in enumerate(["theft", "burglary", "auto_theft", "robbery"]):
                f2_cols[f"{cname}_lag_{lag}"] = ec[:, :, j_c].ravel().astype(np.float32)
            unc_cols[f"var_{lag}"] = v_unc.ravel().astype(np.float32)
            unc_cols[f"complete_{lag}"] = prob.ravel().astype(np.float32)
        sum_f2 += pred
        sq_f2 += pred * pred
        sum_unc += v_unc
        if lag in (4, 8, 13, 52):
            mean_f2 = sum_f2 / lag
            f2_cols[f"total_rolling_mean_{lag}"] = mean_f2.ravel().astype(np.float32)
            f2_cols[f"total_rolling_std_{lag}"] = np.sqrt(np.maximum(0.0, sq_f2 / lag - mean_f2 * mean_f2)).ravel().astype(np.float32)
            unc_cols[f"var_mean_{lag}"] = (sum_unc / (lag * lag)).ravel().astype(np.float32)

    f2_hist_df = pd.DataFrame(f2_cols)
    local_f2 = d[["geoid"] + pack["s0_cols"]].copy()
    local_f2[spec.HISTORY] = f2_hist_df[spec.HISTORY].to_numpy(dtype=np.float32)
    s1_f2 = build_s1_features(local_f2, pack["weights_p9"]["W_dist_decay"], geoids)
    m1_f2 = build_m1_features(local_f2, geoids)
    eb_add = pd.concat([local_f2[spec.HISTORY], s1_f2, m1_f2], axis=1)
    unc_df = pd.DataFrame(unc_cols)
    # Match exact column order of Phase 11A F4: [F0(75), eb_F2(65), unc(18)] = 158 cols
    f0_cols = pack["s0_cols"] + pack["s1_cols"] + pack["m1_cols"]
    unc_col_order = [c for lag in spec.LAGS for c in (f"var_{lag}", f"complete_{lag}")] + [f"var_mean_{w}" for w in (4, 8, 13, 52)]
    X_f4 = np.hstack(
        [
            d[f0_cols].to_numpy(dtype=np.float32),
            eb_add.to_numpy(dtype=np.float32),
            unc_df[unc_col_order].to_numpy(dtype=np.float32),
        ]
    )
    assert X_f4.shape == (len(d), 158) and np.isfinite(X_f4).all()

    # Estimate quarterly leak-free rho_q (week_cbg, D1_strat, lag_1, trailing 156 mature weeks) for blind quarters
    rho_map = {}
    for qs, snap in snapshots.items():
        if pd.Period(qs, freq="Q") < pd.Period("2024Q3", freq="Q"):
            continue
        t_q = int(snap["fit"])
        end_w = int(snap["end"])
        begin_w = max(0, end_w - 156)
        sub_e = ev_mat.loc[(ev_mat["w"] >= begin_w) & (ev_mat["w"] < end_w) & (ev_mat["r"] < weeks_full[t_q])]
        nw_h = end_w - begin_w
        w_vals = sub_e["w"].to_numpy() - begin_w
        g_vals = sub_e["g"].to_numpy()
        n_wg = np.zeros((nw_h, G), dtype=np.int32)
        np.add.at(n_wg, (w_vals, g_vals), 1)
        vis1 = sub_e["age"].to_numpy() < 7
        k_wg = np.zeros((nw_h, G), dtype=np.int32)
        np.add.at(k_wg, (w_vals[vis1], g_vals[vis1]), 1)
        m_eff = effective(
            snap["D1"], np.repeat(np.arange(5), G), np.tile(snap["weights"], (5, 1, 1)), [1]
        ).reshape(5, G, 1, 4).sum(3).clip(1e-6, 1.0 - 1e-9)
        p_wg = m_eff[bins_full[begin_w:end_w], np.arange(G)[None, :], 0]
        mask = n_wg >= 2
        rho_mle, _ = fit_beta_binomial_mle(k_wg[mask], n_wg[mask], p_wg[mask])
        rho_map[qs] = float(rho_mle)

    print(f"  Built extended F4 matrix (158 cols) & blind rho_q in {time.perf_counter() - t0:.2f}s.", flush=True)
    return X_f4, snapshots, rho_map


def run_unseal(resume: bool = True) -> None:
    """Phase 13B (--unseal): Execute frozen out-of-time quarterly expanding-window blind test (2024-07-01+)."""
    assert PREREG_PATH.exists(), f"Missing {PREREG_PATH}. Run --freeze first!"
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    w_star = float(prereg["r6_mixture_freeze"]["w_star"])
    blind_qs = [q["quarter"] for q in prereg["blind_schedule"]["quarters"]]
    n_blind_weeks = int(prereg["blind_schedule"]["total_weeks"])
    n_blind_rows = int(prereg["blind_schedule"]["total_rows"])

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    print(f"=== Phase 13B (--unseal, resume={resume}): Running Frozen R0-R6 on {len(blind_qs)} Blind Quarters ({n_blind_weeks}w, {n_blind_rows:,} rows) ===", flush=True)

    # Imports from frozen Phase 9/10B/11B/12 modules (read-only)
    from train_p9 import CFG as P9_CFG
    import engine as p10b_engine
    from panel import COLS as P10B_COLS, CFG as P10B_CFG
    from run_p11b import fit_and_predict_xgb, build_training_slice
    from data_p12 import (
        DISP_LOCAL_COLS,
        DISP_LOG1P_MASK,
        LOCAL_LOG1P_MASK,
        LOCAL_NODE_COLS,
        SEQ_LEN,
        _apply_log1p_cols,
        build_graphs,
        compute_rolling_similarity,
    )
    from model_p12 import AdaptiveSTGNN
    from run_p12 import TRAIN_CFG as P12_CFG, _standardize_tensor_on_gpu, set_seed
    from nb import nb2

    # 1. Build leak-free extended panel & features
    pack = _build_extended_events_and_panel(prereg)
    d = pack["d"]
    weeks_full = pack["weeks_full"]
    weeks_mod = pack["weeks_mod"]
    start_idx = pack["start_idx"]
    geoids = pack["geoids"]
    f0_cols = pack["s0_cols"] + pack["s1_cols"] + pack["m1_cols"]
    X_f0 = d[f0_cols].to_numpy(dtype=np.float32)

    # 2. Leak-free expanding-window XGBoost OOF for 2023Q1..blind_end (needed for 52w OOF dispersion + R0 blind means)
    print("\n=== Step 1: Expanding-Window XGBoost OOF (2023Q1..2026Q2) & R0 (Global NB) ===", flush=True)
    q_mod = d["week_start"].dt.to_period("Q")
    oof_quarters = [str(qp) for qp in q_mod.unique() if qp >= pd.Period("2023Q1", freq="Q")]
    mu_oof_col = np.full(len(d), np.nan, dtype=np.float64)

    with threadpool_limits(6):
        for qs in oof_quarters:
            b_mask = (q_mod == pd.Period(qs, freq="Q")).to_numpy()
            b_idx = np.flatnonzero(b_mask)
            cpath = CACHE_DIR / f"R0_xgb_{qs}.npz"
            if resume and cpath.exists():
                with np.load(cpath) as z:
                    mu_q = z["mu"].astype(np.float64)
            else:
                t_fit = d["week_start"].iloc[b_idx[0]]
                fit_orig = d["forecast_origin_local"].iloc[b_idx[0]]
                a_df = spec.training_rows(d, t_fit)
                assert a_df["usable_from_local"].max() <= fit_orig
                a_idx = a_df.index.to_numpy()
                model = xgb.XGBRegressor(**P9_CFG["xgb"]).fit(X_f0[a_idx], d["target"].iloc[a_idx].to_numpy())
                mu_q = model.predict(X_f0[b_idx]).astype(np.float64)
                assert np.isfinite(mu_q).all() and mu_q.min() > 0
                atomic_savez_compressed(cpath, mu=mu_q)
                print(f"  XGB OOF/R0 {qs}: n_tr={len(a_idx):,}, n_te={len(b_idx):,}", flush=True)
            mu_oof_col[b_idx] = mu_q

    d["mu_oof"] = mu_oof_col
    d["mu"] = mu_oof_col

    # Blind-test slice metadata
    blind_mask = (d["week_start"] >= BLIND_START).to_numpy()
    blind_df = d.loc[blind_mask, ["week_start", "geoid", "target", "total_rolling_mean_4", "bin"]].reset_index(drop=True)
    blind_df["quarter"] = blind_df["week_start"].dt.to_period("Q").astype(str)
    assert len(blind_df) == n_blind_rows
    y_blind = blind_df["target"].to_numpy(dtype=np.float64)

    # Storage for all blind predictions
    r0_mu = np.empty(n_blind_rows, dtype=np.float64)
    r0_alpha = np.empty(n_blind_rows, dtype=np.float64)
    r1_alpha = np.empty(n_blind_rows, dtype=np.float64)
    r2_alphas = np.empty((3, n_blind_rows), dtype=np.float64)
    r3_mu = np.empty(n_blind_rows, dtype=np.float64)
    r4_mu = np.empty(n_blind_rows, dtype=np.float64)
    r5_mus = np.empty((3, n_blind_rows), dtype=np.float64)
    r5_alphas = np.empty((3, n_blind_rows), dtype=np.float64)

    # 3. R0 Global alpha, R1 Linear NB (Phase 10B D), R2 Dynamic NB E3 (3 seeds)
    # Match phase10b/run.py: phase10b/engine.py captures CUDA Graphs via cg.capture_begin(),
    # which requires a non-default CUDA stream; keep dataset/linear/fit on that stream and sync on exit.
    print("\n=== Step 2: R0 (Global alpha), R1 (Linear NB D), R2 (Dynamic NB E3 x 3 seeds) ===", flush=True)
    alpha_q_map = {}
    p10b_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
    if p10b_stream is not None:
        p10b_stream.wait_stream(torch.cuda.current_stream())
    stream_ctx = torch.cuda.stream(p10b_stream) if p10b_stream is not None else contextlib.nullcontext()
    try:
        with stream_ctx:
            for qs in blind_qs:
                b_df = d.loc[q_mod == pd.Period(qs, freq="Q")]
                val_pos = np.flatnonzero(blind_df["quarter"].values == qs)
                t_fit = b_df["week_start"].min()
                fit_orig = b_df["forecast_origin_local"].min()
                a_df = spec.training_rows(d, t_fit)
                c_df = a_df.tail(52 * G).copy()
                assert len(c_df) == 52 * G and c_df["mu_oof"].notna().all() and c_df["usable_from_local"].max() <= fit_orig

                # R0 global alpha
                res_a = solve_alpha_profile(c_df["target"].to_numpy(float), c_df["mu_oof"].to_numpy(float))
                assert res_a["converged"]
                a_q = float(res_a["alpha"])
                alpha_q_map[qs] = a_q
                r0_mu[val_pos] = b_df["mu_oof"].to_numpy(float)
                r0_alpha[val_pos] = a_q

                # R1: Phase 10B D (Linear NB)
                cpath_r1 = CACHE_DIR / f"R1_{qs}.npz"
                if resume and cpath_r1.exists():
                    r1_alpha[val_pos] = np.load(cpath_r1)["alpha"]
                else:
                    data_d, _ = p10b_engine.dataset(c_df, b_df, P10B_COLS["D"], fixed=True)
                    _, pred_d, _, _ = p10b_engine.linear(data_d)
                    atomic_savez_compressed(cpath_r1, mu=pred_d[:, 0], alpha=pred_d[:, 1])
                    r1_alpha[val_pos] = pred_d[:, 1]

                # R2: Phase 10B E3 (3 seeds)
                data_e3 = None
                for s_idx, sd in enumerate(SEEDS):
                    cpath_r2 = CACHE_DIR / f"R2_{qs}_s{sd}.npz"
                    if resume and cpath_r2.exists():
                        r2_alphas[s_idx, val_pos] = np.load(cpath_r2)["alpha"]
                    else:
                        if data_e3 is None:
                            data_e3, _ = p10b_engine.dataset(c_df, b_df, P10B_COLS["E3"], fixed=True)
                        _, pred_e3, _, _ = p10b_engine.fit(
                            data_e3, "E3", sd, P10B_CFG["fixed_epochs"], P10B_CFG["fixed_lr"]
                        )
                        atomic_savez_compressed(cpath_r2, mu=pred_e3[:, 0], alpha=pred_e3[:, 1])
                        r2_alphas[s_idx, val_pos] = pred_e3[:, 1]
                print(f"  {qs}: R0 alpha_q={a_q:.5f} | R1 & R2 (3 seeds) done", flush=True)
    finally:
        if p10b_stream is not None:
            p10b_stream.synchronize()

    # 4. R3 (XGB F4+B0_NB2) & R4 (XGB F4+B5)
    print("\n=== Step 3: R3 (XGB F4+B0_NB2) & R4 (XGB F4+B5) ===", flush=True)
    X_f4, snapshots, rho_map = _build_extended_f4_and_delay_snapshots(pack)
    bins_full = np.digitize(pack["intensity_full"], [0.25, 0.5, 1.0, 2.0])
    for qs in blind_qs:
        b_idx = np.flatnonzero((q_mod == pd.Period(qs, freq="Q")).to_numpy())
        val_pos = np.flatnonzero(blind_df["quarter"].values == qs)
        t_q = int(snapshots[qs]["fit"])
        a_q = alpha_q_map[qs]
        rho_q = rho_map[qs]

        for r_code, m_type, include_imm, out_arr in [
            ("R3", "B0_NB2", False, r3_mu),
            ("R4", "B5", True, r4_mu),
        ]:
            cpath = CACHE_DIR / f"{r_code}_{qs}.npz"
            if resume and cpath.exists():
                out_arr[val_pos] = np.load(cpath)["mu"]
                continue
            t0_q = time.perf_counter()
            sl = build_training_slice(
                t_q, pack["cum_counts"], pack["mature_y_full"], snapshots[qs], bins_full, include_immature=include_imm, min_age=1
            )
            mu_q, _ = fit_and_predict_xgb(
                X_f4[sl["idx"]], sl["y"], sl["p"], sl["is_imm"], X_f4[b_idx],
                model_type=m_type, alpha_q=a_q, rho_q=rho_q,
            )
            atomic_savez_compressed(cpath, mu=mu_q, alpha_q=np.array([a_q]), rho_q=np.array([rho_q]))
            out_arr[val_pos] = mu_q
            print(f"  {r_code} ({m_type}) {qs}: n_tr={len(sl['idx']):,} (imm={int(sl['is_imm'].sum()):,}) rho={rho_q:.4f} ({time.perf_counter()-t0_q:.2f}s)", flush=True)
    del X_f4
    gc.collect()

    # 5. R5 (ST-GNN G4, 3 seeds)
    print("\n=== Step 4: R5 (ST-GNN G4, 8 quarters x 3 seeds) ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_mod = len(weeks_mod)
    seq52_tot = pack["seq52_4"].sum(axis=-1)  # [n_mod, G, 52]
    x_seq_np = np.log1p(
        np.concatenate([seq52_tot[:, :, -SEQ_LEN:, None], pack["seq52_4"][:, :, -SEQ_LEN:, :]], axis=-1)
    ).astype(np.float32)
    x_node_np = _apply_log1p_cols(
        d[LOCAL_NODE_COLS].to_numpy(dtype=np.float32).reshape(n_mod, G, len(LOCAL_NODE_COLS)),
        LOCAL_LOG1P_MASK,
    )
    x_disp_np = _apply_log1p_cols(
        d[DISP_LOCAL_COLS].to_numpy(dtype=np.float32).reshape(n_mod, G, len(DISP_LOCAL_COLS)),
        DISP_LOG1P_MASK,
    )
    y_mod_np = d["target"].to_numpy(dtype=np.float32).reshape(n_mod, G)
    graph_real, _ = build_graphs(geoids)
    sim_real_np = compute_rolling_similarity(np.log1p(seq52_tot), graph_real.nbr_idx, graph_real.nbr_mask)

    y_gpu = torch.as_tensor(y_mod_np, dtype=torch.float32, device=device)
    x_seq_gpu = torch.as_tensor(x_seq_np, dtype=torch.float32, device=device)
    x_node_gpu = torch.as_tensor(x_node_np, dtype=torch.float32, device=device)
    x_disp_gpu = torch.as_tensor(x_disp_np, dtype=torch.float32, device=device)
    nbr_idx_t = torch.as_tensor(graph_real.nbr_idx, dtype=torch.long, device=device)
    nbr_mask_t = torch.as_tensor(graph_real.nbr_mask, dtype=torch.bool, device=device)
    has_nbr_t = torch.as_tensor(graph_real.has_nbr, dtype=torch.bool, device=device)
    nbr_dist_t = torch.as_tensor(graph_real.nbr_dist, dtype=torch.float32, device=device)
    nbr_sim_t = torch.as_tensor(sim_real_np, dtype=torch.float32, device=device)
    week_to_idx = {w: i for i, w in enumerate(weeks_mod)}

    for qs in blind_qs:
        b_df = d.loc[q_mod == pd.Period(qs, freq="Q")]
        val_pos = np.flatnonzero(blind_df["quarter"].values == qs)
        a_df = spec.training_rows(d, b_df["week_start"].min())
        h_df = a_df.loc[a_df["week_start"] > a_df["week_start"].max() - pd.Timedelta(weeks=13)]
        tr_df = spec.training_rows(a_df, h_df["week_start"].min())
        assert len(h_df) == 13 * G and tr_df["usable_from_local"].max() <= h_df["forecast_origin_local"].min()

        tr_w = torch.as_tensor([week_to_idx[w] for w in sorted(tr_df["week_start"].unique())], dtype=torch.long, device=device)
        h_w = torch.as_tensor([week_to_idx[w] for w in sorted(h_df["week_start"].unique())], dtype=torch.long, device=device)
        b_w = torch.as_tensor([week_to_idx[w] for w in sorted(b_df["week_start"].unique())], dtype=torch.long, device=device)
        as_of_idx = int(b_w[0].item())
        log_alpha_base = float(math.log(max(alpha_q_map[qs], 1e-4)))

        x_seq_std = _standardize_tensor_on_gpu(x_seq_gpu, tr_w)
        x_node_std = _standardize_tensor_on_gpu(x_node_gpu, tr_w)
        x_disp_std = _standardize_tensor_on_gpu(x_disp_gpu, tr_w)
        init_log_mu = float(math.log(max(float(y_gpu[tr_w].mean().item()), 1e-4)))

        for s_idx, sd in enumerate(SEEDS):
            cpath = CACHE_DIR / f"R5_{qs}_s{sd}.npz"
            if resume and cpath.exists():
                with np.load(cpath) as z:
                    r5_mus[s_idx, val_pos] = z["mu"].ravel()
                    r5_alphas[s_idx, val_pos] = z["alpha"].ravel()
                continue

            t0_s = time.perf_counter()
            set_seed(sd)
            model = AdaptiveSTGNN(
                arch="G4",
                seq_channels=int(x_seq_std.shape[-1]),
                node_dim=int(x_node_std.shape[-1]),
                disp_dim=int(x_disp_std.shape[-1]),
                n_nodes=G,
                emb_dim=P12_CFG["emb_dim"],
                gru_hidden=P12_CFG["gru_hidden"],
                d_model=P12_CFG["d_model"],
                n_heads=P12_CFG["n_heads"],
                dropout=P12_CFG["dropout"],
                init_log_mu=init_log_mu,
            ).to(device)
            opt = torch.optim.AdamW(
                model.param_groups(lr=P12_CFG["lr"], wd_backbone=P12_CFG["wd_backbone"], wd_disp=P12_CFG["wd_disp"]),
                fused=(device.type == "cuda"),
            )
            gen = torch.Generator(device=device)
            gen.manual_seed(sd * 1009 + as_of_idx)
            n_tr = int(tr_w.shape[0])
            best_val = float("inf")
            best_ep = 0
            best_state = copy.deepcopy(model.state_dict())
            wait = 0

            def _fwd(w_ix: torch.Tensor):
                return model(
                    x_seq=x_seq_std[w_ix], x_node=x_node_std[w_ix], x_disp=x_disp_std[w_ix],
                    log_alpha_base=log_alpha_base, nbr_idx=nbr_idx_t, nbr_mask=nbr_mask_t,
                    has_nbr=has_nbr_t, nbr_dist=nbr_dist_t, nbr_sim=nbr_sim_t[w_ix],
                )

            for ep in range(1, P12_CFG["max_epochs"] + 1):
                model.train()
                perm = torch.randperm(n_tr, generator=gen, device=device)
                for st in range(0, n_tr, P12_CFG["batch_weeks"]):
                    wb = tr_w[perm[st : st + P12_CFG["batch_weeks"]]]
                    opt.zero_grad(set_to_none=True)
                    out = _fwd(wb)
                    loss = nb2(y_gpu[wb], out.mu, out.alpha, reduction="mean", precision=torch.float64)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), P12_CFG["grad_clip"])
                    opt.step()
                model.eval()
                with torch.no_grad():
                    oh = _fwd(h_w)
                    vloss = float(nb2(y_gpu[h_w], oh.mu, oh.alpha, reduction="mean", precision=torch.float64).item())
                if vloss < best_val - P12_CFG["min_delta"]:
                    best_val = vloss
                    best_ep = ep
                    best_state = copy.deepcopy(model.state_dict())
                    wait = 0
                else:
                    wait += 1
                    if wait >= P12_CFG["patience"]:
                        break

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                ob = _fwd(b_w)
            mu_np = ob.mu.detach().cpu().numpy().astype(np.float64)
            al_np = ob.alpha.detach().cpu().numpy().astype(np.float64)
            gate_np = ob.gate.detach().mean(dim=-1).cpu().numpy().astype(np.float32)
            sp = model.get_spatial_params()
            atomic_savez_compressed(
                cpath,
                mu=mu_np, alpha=al_np, gate_mean=gate_np,
                beta=np.array([sp.get("beta", np.nan)]), gamma=np.array([sp.get("gamma", np.nan)]),
                best_epoch=np.array([best_ep], dtype=np.int32),
                train_seconds=np.array([time.perf_counter() - t0_s]),
            )
            r5_mus[s_idx, val_pos] = mu_np.ravel()
            r5_alphas[s_idx, val_pos] = al_np.ravel()
            print(f"  R5 G4 {qs} seed={sd}: best_ep={best_ep} val_nll={best_val:.5f} ({time.perf_counter()-t0_s:.1f}s)", flush=True)

    # 6. Exact Evaluation of R0-R6 + Four-week Mean on Blind Test (frozen w*)
    print("\n=== Step 5: Unified Blind-Test Evaluation & Paired Block Bootstrap (5,000 draws) ===", flush=True)
    r2_mus = np.broadcast_to(r0_mu[None, :], (3, n_blind_rows)).copy()
    r6_mus = np.concatenate([r2_mus, r5_mus], axis=0)
    r6_alphas = np.concatenate([r2_alphas, r5_alphas], axis=0)
    r6_weights = [w_star / 3.0] * 3 + [(1.0 - w_star) / 3.0] * 3

    model_specs = {
        "R0": (r0_mu[None, :], r0_alpha[None, :], [1.0]),
        "R1": (r0_mu[None, :], r1_alpha[None, :], [1.0]),
        "R2": (r2_mus, r2_alphas, [1.0 / 3.0] * 3),
        "R3": (r3_mu[None, :], r0_alpha[None, :], [1.0]),
        "R4": (r4_mu[None, :], r0_alpha[None, :], [1.0]),
        "R5": (r5_mus, r5_alphas, [1.0 / 3.0] * 3),
        "R6": (r6_mus, r6_alphas, r6_weights),
    }

    scorecard_rows = []
    q_diag_rows = []
    per_by_model = {}
    pred_cols: dict[str, np.ndarray] = {
        "week_start": blind_df["week_start"].to_numpy(),
        "geoid": blind_df["geoid"].to_numpy(),
        "quarter": blind_df["quarter"].to_numpy(),
        "target": y_blind,
        "global_alpha": r0_alpha,
        "FourWeekMean_mu": blind_df["total_rolling_mean_4"].to_numpy(dtype=np.float64),
    }

    for code, (ms, als, ws) in model_specs.items():
        per, summ = evaluate_exact_mixture(y_blind, ms, als, ws, seed=SEED, use_cuda=torch.cuda.is_available())
        per_by_model[code] = per
        row = dict(era="blind_2024_2026", model=code, label=MODEL_META[code]["label"], **summ)
        if code in ("R2", "R5"):
            s_nlls, s_rpss = [], []
            for s_idx in range(3):
                _, s_sum = evaluate_exact_mixture(y_blind, ms[s_idx], als[s_idx], [1.0], seed=SEED, use_cuda=torch.cuda.is_available())
                s_nlls.append(s_sum["mean_nll"])
                s_rpss.append(s_sum["discrete_rps"])
            row["seed_mean_nll_ref"] = float(np.mean(s_nlls))
            row["seed_mean_rps_ref"] = float(np.mean(s_rpss))
        else:
            row["seed_mean_nll_ref"] = np.nan
            row["seed_mean_rps_ref"] = np.nan
        scorecard_rows.append(row)

        pred_cols[f"{code}_mu"] = per["mu"]
        pred_cols[f"{code}_var"] = per["var"]
        pred_cols[f"{code}_nll"] = per["nll"]
        pred_cols[f"{code}_rps"] = per["rps"]
        pred_cols[f"{code}_p0"] = per["p0"]
        pred_cols[f"{code}_pit"] = per["pit"]

        ranks = ranking_masks(per["mu"])
        for qs in blind_qs:
            q_idx = np.flatnonzero(blind_df["quarter"].values == qs)
            qsumm = summarize_per_sample(per, q_idx, ranks)
            q_diag_rows.append(dict(section="quarter", model=code, group=qs, **qsumm))
        # PIT 20-bin histogram
        counts, edges = np.histogram(per["pit"], bins=np.linspace(0.0, 1.0, 21))
        for bi in range(20):
            q_diag_rows.append(
                dict(
                    section="pit_hist",
                    model=code,
                    group=f"bin_{bi:02d}",
                    n=int(counts[bi]),
                    mean_y=float(edges[bi]),
                    mean_mu=float(edges[bi + 1]),
                    mean_nll=float(20.0 * counts[bi] / len(per["pit"])),
                )
            )

    # Four-week Mean anchor
    per_fwm, fwm_summ = evaluate_point_anchor(y_blind, blind_df["total_rolling_mean_4"].to_numpy(dtype=np.float64))
    scorecard_rows.append(
        dict(
            era="blind_2024_2026",
            model="FourWeekMean",
            label="Four-week Mean (Point Anchor)",
            **fwm_summ,
            max_k_used=0,
            max_tail_prob=np.nan,
            seed_mean_nll_ref=np.nan,
            seed_mean_rps_ref=np.nan,
        )
    )
    ranks_fwm = ranking_masks(per_fwm["mu"])
    for qs in blind_qs:
        q_idx = np.flatnonzero(blind_df["quarter"].values == qs)
        q_diag_rows.append(dict(section="quarter", model="FourWeekMean", group=qs, **summarize_per_sample(per_fwm, q_idx, ranks_fwm)))

    blind_metrics_df = pd.DataFrame(scorecard_rows)
    atomic_write_csv(blind_metrics_df, O / "probabilistic_metrics_p13_blind.csv")
    atomic_write_csv(pd.DataFrame(q_diag_rows), O / "quarterly_diagnostics_p13_blind.csv")

    boot_blind_df = run_paired_bootstrap(
        per_by_model, n_weeks=n_blind_weeks, comparisons=PRIMARY_COMPARISONS, blocks=(13, 4, 26), draws=5000, seed=SEED
    )
    atomic_write_csv(boot_blind_df, O / "bootstrap_results_p13_blind.csv")

    # Cross-era comparison (2017-2019 validation vs 2024+ blind test)
    hist_df = pd.read_csv(HIST_SCORECARD_PATH)
    cross_df = pd.concat([hist_df, blind_metrics_df], ignore_index=True)
    atomic_write_csv(cross_df, O / "cross_era_comparison_p13.csv")

    pd.DataFrame(pred_cols).to_parquet(O / "validation_predictions_p13_blind.parquet", compression="zstd", index=False)

    show_cols = ["model", "mean_nll", "discrete_rps", "rmse", "mae", "mean_bias", "zero_bias", "pit_ks", "cov90"]
    print("\n=== Blind Test 2024-2026 Unified Scorecard ===", flush=True)
    print(blind_metrics_df[show_cols].to_string(index=False), flush=True)
    print("\n=== Blind Test 13w Primary Bootstrap (5,000 draws) ===", flush=True)
    bp = boot_blind_df[(boot_blind_df["block"] == 13) & (boot_blind_df["tier"] == "primary") & (boot_blind_df["metric"].isin(["nll", "rps"]))]
    print(bp[["comparison", "metric", "delta", "ci_lower", "ci_upper", "excludes_zero"]].to_string(index=False), flush=True)
    print(f"\nPhase 13B (--unseal) completed in {(time.perf_counter() - t_all) / 60.0:.2f} min.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Phase 13 Pre-registered Out-of-Time Blind Test")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true", help="Phase 13A: metadata gate + R6 w* freeze (zero blind data access)")
    group.add_argument("--unseal", action="store_true", help="Phase 13B: execute frozen blind test (requires user approval)")
    parser.add_argument("--resume", action="store_true", help="Reuse atomic checkpoints in cache/ during --unseal")
    args = parser.parse_args()

    if args.freeze:
        run_freeze()
    elif args.unseal:
        run_unseal(resume=args.resume)


if __name__ == "__main__":
    main()
