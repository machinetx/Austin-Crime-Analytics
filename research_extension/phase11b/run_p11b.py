"""Phase 11B Core Experiment Runner: B0-B6 (XGBoost & PyTorch MLP), Ablations, Locked Sensitivity & Evaluation.

Supports --resume checkpoint caching at (track, model, quarter[, seed]) granularity.
Strictly enforces:
  - Train-Serve Consistency: X(w) uses decision-time as-of features at t = w.
  - Zero future leakage: immature targets y_obs(w) use only reports R < as_of, paired with
    leak-free p_hat_q(w, g) and rho_q from mature history prior to as_of.
  - XGBoost base_margin hygiene: train with base_margin = log(p) (filtering p <= 0),
    predict mature expectation explicitly with base_margin = np.zeros(N_test).
  - Never modifies Phase 1-11A files or touches 2024-07-01+ holdout.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn

from common_p11b import (
    CACHE_DIR,
    G,
    GEOIDS,
    N_WEEKS,
    O,
    P9,
    P10A,
    P10B,
    P11A,
    READY_WEEKS,
    SEEDS,
    START_IDX,
    VAL_IDX,
    VAL_QUARTERS,
    WEEKS,
    full_prob_scorecard,
    load_bootstrap_indices,
    load_p11a_events,
    load_p11a_intensity,
    load_p11a_params,
    ranking_masks,
    save_csv,
    summarize_scorecard,
)
from base11 import groups, mature
from delay11 import effective
from nb import Heads, _correction, _scaled_log, nb2
from nb_solver import nb2_loglik_elements, solve_alpha_profile
from panel import NEURAL, get_panel
from quadrature_p11b import (
    alpha_eff_moment_matching,
    beta_nb2_loss_grad_hess_wrt_f,
    precompute_beta_quadrature_table,
)
from train_d import EarlyStopper, scale_float64_centered
import train_p9 as p9

XGB_CACHE = CACHE_DIR / "xgb"
MLP_CACHE = CACHE_DIR / "mlp"
ABL_CACHE = CACHE_DIR / "ablations"
for _d in (XGB_CACHE, MLP_CACHE, ABL_CACHE):
    _d.mkdir(parents=True, exist_ok=True)


def atomic_savez_compressed(path: Path, **arrays) -> None:
    """Write .npz atomically via temp file + fsync + os.replace to prevent partial/corrupt caches."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_booster(bst: xgb.Booster, path: Path) -> None:
    """Write XGBoost .ubj booster atomically via temp file + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        bst.save_model(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def verify_npz_cache_dir(
    cache_dir: Path,
    required_keys: tuple[str, ...],
    quarantine_corrupt: bool = True,
) -> dict:
    """Validate cached .npz files before --resume; quarantine only corrupt files, never touch valid ones."""
    cache_dir = Path(cache_dir)
    # Clean up any leftover temp files from interrupted atomic writes
    for tmp in cache_dir.glob("*.tmp.npz"):
        tmp.unlink(missing_ok=True)

    files = sorted(cache_dir.glob("*.npz"), key=lambda p: p.stat().st_mtime)
    corrupted = []
    for fpath in files:
        try:
            with np.load(fpath) as z:
                for k in required_keys:
                    if k not in z.files:
                        raise ValueError(f"missing key '{k}'")
                    arr = z[k]
                    if arr.size == 0 or not np.isfinite(arr).all():
                        raise ValueError(f"empty or non-finite '{k}'")
                if "mu" in required_keys and float(np.min(z["mu"])) <= 0.0:
                    raise ValueError("non-positive mu")
                if "alpha" in required_keys and float(np.min(z["alpha"])) < 0.0:
                    raise ValueError("negative alpha")
        except Exception as exc:
            corrupted.append((fpath.name, str(exc)))
            if quarantine_corrupt:
                bad_path = fpath.with_suffix(".npz.corrupt")
                os.replace(fpath, bad_path)

    latest_name = files[-1].name if files else None
    latest_ok = latest_name is not None and all(name != latest_name for name, _ in corrupted)
    return dict(
        dir=str(cache_dir),
        total_checked=len(files),
        valid=len(files) - len(corrupted),
        corrupted=corrupted,
        latest_file=latest_name,
        latest_ok=latest_ok,
    )

N_QUAD_B6 = 32  # Selected from Step 2 quadrature benchmark (machine precision ~1e-14, ~35ms/10k)

XGB_BASE_PARAMS = dict(
    max_depth=4,
    learning_rate=0.08,
    tree_method="hist",
    nthread=6,
    seed=42,
    base_score=0.0,  # margin-space 0 for custom objectives (exp(0)=1); count:poisson uses 1.0 below
)
NUM_BOOST_ROUND = 120


# =============================================================================
# 1. Exact Zero-Leakage Cumulative Counts & Completeness Probabilities
# =============================================================================
def build_observed_count_tensor(events_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build:
      - cum_by_lag: shape (27, N_WEEKS, G), int16 where cum_by_lag[k, w, g] is the count of
        events in week w, CBG g with delay >= 0, age <= 186, and visible by age k weeks
        (i.e. age < 7*k, equivalently R < W[w + k]). For k=0 it is 0; for k=27 it is mature 180d.
      - mature_y: shape (N_WEEKS, G), int32 (= cum_by_lag[27] or exact age <= 186 count).
    """
    e = mature(events_df, 180)
    # age = delay + dow in [0, 186]; lag_first_visible = age // 7 + 1 in [1, 27]
    lag_vis = (e["age"].to_numpy() // 7) + 1
    w_arr = e["w"].to_numpy()
    g_arr = e["g"].to_numpy()

    inc = np.zeros((28, N_WEEKS, G), dtype=np.int16)
    np.add.at(inc, (lag_vis, w_arr, g_arr), 1)
    cum = np.cumsum(inc, axis=0)  # cum[k] = sum_{l=1..k} inc[l], so cum[27] == mature 180d
    return cum, cum[27].astype(np.int32)


def compute_immature_p_for_asof(
    snapshot: dict,
    bins_all: np.ndarray,
    t_asof: int,
    min_age: int = 1,
    max_imm_age: int = READY_WEEKS - 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free completeness probabilities p_hat(w, g) for immature weeks
    w in [t_asof - max_imm_age, t_asof - min_age] using snapshot fitted strictly at t_asof.

    Returns (w_indices, p_mat of shape (len(w_indices), G)).
    """
    lags = list(range(min_age, max_imm_age + 1))
    # w_indices in chronological order: oldest immature (t_asof - max_imm_age) to newest (t_asof - min_age)
    w_indices = np.arange(t_asof - max_imm_age, t_asof - min_age + 1, dtype=np.int64)
    # Map each w to its lag = t_asof - w
    weights_q = snapshot["weights"]  # (G, 4, 7)
    # Compute effective probability matrix across all 5 intensity bins and lags 1..26
    eff = effective(
        snapshot["D1"],
        np.repeat(np.arange(5), G),
        np.tile(weights_q, (5, 1, 1)),
        lags,
    ).reshape(5, G, len(lags), 4).sum(3).clip(0.0, 1.0)
    # eff[bin, g, lag_pos] where lag_pos corresponds to lags[lag_pos]
    p_mat = np.empty((len(w_indices), G), dtype=np.float64)
    for pos, w in enumerate(w_indices):
        lag = t_asof - int(w)
        lag_pos = lag - min_age
        p_mat[pos] = eff[bins_all[w], np.arange(G), lag_pos]
    return w_indices, p_mat


def build_training_slice(
    t_asof: int,
    cum_counts: np.ndarray,
    mature_y: np.ndarray,
    snapshot: dict,
    bins_all: np.ndarray,
    include_immature: bool,
    min_age: int = 1,
) -> dict:
    """Return row indices into panel d (which starts at START_IDX=52), y_obs, p, is_immature.

    Panel d has weeks START_IDX..N_WEEKS-1, sorted by (week_start, geoid), so week w occupies
    panel rows [(w - START_IDX)*G : (w - START_IDX + 1)*G].
    """
    end_mat = t_asof - READY_WEEKS  # inclusive last mature week index
    assert end_mat >= START_IDX
    mat_w = np.arange(START_IDX, end_mat + 1, dtype=np.int64)
    n_mat_rows = len(mat_w) * G
    mat_panel_start = (START_IDX - START_IDX) * G
    mat_panel_end = (end_mat - START_IDX + 1) * G
    idx_mat = np.arange(mat_panel_start, mat_panel_end, dtype=np.int64)
    y_mat = mature_y[mat_w].ravel().astype(np.float64)
    p_mat = np.ones(n_mat_rows, dtype=np.float64)
    imm_flag_mat = np.zeros(n_mat_rows, dtype=bool)

    if not include_immature:
        return dict(idx=idx_mat, y=y_mat, p=p_mat, is_imm=imm_flag_mat)

    imm_w, imm_p = compute_immature_p_for_asof(snapshot, bins_all, t_asof, min_age=min_age)
    imm_idx_list = []
    imm_y_list = []
    for pos, w in enumerate(imm_w):
        lag = t_asof - int(w)
        assert 1 <= lag <= 26
        r0 = (int(w) - START_IDX) * G
        imm_idx_list.append(np.arange(r0, r0 + G, dtype=np.int64))
        imm_y_list.append(cum_counts[lag, int(w)].astype(np.float64))

    idx_imm = np.concatenate(imm_idx_list)
    y_imm = np.concatenate(imm_y_list)
    p_imm = imm_p.ravel()
    imm_flag_imm = np.ones(len(idx_imm), dtype=bool)

    return dict(
        idx=np.concatenate([idx_mat, idx_imm]),
        y=np.concatenate([y_mat, y_imm]),
        p=np.concatenate([p_mat, p_imm]),
        is_imm=np.concatenate([imm_flag_mat, imm_flag_imm]),
    )


# =============================================================================
# 2. XGBoost Objectives with Strict base_margin Hygiene
# =============================================================================
def make_nb2_xgb_objective(alpha_vec: np.ndarray, valid_mask: np.ndarray | None = None):
    """Exact NB2 custom objective for XGBoost.
    preds is raw margin eta = f(X) + base_margin = f(X) + log(p), so mu_obs = exp(eta) = p * mu.
    """
    a = np.asarray(alpha_vec, dtype=np.float64)
    w_mask = None if valid_mask is None else np.asarray(valid_mask, dtype=np.float64)

    def obj(preds: np.ndarray, dtrain: xgb.DMatrix):
        y = dtrain.get_label().astype(np.float64)
        eta = np.clip(preds.astype(np.float64), -20.0, 20.0)
        mu = np.exp(eta)
        denom = 1.0 + a * mu
        grad = (mu - y) / denom
        hess = mu * (1.0 + a * y) / (denom * denom)
        hess = np.maximum(hess, 1e-6)
        if w_mask is not None:
            grad = grad * w_mask
            hess = hess * w_mask
        return grad.astype(np.float32), hess.astype(np.float32)

    return obj


def make_beta_nb2_xgb_objective(
    alpha_base: float,
    imm_mask: np.ndarray,
    u_imm: np.ndarray,
    lw_imm: np.ndarray,
    valid_mask: np.ndarray | None = None,
):
    """Exact Beta-NB2 marginal likelihood custom objective for XGBoost (B6).
    Mature rows (p=1) use fast closed-form NB2; immature rows use exact Gauss-Jacobi quadrature.
    Note: preds here is f(X) directly (base_margin = zeros during train AND predict), since
    u_nodes in (0, 1) already scales mu = exp(f(X)).
    """
    imm_idx = np.flatnonzero(imm_mask)
    mat_idx = np.flatnonzero(~imm_mask)
    w_mask = None if valid_mask is None else np.asarray(valid_mask, dtype=np.float64)

    def obj(preds: np.ndarray, dtrain: xgb.DMatrix):
        y = dtrain.get_label().astype(np.float64)
        f = np.clip(preds.astype(np.float64), -20.0, 20.0)
        grad = np.empty_like(f)
        hess = np.empty_like(f)

        # Mature fast path
        ym = y[mat_idx]
        mu_m = np.exp(f[mat_idx])
        dm = 1.0 + alpha_base * mu_m
        grad[mat_idx] = (mu_m - ym) / dm
        hess[mat_idx] = np.maximum(mu_m * (1.0 + alpha_base * ym) / (dm * dm), 1e-6)

        # Immature quadrature path
        if len(imm_idx) > 0:
            _, gi, hi = beta_nb2_loss_grad_hess_wrt_f(y[imm_idx], f[imm_idx], alpha_base, u_imm, lw_imm)
            # Positive-definite safeguard: when observed mixture Hessian dips small, floor cleanly
            grad[imm_idx] = gi
            hess[imm_idx] = np.maximum(hi, 1e-4)

        if w_mask is not None:
            grad = grad * w_mask
            hess = hess * w_mask
        return grad.astype(np.float32), hess.astype(np.float32)

    return obj


def fit_and_predict_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    p_train: np.ndarray,
    is_imm: np.ndarray,
    X_test: np.ndarray,
    model_type: str,
    alpha_q: float,
    rho_q: float,
    n_quad: int = N_QUAD_B6,
) -> tuple[np.ndarray, xgb.Booster]:
    """Unified leak-free, base_margin-safe XGBoost trainer & predictor.

    Guards against p <= 0 by excluding zero-information rows (weight = 0 / filtered)
    and NEVER passing -inf to base_margin.
    Always passes explicit base_margin = np.zeros(len(X_test)) when predicting mature counts.
    """
    valid = p_train > 0.0
    if not np.all(valid):
        X_tr = X_train[valid]
        y_tr = y_train[valid]
        p_tr = p_train[valid]
        imm_tr = is_imm[valid]
    else:
        X_tr, y_tr, p_tr, imm_tr = X_train, y_train, p_train, is_imm

    n_test = len(X_test)
    dtest = xgb.DMatrix(X_test, base_margin=np.zeros(n_test, dtype=np.float64))

    if model_type in ("B1", "B2", "B3"):
        # Built-in count:poisson
        params = dict(XGB_BASE_PARAMS)
        params["objective"] = "count:poisson"
        if model_type == "B3":
            # Explicit base_score=1.0 (margin 0) + base_margin = log(p)
            params["base_score"] = 1.0
            bm = np.log(p_tr)
            dtrain = xgb.DMatrix(X_tr, label=y_tr, base_margin=bm)
            bst = xgb.train(params, dtrain, num_boost_round=NUM_BOOST_ROUND)
            # Explicit zero base_margin -> recovers mature expectation exp(f(X))
            mu_hat = bst.predict(dtest).astype(np.float64)
            return mu_hat, bst
        else:
            # B1 (p=1, raw y_obs) or B2 (quasi-Poisson y_obs / p)
            y_lab = y_tr if model_type == "B1" else (y_tr / p_tr)
            params["base_score"] = float(np.mean(y_lab))
            dtrain = xgb.DMatrix(X_tr, label=y_lab)
            bst = xgb.train(params, dtrain, num_boost_round=NUM_BOOST_ROUND)
            dtest_plain = xgb.DMatrix(X_test)
            mu_hat = bst.predict(dtest_plain).astype(np.float64)
            return mu_hat, bst

    # Custom NB2 / Beta-NB2 objectives (B0_NB2, B4, B5, B6)
    params = dict(XGB_BASE_PARAMS)
    params["base_score"] = 0.0  # margin space 0

    if model_type in ("B0_NB2", "B4", "B5"):
        bm = np.zeros(len(y_tr), dtype=np.float64) if model_type == "B0_NB2" else np.log(p_tr)
        if model_type == "B5":
            a_vec = np.where(imm_tr, alpha_eff_moment_matching(alpha_q, p_tr, rho_q), alpha_q)
        else:
            a_vec = np.full(len(y_tr), alpha_q, dtype=np.float64)
        dtrain = xgb.DMatrix(X_tr, label=y_tr, base_margin=bm)
        bst = xgb.train(params, dtrain, num_boost_round=NUM_BOOST_ROUND, obj=make_nb2_xgb_objective(a_vec))
        raw_margin = bst.predict(dtest, output_margin=True).astype(np.float64)
        mu_hat = np.exp(np.clip(raw_margin, -20.0, 20.0))
        return mu_hat, bst

    if model_type == "B6":
        u_imm, lw_imm = precompute_beta_quadrature_table(p_tr[imm_tr], rho_q, n_quad=n_quad)
        dtrain = xgb.DMatrix(X_tr, label=y_tr, base_margin=np.zeros(len(y_tr), dtype=np.float64))
        bst = xgb.train(
            params,
            dtrain,
            num_boost_round=NUM_BOOST_ROUND,
            obj=make_beta_nb2_xgb_objective(alpha_q, imm_tr, u_imm, lw_imm),
        )
        raw_margin = bst.predict(dtest, output_margin=True).astype(np.float64)
        mu_hat = np.exp(np.clip(raw_margin, -20.0, 20.0))
        return mu_hat, bst

    raise ValueError(f"Unknown XGB model_type: {model_type}")


# =============================================================================
# 3. PyTorch MLP Dual-Head Training (GPU float64 likelihood, B0/B1/B3/B4/B5/B6)
# =============================================================================
def _nb2_common_const(y64: torch.Tensor, a64: torch.Tensor) -> torch.Tensor:
    """Exact float64 (y, alpha)-only NB2 term: lgamma(y+1) - prod(y, a).
    Independent of mu, so it factors out of Beta-NB2 quadrature logsumexp identically.
    """
    b = a64.clamp(max=1.0 / 32.0)
    ly, sy = _scaled_log(b, y64)
    expansion = sy - y64 + (y64 - 0.5) * ly + _correction(b / (1.0 + b * y64)) - _correction(b)
    r_inv = 1.0 / a64.clamp_min(1.0 / 32.0)
    direct = torch.lgamma(y64 + r_inv) - torch.lgamma(r_inv) - y64 * r_inv.log()
    prod = torch.where(a64 < 1.0 / 32.0, expansion, direct)
    return torch.lgamma(y64 + 1.0) - prod


def _nb2_mu_term(y64: torch.Tensor, m64: torch.Tensor, a64: torch.Tensor) -> torch.Tensor:
    """Exact float64 mu-dependent NB2 term: y * (log(1 + a*m) - log(m)) + log(1 + a*m) / a."""
    lm, sm = _scaled_log(a64, m64)
    return y64 * (lm - m64.log()) + sm


def _nb2_logpmf_torch_quad(y: torch.Tensor, mu_m: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Exact float64 NB2 log PMF on GPU for quadrature tensors of shape (B, M)."""
    # Reuse exact stable formulation from phase10b/nb.py (-nb2(reduction='none'))
    return -nb2(y, mu_m, a, reduction="none", precision=torch.float64)


def build_compact_b6_quad_table(
    p_arr: np.ndarray,
    is_imm_arr: np.ndarray,
    rho_q: float,
    n_quad: int = N_QUAD_B6,
    p_round: int = 4,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build compact GPU Beta-NB2 quadrature lookup table for strict p < 1 immature rows only.

    Mature rows (p == 1) map to dummy row 0 and take the closed-form NB2 path;
    only unique rounded p < 1 values are stored in (U+1, n_quad), cutting VRAM ~400x vs (N, n_quad).
    """
    n = len(p_arr)
    is_quad_np = np.asarray(is_imm_arr, dtype=bool) & (np.asarray(p_arr, dtype=np.float64) < 1.0 - 1e-12)
    qid = np.zeros(n, dtype=np.int32)
    if np.any(is_quad_np):
        p_key = np.round(p_arr[is_quad_np], p_round)
        uniq_p, inv = np.unique(p_key, return_inverse=True)
        u_u, lw_u = precompute_beta_quadrature_table(uniq_p, rho_q, n_quad=n_quad, p_round=p_round)
        u_tab_np = np.vstack([np.ones((1, n_quad), dtype=np.float64), u_u])
        lw_tab_np = np.vstack([np.full((1, n_quad), -np.log(n_quad), dtype=np.float64), lw_u])
        qid[is_quad_np] = inv + 1
    else:
        u_tab_np = np.ones((1, n_quad), dtype=np.float64)
        lw_tab_np = np.full((1, n_quad), -np.log(n_quad), dtype=np.float64)
    return (
        torch.as_tensor(is_quad_np, device=device, dtype=torch.bool),
        torch.as_tensor(qid, device=device, dtype=torch.long),
        torch.as_tensor(u_tab_np, device=device, dtype=torch.float64),
        torch.as_tensor(lw_tab_np, device=device, dtype=torch.float64),
    )


def mlp_loss_b6_static_cap(
    y64: torch.Tensor,
    m64: torch.Tensor,
    a64: torch.Tensor,
    is_quad: torch.Tensor,
    quad_id: torch.Tensor,
    u_tab: torch.Tensor,
    lw_tab: torch.Tensor,
    k_cap: int,
) -> torch.Tensor:
    """Exact float64 Beta-NB2 NLL with strict p==1 / p<1 split, factored (y, alpha) constant,
    compact unique-p lookup table, and static-shape topk gather (CUDA-Graph compatible).
    """
    c_ya = _nb2_common_const(y64, a64)
    nll_mat = c_ya + _nb2_mu_term(y64, m64, a64)
    if k_cap <= 0:
        return nll_mat.mean()

    mat_sum = torch.where(is_quad, torch.zeros_like(nll_mat), nll_mat).sum()
    vals, idx = torch.topk(is_quad.to(torch.int8), k_cap, sorted=False)
    is_i = vals.to(torch.bool)
    yi = y64[idx].unsqueeze(1)
    ai = a64[idx].unsqueeze(1)
    qids = quad_id[idx]
    mi = (m64[idx].unsqueeze(1) * u_tab[qids]).clamp_min(1e-12)
    ll_mu_part = -_nb2_mu_term(yi, mi, ai) + lw_tab[qids]
    nll_imm = c_ya[idx] - torch.logsumexp(ll_mu_part, dim=1)
    imm_sum = torch.where(is_i, nll_imm, torch.zeros_like(nll_imm)).sum()
    return (mat_sum + imm_sum) / y64.numel()


def mlp_loss_batch(
    model_type: str,
    y: torch.Tensor,
    mu: torch.Tensor,
    alpha: torch.Tensor,
    p: torch.Tensor,
    is_imm: torch.Tensor,
    rho_q: float,
    u_nodes: torch.Tensor | None = None,
    log_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact float64 negative log-likelihood for MLP B0/B1/B3/B4/B5/B6."""
    y64 = y.double()
    m64 = mu.double()
    a64 = alpha.double()
    p64 = p.double()

    if model_type == "B3":
        # Poisson Thinning: Y_obs ~ Poisson(p * mu)
        lam = (p64 * m64).clamp_min(1e-12)
        return (lam - y64 * lam.log() + torch.lgamma(y64 + 1.0)).mean()
    if model_type in ("B0", "B1"):
        return nb2(y64, m64, a64, reduction="mean", precision=torch.float64)
    if model_type == "B4":
        return nb2(y64, (p64 * m64).clamp_min(1e-12), a64, reduction="mean", precision=torch.float64)
    if model_type == "B5":
        a_eff = torch.where(is_imm, a64 + (1.0 + a64) * rho_q * (1.0 - p64) / p64.clamp_min(1e-6), a64)
        return nb2(y64, (p64 * m64).clamp_min(1e-12), a_eff, reduction="mean", precision=torch.float64)
    if model_type == "B6":
        # Strict p==1 closed-form NB2 + p<1 factored Beta-NB2 quadrature
        c_ya = _nb2_common_const(y64, a64)
        nll = torch.empty_like(y64)
        is_quad = is_imm & (p64 < 1.0 - 1e-12)
        mat = ~is_quad
        if mat.any():
            nll[mat] = c_ya[mat] + _nb2_mu_term(y64[mat], m64[mat], a64[mat])
        if is_quad.any():
            yi = y64[is_quad].unsqueeze(1)
            ai = a64[is_quad].unsqueeze(1)
            mi = (m64[is_quad].unsqueeze(1) * u_nodes[is_quad]).clamp_min(1e-12)
            ll_mu_part = -_nb2_mu_term(yi, mi, ai) + log_w[is_quad]
            nll[is_quad] = c_ya[is_quad] - torch.logsumexp(ll_mu_part, dim=1)
        return nll.mean()
    raise ValueError(model_type)


def fit_and_predict_mlp_quarter(
    X_all_f32: np.ndarray | torch.Tensor,
    geo_all: np.ndarray | torch.Tensor,
    train_slice: dict,
    test_idx: np.ndarray,
    sel_train_slice: dict,
    sel_val_idx: np.ndarray,
    sel_val_y: np.ndarray,
    model_type: str,
    seed: int,
    rho_q: float,
    n_quad: int = N_QUAD_B6,
    b6_quad_tables: tuple | None = None,
) -> tuple[np.ndarray, dict]:
    """Two-stage (select on mature 13w holdout -> refit on full train) GPU MLP matching Phase 10B.

    Lossless GPU optimizations:
      - Resident GPU feature/geo indexing (eliminates redundant host->device copies).
      - Fused capturable AdamW + CUDA Graph capture on fixed-size batches (matching phase10b/engine.py).
      - B6 strict p==1 / p<1 split with factored NB2 constant, compact unique-p lookup table,
        and static-capacity topk gather inside CUDA Graph (with exact per-epoch overflow fallback).
    """
    dev = "cuda"
    kind = "F" if model_type == "B3" else "H"
    batch = 4096
    max_epochs = 20

    x_is_gpu = isinstance(X_all_f32, torch.Tensor) and X_all_f32.device.type == "cuda"
    g_is_gpu = isinstance(geo_all, torch.Tensor) and geo_all.device.type == "cuda"

    def _run_stage(
        sl: dict,
        eval_idx: np.ndarray,
        eval_y: np.ndarray | None,
        epochs: int,
        precomputed_b6: tuple | None = None,
    ):
        tr_idx = sl["idx"]
        n_tr = len(tr_idx)
        if x_is_gpu or g_is_gpu:
            all_idx_t = torch.as_tensor(np.r_[tr_idx, eval_idx], device=dev, dtype=torch.long)
        if x_is_gpu:
            raw = X_all_f32[all_idx_t]
        else:
            raw = torch.as_tensor(np.vstack([X_all_f32[tr_idx], X_all_f32[eval_idx]]), device=dev)
        center, scale = scale_float64_centered(raw, n_tr)
        x = ((raw.double() - center) / scale).float().contiguous()
        if g_is_gpu:
            g = geo_all[all_idx_t].contiguous()
        else:
            g = torch.as_tensor(np.r_[geo_all[tr_idx], geo_all[eval_idx]], device=dev, dtype=torch.long)
        y = torch.as_tensor(sl["y"], device=dev, dtype=torch.float64)
        p = torch.as_tensor(sl["p"], device=dev, dtype=torch.float64)
        is_imm = torch.as_tensor(sl["is_imm"], device=dev, dtype=torch.bool)

        is_quad = qid = u_tab = lw_tab = None
        k_cap = 0
        if model_type == "B6":
            if precomputed_b6 is not None:
                is_quad, qid, u_tab, lw_tab = precomputed_b6
            else:
                is_quad, qid, u_tab, lw_tab = build_compact_b6_quad_table(
                    sl["p"], sl["is_imm"], rho_q, n_quad=n_quad, device=dev
                )
            imm_frac = float(is_quad.float().mean().item()) if n_tr > 0 else 0.0
            if imm_frac > 0.0:
                k_cap = min(
                    batch,
                    max(256, int(batch * imm_frac + 10.0 * np.sqrt(batch * imm_frac * (1.0 - imm_frac) + 1.0) + 64)),
                )

        torch.manual_seed(seed)
        net = Heads(x.shape[1], kind).to(dev)
        params_net = [prm for prm in net.parameters() if prm.requires_grad]
        opt = torch.optim.AdamW(params_net, lr=1e-3, weight_decay=1e-2, fused=True, capturable=True)
        stopper = EarlyStopper(patience=5, min_delta=1e-5)
        best_state = None
        val_y_t = None if eval_y is None else torch.as_tensor(eval_y, device=dev, dtype=torch.float64)

        buf = torch.empty(batch, dtype=torch.long, device=dev)
        cg = None

        def _step_graph(ix: torch.Tensor):
            opt.zero_grad(set_to_none=True)
            mu_b, al_b = net(x[ix], g[ix])
            if model_type == "B6":
                loss = mlp_loss_b6_static_cap(
                    y[ix], mu_b.double(), al_b.double(), is_quad[ix], qid[ix], u_tab, lw_tab, k_cap
                )
            else:
                loss = mlp_loss_batch(model_type, y[ix], mu_b, al_b, p[ix], is_imm[ix], rho_q)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_net, 5.0)
            opt.step()

        def _step_eager_b6(ix: torch.Tensor):
            opt.zero_grad(set_to_none=True)
            mu_b, al_b = net(x[ix], g[ix])
            imm_b = is_quad[ix]
            n_imm_b = int(imm_b.sum().item())
            if n_imm_b == 0:
                loss = nb2(y[ix], mu_b, al_b, reduction="mean", precision=torch.float64)
            else:
                loss = mlp_loss_b6_static_cap(
                    y[ix], mu_b.double(), al_b.double(), imm_b, qid[ix], u_tab, lw_tab, min(len(ix), n_imm_b)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_net, 5.0)
            opt.step()

        n_full = (n_tr // batch) * batch
        for ep in range(1, epochs + 1):
            net.train()
            perm = torch.randperm(n_tr, device=dev)
            b6_batch_ok = None
            if model_type == "B6" and k_cap > 0 and n_full > 0:
                imm_counts = is_quad[perm[:n_full]].view(-1, batch).sum(dim=1)
                b6_batch_ok = (imm_counts <= k_cap).tolist()

            for j, ix in enumerate(perm.split(batch)):
                if len(ix) < 2:
                    continue
                is_full = len(ix) == batch
                use_graph_this = is_full and (b6_batch_ok is None or b6_batch_ok[j])
                if use_graph_this:
                    if cg is None and ep == 1 and j == 3:
                        cg = torch.cuda.CUDAGraph()
                        buf.copy_(ix)
                        torch.cuda.synchronize()
                        with torch.cuda.graph(cg):
                            _step_graph(buf)
                    if cg is not None:
                        buf.copy_(ix)
                        cg.replay()
                    else:
                        _step_graph(ix)
                else:
                    if model_type == "B6":
                        _step_eager_b6(ix)
                    else:
                        _step_graph(ix)

            if val_y_t is not None:
                net.eval()
                with torch.no_grad():
                    mv, av = net(x[n_tr:], g[n_tr:])
                    if kind == "F":
                        z = mv.double().clamp_min(1e-12)
                        vloss = (z - val_y_t * z.log() + torch.lgamma(val_y_t + 1.0)).mean().item()
                    else:
                        vloss = nb2(val_y_t, mv, av, precision=torch.float64).item()
                if stopper.step(ep, vloss)[0]:
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                if stopper.stopped:
                    break

        del cg
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            mp, ap = net(x[n_tr:], g[n_tr:])
            pred = np.column_stack([mp.cpu().numpy(), ap.cpu().numpy()]).astype(np.float64)
        return pred, (stopper.best_epoch or epochs)

    t0 = time.perf_counter()
    sel_b6 = b6_quad_tables[0] if b6_quad_tables is not None else None
    tr_b6 = b6_quad_tables[1] if b6_quad_tables is not None else None
    _, best_ep = _run_stage(sel_train_slice, sel_val_idx, sel_val_y, max_epochs, precomputed_b6=sel_b6)
    pred, _ = _run_stage(train_slice, test_idx, None, best_ep, precomputed_b6=tr_b6)
    assert np.isfinite(pred).all() and pred[:, 0].min() > 0
    return pred, dict(best_epoch=int(best_ep), seconds=float(time.perf_counter() - t0))


# =============================================================================
# 4. Main Orchestrator with --resume Caching
# =============================================================================
def load_phase10b_baselines(val_df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load exact Phase 10B B (Global), C (Group), D (Linear) validation predictions & alphas."""
    out = {}
    for code, name in [("B", "B0_Global"), ("C", "B0_Group"), ("D", "B0_Linear")]:
        z = pd.read_parquet(
            P10B / "validation_predictions.parquet",
            filters=[("model", "=", code), ("seed", "=", 0)],
        ).sort_values(["week_start", "geoid"], ignore_index=True)
        np.testing.assert_array_equal(z["week_start"].values, val_df["week_start"].values)
        np.testing.assert_array_equal(z["geoid"].values, val_df["geoid"].values)
        np.testing.assert_array_equal(z["y"].values, val_df["target"].values)
        out[name] = (z["mu"].to_numpy(np.float64), z["alpha"].to_numpy(np.float64))
    return out


def load_p11a_feature_matrix(arm: str) -> np.ndarray:
    """Load decision-time F0, F3, or F4 feature matrix (float32) from Phase 11A."""
    if arm == "F0":
        return pd.read_parquet(P11A / "F0.parquet").to_numpy(np.float32)
    f0 = pd.read_parquet(P11A / "F0.parquet")
    f2 = pd.read_parquet(P11A / "F2.parquet")
    add_cols = list(p9.p8a_train.spec.HISTORY) + list(p9.S1_COLS) + list(p9.M1_COLS)
    add = f2[add_cols].add_prefix("eb_")
    parts = [f0, add]
    if arm == "F4":
        parts.append(pd.read_parquet(P11A / "unc.parquet"))
    return pd.concat(parts, axis=1).to_numpy(np.float32)


def run_all(resume: bool = True, skip_mlp: bool = False):
    t_all = time.perf_counter()
    print("=== Phase 11B: Loading panel, events, snapshots & rho_q ===", flush=True)
    d = get_panel()
    events_df = load_p11a_events()
    intensity = load_p11a_intensity()
    bins_all = groups(intensity)
    params = load_p11a_params(180)
    cum_counts, mature_y = build_observed_count_tensor(events_df)

    # Verify mature_y aligns 100% with panel d['target']
    np.testing.assert_array_equal(mature_y[START_IDX:].ravel(), d["target"].to_numpy(np.int32))

    # Load quarterly leak-free alpha_q (Global) and rho_q (from Step 1)
    alpha_tab = pd.read_csv(P10A / "xgb_alpha_oof_vs_insample.csv").set_index("quarter")
    rho_tab = json.loads((CACHE_DIR / "rho_selected_quarters.json").read_text(encoding="utf-8"))

    # Validation panel slice
    val_mask = d["week_start"] >= pd.Timestamp("2017-01-02")
    val_df = d.loc[val_mask, ["week_start", "geoid", "target", "bin"]].reset_index(drop=True)
    val_df["quarter"] = val_df["week_start"].dt.to_period("Q").astype(str)
    y_val = val_df["target"].to_numpy(np.float64)
    assert len(val_df) == 94671

    # Quarter fold index map (strictly aligned with d)
    quarter_info = {}
    for q_str, b, a, tr, h in p9.p8a_train.splits(d):
        t_q = int(params[q_str]["fit"])
        assert WEEKS[t_q] == b["week_start"].min()
        # Internal holdout h start week index (for leak-free select & alpha re-estimation)
        t_h = int(WEEKS.get_loc(h["week_start"].min()))
        q_h = str(WEEKS[t_h].to_period("Q"))
        quarter_info[q_str] = dict(
            t_q=t_q,
            test_idx=b.index.to_numpy(np.int64),
            val_pos=np.flatnonzero(val_df["quarter"].values == q_str),
            t_h=t_h,
            q_h=q_h,
            h_idx=h.index.to_numpy(np.int64),
            h_y=h["target"].to_numpy(np.float64),
            alpha_q=float(alpha_tab.loc[q_str, "alpha_oof_52w"]),
            rho_q=float(rho_tab[q_str]["rho_mle_lag1"]),
        )

    # Load exact Phase 10B baselines (B0_Global, B0_Group, B0_Linear)
    p10b_base = load_phase10b_baselines(val_df)
    global_alpha_val = p10b_base["B0_Global"][1]

    # Load F0 feature matrix
    X_f0 = load_p11a_feature_matrix("F0")
    assert len(X_f0) == len(d) and X_f0.shape[1] == 75

    # =========================================================================
    # Track 1: XGBoost Mainline (B0_NB2, B1, B2, B3, B4, B4_reest, B5, B6)
    # =========================================================================
    print("\n=== Track 1: XGBoost Mainline (F0 features, 12 quarters) ===", flush=True)
    xgb_models = ["B0_NB2", "B1", "B2", "B3", "B4", "B5", "B6"]
    xgb_preds = {m: np.empty(len(val_df), dtype=np.float64) for m in xgb_models}
    reest_alpha_val = {m: np.empty(len(val_df), dtype=np.float64) for m in ("B4", "B5")}
    manifest_rows = []

    for m in xgb_models:
        include_imm = m != "B0_NB2"
        for q_str in VAL_QUARTERS:
            info = quarter_info[q_str]
            cpath = XGB_CACHE / f"{m}_{q_str}.npz"
            if resume and cpath.exists():
                z = np.load(cpath)
                xgb_preds[m][info["val_pos"]] = z["mu"]
                if m in ("B4", "B5") and "alpha_reest" in z:
                    reest_alpha_val[m][info["val_pos"]] = float(z["alpha_reest"])
                continue

            t0 = time.perf_counter()
            sl = build_training_slice(
                info["t_q"], cum_counts, mature_y, params[q_str], bins_all, include_immature=include_imm, min_age=1
            )
            mu_q, bst = fit_and_predict_xgb(
                X_f0[sl["idx"]],
                sl["y"],
                sl["p"],
                sl["is_imm"],
                X_f0[info["test_idx"]],
                model_type=m,
                alpha_q=info["alpha_q"],
                rho_q=info["rho_q"],
            )
            save_dict = dict(mu=mu_q)

            # Re-estimated alpha control for B4 (and B5): leak-free profile MLE on internal 13w mature holdout h
            if m in ("B4", "B5"):
                sl_h = build_training_slice(
                    info["t_h"], cum_counts, mature_y, params[info["q_h"]], bins_all, include_immature=True, min_age=1
                )
                mu_h, _ = fit_and_predict_xgb(
                    X_f0[sl_h["idx"]],
                    sl_h["y"],
                    sl_h["p"],
                    sl_h["is_imm"],
                    X_f0[info["h_idx"]],
                    model_type=m,
                    alpha_q=info["alpha_q"],
                    rho_q=info["rho_q"],
                )
                prof = solve_alpha_profile(info["h_y"], mu_h)
                a_re = float(prof["alpha"]) if prof and prof["converged"] else info["alpha_q"]
                save_dict["alpha_reest"] = np.array(a_re, dtype=np.float64)
                reest_alpha_val[m][info["val_pos"]] = a_re

            atomic_savez_compressed(cpath, **save_dict)
            # Save booster for 2017Q1 (for Locked sensitivity) and 2017Q3 (for B0_NB2 Locked)
            if q_str in ("2017Q1", "2017Q3"):
                atomic_save_booster(bst, XGB_CACHE / f"{m}_{q_str}.ubj")

            xgb_preds[m][info["val_pos"]] = mu_q
            sec = time.perf_counter() - t0
            manifest_rows.append(
                dict(
                    track="xgb",
                    model=m,
                    quarter=q_str,
                    n_train=len(sl["idx"]),
                    n_imm=int(sl["is_imm"].sum()),
                    alpha_q=info["alpha_q"],
                    rho_q=info["rho_q"],
                    seconds=sec,
                )
            )
            print(f"  XGB {m:6s} {q_str}: n_tr={len(sl['idx'])} (imm={int(sl['is_imm'].sum())}) {sec:.2f}s", flush=True)

    # =========================================================================
    # Track 2: PyTorch MLP Dual-Head (B0, B1, B3, B4, B5, B6 x 3 seeds)
    # =========================================================================
    slice_cache: dict[tuple[int, str, bool, int], dict] = {}

    def _get_slice(t_asof: int, snap_q: str, include_imm: bool, min_age: int = 1) -> dict:
        key = (t_asof, snap_q, include_imm, min_age)
        if key not in slice_cache:
            slice_cache[key] = build_training_slice(
                t_asof, cum_counts, mature_y, params[snap_q], bins_all, include_immature=include_imm, min_age=min_age
            )
        return slice_cache[key]

    mlp_models = ["B0", "B1", "B3", "B4", "B5", "B6"]
    mlp_preds = {
        m: {s: (np.empty(len(val_df), dtype=np.float64), np.empty(len(val_df), dtype=np.float64)) for s in SEEDS}
        for m in mlp_models
    }
    if not skip_mlp:
        print("\n=== Track 2: PyTorch MLP Dual-Head (3 seeds x 12 quarters) ===", flush=True)
        if resume:
            chk = verify_npz_cache_dir(MLP_CACHE, ("mu", "alpha"), quarantine_corrupt=True)
            print(
                f"  [Cache check] MLP: {chk['valid']}/{chk['total_checked']} valid, "
                f"latest={chk['latest_file']} (ok={chk['latest_ok']}), quarantined={len(chk['corrupted'])}",
                flush=True,
            )
        X_mlp_gpu = torch.as_tensor(d[NEURAL].to_numpy(np.float32), device="cuda", dtype=torch.float32)
        geo_gpu = torch.as_tensor(d["geo"].to_numpy(np.int64), device="cuda", dtype=torch.long)
        b6_quad_cache: dict[str, tuple] = {}
        for m in mlp_models:
            include_imm = m != "B0"
            for seed in SEEDS:
                for q_str in VAL_QUARTERS:
                    info = quarter_info[q_str]
                    cpath = MLP_CACHE / f"MLP_{m}_s{seed}_{q_str}.npz"
                    if resume and cpath.exists():
                        with np.load(cpath) as z:
                            mlp_preds[m][seed][0][info["val_pos"]] = z["mu"]
                            mlp_preds[m][seed][1][info["val_pos"]] = z["alpha"]
                        continue
                    sl = _get_slice(info["t_q"], q_str, include_imm, min_age=1)
                    sl_sel = _get_slice(info["t_h"], info["q_h"], include_imm, min_age=1)
                    b6_tabs = None
                    if m == "B6":
                        if q_str not in b6_quad_cache:
                            b6_quad_cache[q_str] = (
                                build_compact_b6_quad_table(sl_sel["p"], sl_sel["is_imm"], info["rho_q"], n_quad=N_QUAD_B6),
                                build_compact_b6_quad_table(sl["p"], sl["is_imm"], info["rho_q"], n_quad=N_QUAD_B6),
                            )
                        b6_tabs = b6_quad_cache[q_str]
                    pred, meta = fit_and_predict_mlp_quarter(
                        X_mlp_gpu,
                        geo_gpu,
                        sl,
                        info["test_idx"],
                        sl_sel,
                        info["h_idx"],
                        info["h_y"],
                        model_type=m,
                        seed=seed,
                        rho_q=info["rho_q"],
                        b6_quad_tables=b6_tabs,
                    )
                    atomic_savez_compressed(cpath, mu=pred[:, 0], alpha=pred[:, 1], best_epoch=meta["best_epoch"])
                    mlp_preds[m][seed][0][info["val_pos"]] = pred[:, 0]
                    mlp_preds[m][seed][1][info["val_pos"]] = pred[:, 1]
                    manifest_rows.append(
                        dict(
                            track="mlp",
                            model=f"MLP_{m}",
                            quarter=q_str,
                            seed=seed,
                            n_train=len(sl["idx"]),
                            n_imm=int(sl["is_imm"].sum()),
                            best_epoch=meta["best_epoch"],
                            seconds=meta["seconds"],
                        )
                    )
                print(f"  MLP {m} seed={seed} done ({time.perf_counter() - t_all:.1f}s)", flush=True)
        b6_quad_cache.clear()
        del X_mlp_gpu, geo_gpu
        torch.cuda.empty_cache()

    # =========================================================================
    # Track 3: Light Ablations (min_age in {1,2,4,8} & F3/F4 Overlay)
    # =========================================================================
    print("\n=== Track 3: Ablations (min_age & F3/F4 Overlay) ===", flush=True)
    if resume:
        chk_abl = verify_npz_cache_dir(ABL_CACHE, ("mu",), quarantine_corrupt=True)
        print(
            f"  [Cache check] Ablations: {chk_abl['valid']}/{chk_abl['total_checked']} valid, "
            f"latest={chk_abl['latest_file']} (ok={chk_abl['latest_ok']}), quarantined={len(chk_abl['corrupted'])}",
            flush=True,
        )
    abl_preds = {}
    # (3a) min_age sensitivity for B4 & B5 (min_age = 1 already in xgb_preds)
    for m in ("B4", "B5"):
        for ma in (2, 4, 8):
            key = f"{m}_minage{ma}"
            arr = np.empty(len(val_df), dtype=np.float64)
            for q_str in VAL_QUARTERS:
                info = quarter_info[q_str]
                cpath = ABL_CACHE / f"{key}_{q_str}.npz"
                if resume and cpath.exists():
                    with np.load(cpath) as z:
                        arr[info["val_pos"]] = z["mu"]
                    continue
                sl = _get_slice(info["t_q"], q_str, include_imm=True, min_age=ma)
                mu_q, _ = fit_and_predict_xgb(
                    X_f0[sl["idx"]], sl["y"], sl["p"], sl["is_imm"], X_f0[info["test_idx"]],
                    model_type=m, alpha_q=info["alpha_q"], rho_q=info["rho_q"],
                )
                atomic_savez_compressed(cpath, mu=mu_q)
                arr[info["val_pos"]] = mu_q
            abl_preds[key] = (arr, global_alpha_val)
            print(f"  Ablation {key} done", flush=True)

    # (3b) F3 & F4 + Thinning Overlay (B0_NB2, B4, B5 on F3 and F4 features)
    for arm in ("F3", "F4"):
        X_arm = load_p11a_feature_matrix(arm)
        for m in ("B0_NB2", "B4", "B5"):
            key = f"{m}_{arm}"
            arr = np.empty(len(val_df), dtype=np.float64)
            include_imm = m != "B0_NB2"
            for q_str in VAL_QUARTERS:
                info = quarter_info[q_str]
                cpath = ABL_CACHE / f"{key}_{q_str}.npz"
                if resume and cpath.exists():
                    with np.load(cpath) as z:
                        arr[info["val_pos"]] = z["mu"]
                    continue
                sl = _get_slice(info["t_q"], q_str, include_imm=include_imm, min_age=1)
                mu_q, _ = fit_and_predict_xgb(
                    X_arm[sl["idx"]], sl["y"], sl["p"], sl["is_imm"], X_arm[info["test_idx"]],
                    model_type=m, alpha_q=info["alpha_q"], rho_q=info["rho_q"],
                )
                atomic_savez_compressed(cpath, mu=mu_q)
                arr[info["val_pos"]] = mu_q
            abl_preds[key] = (arr, global_alpha_val)
            print(f"  Overlay {key} done", flush=True)
        del X_arm
        gc.collect()

    # =========================================================================
    # Track 4: Locked Training Set Sensitivity (strictly zero 2017+ labels)
    # =========================================================================
    print("\n=== Track 4: Locked Training Set Sensitivity ===", flush=True)
    # Locked at 2017Q1 as_of=2017-01-02 (latest occurred week 2016-12-26 for B1..B6, 2016-06-27 for B0)
    # Also include B0_Global locked at 2017Q3 (latest mature week 2016-12-26, matching Phase 10B/11A Locked)
    locked_preds = {}
    X_val_f0 = X_f0[val_mask.to_numpy()]
    dtest_val_bm0 = xgb.DMatrix(X_val_f0, base_margin=np.zeros(len(X_val_f0), dtype=np.float64))
    dtest_val_plain = xgb.DMatrix(X_val_f0)
    alpha_2017q1 = np.full(len(val_df), quarter_info["2017Q1"]["alpha_q"], dtype=np.float64)
    alpha_2017q3 = np.full(len(val_df), quarter_info["2017Q3"]["alpha_q"], dtype=np.float64)

    # B0_Global locked at 2017Q1 (exact same as_of=2017-01-02) and 2017Q3 (Phase 10B/11A locked)
    for lq, l_alpha in [("2017Q1", alpha_2017q1), ("2017Q3", alpha_2017q3)]:
        net = xgb.XGBRegressor(n_jobs=6)
        net.load_model(P9 / "runs" / lq / "xgb_s1_m1" / "model.ubj")
        locked_preds[f"B0_Global_locked_{lq}"] = (net.predict(X_val_f0).astype(np.float64), l_alpha)

    for m in ("B0_NB2", "B1", "B2", "B3", "B4", "B5", "B6"):
        bst_path = XGB_CACHE / f"{m}_2017Q1.ubj"
        if not bst_path.exists():
            # Fit 2017Q1 booster once if resumed from npz only
            info = quarter_info["2017Q1"]
            sl = build_training_slice(
                info["t_q"], cum_counts, mature_y, params["2017Q1"], bins_all, include_immature=(m != "B0_NB2"), min_age=1
            )
            _, bst = fit_and_predict_xgb(
                X_f0[sl["idx"]], sl["y"], sl["p"], sl["is_imm"], X_f0[info["test_idx"]],
                model_type=m, alpha_q=info["alpha_q"], rho_q=info["rho_q"],
            )
            atomic_save_booster(bst, bst_path)
        bst = xgb.Booster()
        bst.load_model(bst_path)
        if m in ("B1", "B2"):
            mu_l = bst.predict(dtest_val_plain).astype(np.float64)
        elif m == "B3":
            mu_l = bst.predict(dtest_val_bm0).astype(np.float64)
        else:
            raw_m = bst.predict(dtest_val_bm0, output_margin=True).astype(np.float64)
            mu_l = np.exp(np.clip(raw_m, -20.0, 20.0))
        a_l = np.zeros(len(val_df), dtype=np.float64) if m == "B3" else alpha_2017q1
        locked_preds[f"{m}_locked_2017Q1"] = (mu_l, a_l)

    # =========================================================================
    # 5. Unified Probabilistic Scoring, Regime/Outlier Sensitivity & Bootstrap
    # =========================================================================
    print("\n=== Computing Unified Probabilistic Scorecard & Bootstrap ===", flush=True)
    # Assemble all primary models for full evaluation
    eval_registry = [
        # Phase 10B exact baselines
        ("xgb", "B0_Global", p10b_base["B0_Global"][0], p10b_base["B0_Global"][1], "Phase 10B B (Mature Pois + Global NB2)"),
        ("xgb", "B0_Group", p10b_base["B0_Group"][0], p10b_base["B0_Group"][1], "Phase 10B C (Mature Pois + Group NB2)"),
        ("xgb", "B0_Linear", p10b_base["B0_Linear"][0], p10b_base["B0_Linear"][1], "Phase 10B D (Mature Pois + Linear NB2)"),
        # Controlled NB2 Mature baseline & B1-B6
        ("xgb", "B0_NB2", xgb_preds["B0_NB2"], global_alpha_val, "Mature-only NB2 custom obj + Global alpha"),
        ("xgb", "B1", xgb_preds["B1"], global_alpha_val, "Immature ignore delay (p=1) + Global alpha"),
        ("xgb", "B2", xgb_preds["B2"], global_alpha_val, "Immature y_obs/p (Quasi-Poisson/Deviance) + Global alpha"),
        ("xgb", "B3", xgb_preds["B3"], np.zeros_like(global_alpha_val), "Immature Poisson Thinning (alpha=0, pure Poisson)"),
        ("xgb", "B3_GlobalNB", xgb_preds["B3"], global_alpha_val, "Immature Poisson Thinning mean + Global NB2 alpha (diagnostic)"),
        ("xgb", "B4", xgb_preds["B4"], global_alpha_val, "Immature NB2 Thinning + original Global alpha"),
        ("xgb", "B4_reest", xgb_preds["B4"], reest_alpha_val["B4"], "Immature NB2 Thinning + 13w OOF re-estimated alpha"),
        ("xgb", "B5", xgb_preds["B5"], global_alpha_val, "Immature Beta-Binomial MM (alpha_eff) + original Global alpha"),
        ("xgb", "B5_reest", xgb_preds["B5"], reest_alpha_val["B5"], "Immature Beta-Binomial MM + 13w OOF re-estimated alpha"),
        ("xgb", "B6", xgb_preds["B6"], global_alpha_val, f"Immature Beta-NB2 Exact Quadrature (n={N_QUAD_B6}) + original Global alpha"),
    ]
    for k, (mu_a, al_a) in abl_preds.items():
        eval_registry.append(("ablation", k, mu_a, al_a, f"Ablation/Overlay {k}"))

    scorecard_rows = []
    weekly_store = {}
    per_store = {}

    for track, name, mu_v, al_v, note in eval_registry:
        per, summ = full_prob_scorecard(y_val, mu_v, al_v, use_cuda=True)
        scorecard_rows.append(dict(track=track, model=name, note=note, **summ))
        # Store weekly aggregated metrics for paired block bootstrap
        weekly_store[name] = dict(
            nll=per["nll"].reshape(157, G).mean(1),
            rps=per["rps"].reshape(157, G).mean(1),
            mse=per["se"].reshape(157, G).mean(1),
            mae=per["ae"].reshape(157, G).mean(1),
            dev=per["dev"].reshape(157, G).mean(1),
            bias=per["signed"].reshape(157, G).mean(1),
            zero_gap=(per["p0"] - per["is_zero"]).reshape(157, G).mean(1),
        )
        if name in ("B0_Global", "B0_NB2", "B1", "B2", "B3", "B4", "B5", "B6"):
            per_store[name] = (per, ranking_masks(mu_v))

    # MLP track: seed-mean primary evaluation (exact Phase 10B convention!)
    if not skip_mlp:
        for m in mlp_models:
            name = f"MLP_{m}"
            seed_summs = []
            seed_weekly = []
            for s in SEEDS:
                mu_s, al_s = mlp_preds[m][s]
                if m == "B3":
                    al_s = np.zeros_like(mu_s)
                per_s, summ_s = full_prob_scorecard(y_val, mu_s, al_s, use_cuda=True)
                seed_summs.append(summ_s)
                seed_weekly.append(
                    dict(
                        nll=per_s["nll"].reshape(157, G).mean(1),
                        rps=per_s["rps"].reshape(157, G).mean(1),
                        mse=per_s["se"].reshape(157, G).mean(1),
                        mae=per_s["ae"].reshape(157, G).mean(1),
                        dev=per_s["dev"].reshape(157, G).mean(1),
                        bias=per_s["signed"].reshape(157, G).mean(1),
                        zero_gap=(per_s["p0"] - per_s["is_zero"]).reshape(157, G).mean(1),
                    )
                )
            # Average scorecard across 3 seeds
            avg_summ = {k: float(np.mean([d[k] for d in seed_summs])) for k in seed_summs[0]}
            avg_summ["n"] = 94671
            scorecard_rows.append(
                dict(track="mlp_3seed_mean", model=name, note=f"PyTorch Dual-Head MLP {m} (3-seed mean)", **avg_summ)
            )
            weekly_store[name] = {
                k: np.mean([sw[k] for sw in seed_weekly], axis=0) for k in seed_weekly[0]
            }

    scorecard_df = pd.DataFrame(scorecard_rows)
    save_csv(scorecard_df, "probabilistic_metrics_p11b")

    # Save main XGB predictions parquet for reproducibility & audit tests
    pred_out = val_df[["week_start", "geoid", "quarter", "target"]].copy()
    pred_out["B0_Global_mu"] = p10b_base["B0_Global"][0]
    pred_out["global_alpha"] = global_alpha_val
    for m in xgb_models:
        pred_out[f"{m}_mu"] = xgb_preds[m]
    pred_out["B4_reest_alpha"] = reest_alpha_val["B4"]
    pred_out.to_parquet(O / "validation_predictions_p11b.parquet", compression="zstd", index=False)

    # =========================================================================
    # 6. Regime, Quarterly Trajectory, Extreme Outlier & Locked Sensitivity
    # =========================================================================
    sens_rows = []
    # (a) 12-quarter trajectories for B0_Global, B0_NB2, B1, B2, B3, B4, B5, B6
    for name, (per, ranks) in per_store.items():
        for q_str in VAL_QUARTERS:
            q_idx = np.flatnonzero(val_df["quarter"].values == q_str)
            s = summarize_scorecard(per, q_idx, ranks)
            sens_rows.append(dict(slice_type="quarter", slice_name=q_str, model=name, **s))

        # (b) Trend inflection slices: 2017 (stable/low), 2018Q4-2019Q4 (upward shift / 2018Q4 macro shift), 2019 (peak year)
        for sname, mask_arr in [
            ("year_2017", val_df["week_start"].dt.year.values == 2017),
            ("year_2018", val_df["week_start"].dt.year.values == 2018),
            ("year_2019", val_df["week_start"].dt.year.values == 2019),
            ("shift_2018Q4_2019Q4", val_df["quarter"].isin(["2018Q4", "2019Q1", "2019Q2", "2019Q3", "2019Q4"]).values),
            ("drop_acl_2019_09_30_cbg", ~((val_df["geoid"].values == "484530019113") & (val_df["week_start"].values == np.datetime64("2019-09-30")))),
            ("drop_acl_2019_09_30_week", ~(val_df["week_start"].values == np.datetime64("2019-09-30"))),
        ]:
            idx = np.flatnonzero(mask_arr)
            s = summarize_scorecard(per, idx, ranks)
            sens_rows.append(dict(slice_type="regime_or_outlier", slice_name=sname, model=name, **s))

    # (c) Locked Training Set sensitivity
    for lname, (mu_l, al_l) in locked_preds.items():
        _, s = full_prob_scorecard(y_val, mu_l, al_l, use_cuda=True)
        sens_rows.append(dict(slice_type="locked_training_set", slice_name="locked_all_94671", model=lname, **s))

    sens_df = pd.DataFrame(sens_rows)
    save_csv(sens_df, "regime_and_outlier_sensitivity")

    # =========================================================================
    # 7. Paired Moving-Block Bootstrap (13w primary, 4w & 26w sensitivity, 5,000 draws)
    # =========================================================================
    ix_map = load_bootstrap_indices()
    # Clearly distinguish pre-specified primary comparisons vs exploratory comparisons
    primary_pairs = [
        ("B4", "B0_Global"),
        ("B5", "B0_Global"),
        ("B6", "B0_Global"),
        ("B5", "B4"),
        ("B6", "B5"),
        ("B4", "B0_NB2"),
        ("B5", "B0_NB2"),
        ("B6", "B0_NB2"),
    ]
    exploratory_pairs = [
        ("B1", "B0_Global"),
        ("B2", "B0_Global"),
        ("B3", "B0_Global"),
        ("B0_NB2", "B0_Global"),
        ("B4_reest", "B4"),
        ("B3_GlobalNB", "B0_Global"),
        ("B6", "B4"),
        ("B4_F3", "B0_NB2_F3"),
        ("B5_F3", "B0_NB2_F3"),
        ("B4_F4", "B0_NB2_F4"),
        ("B5_F4", "B0_NB2_F4"),
        ("B5_F4", "B0_Global"),
    ]
    if not skip_mlp:
        exploratory_pairs.extend(
            [
                ("MLP_B1", "MLP_B0"),
                ("MLP_B3", "MLP_B0"),
                ("MLP_B4", "MLP_B0"),
                ("MLP_B5", "MLP_B0"),
                ("MLP_B6", "MLP_B0"),
                ("MLP_B5", "MLP_B4"),
                ("MLP_B6", "MLP_B5"),
            ]
        )

    boot_rows = []
    for is_primary, pairs in [(True, primary_pairs), (False, exploratory_pairs)]:
        for cand, ref in pairs:
            if cand not in weekly_store or ref not in weekly_store:
                continue
            wc = weekly_store[cand]
            wr = weekly_store[ref]
            for block, ix in ix_map.items():
                for met in ("nll", "rps", "rmse", "mae", "dev", "bias", "abs_bias"):
                    if met == "rmse":
                        vc, vr = wc["mse"], wr["mse"]
                        p_c, p_r = float(np.sqrt(vc.mean())), float(np.sqrt(vr.mean()))
                        d_draws = np.sqrt(vc[ix].mean(1)) - np.sqrt(vr[ix].mean(1))
                    elif met == "abs_bias":
                        vc, vr = wc["bias"], wr["bias"]
                        p_c, p_r = float(abs(vc.mean())), float(abs(vr.mean()))
                        d_draws = np.abs(vc[ix].mean(1)) - np.abs(vr[ix].mean(1))
                    else:
                        vc, vr = wc[met], wr[met]
                        p_c, p_r = float(vc.mean()), float(vr.mean())
                        d_draws = vc[ix].mean(1) - vr[ix].mean(1)
                    lo, hi = np.quantile(d_draws, [0.025, 0.975])
                    rel_pct = float(100.0 * (p_r - p_c) / abs(p_r)) if abs(p_r) > 1e-12 and met != "bias" else np.nan
                    boot_rows.append(
                        dict(
                            test_tier="prespecified_primary" if (is_primary and block == 13 and met in ("nll", "rps")) else ("prespecified_secondary" if is_primary else "exploratory"),
                            comparison=f"{cand}-{ref}",
                            candidate_model=cand,
                            reference_model=ref,
                            metric=met,
                            block=block,
                            draws=len(ix),
                            candidate=p_c,
                            reference=p_r,
                            delta=p_c - p_r,
                            relative_gain_pct=rel_pct,
                            ci_lower=float(lo),
                            ci_upper=float(hi),
                            excludes_zero=bool(lo > 0 or hi < 0),
                        )
                    )

    boot_df = pd.DataFrame(boot_rows)
    save_csv(boot_df, "bootstrap_results_p11b")
    if manifest_rows:
        save_csv(manifest_rows, "training_manifest_p11b")

    print("\n=== Key Probabilistic Scorecard Summary ===")
    cols_show = ["track", "model", "mean_nll", "discrete_rps", "rmse", "mae", "mean_bias", "zero_bias", "pit_ks", "right_tail_pit_height", "hit10"]
    print(scorecard_df[cols_show].to_string(index=False))
    print("\n=== Pre-specified Primary Bootstrap (13w, NLL & RPS) ===")
    print(boot_df[boot_df["test_tier"] == "prespecified_primary"][["comparison", "metric", "delta", "relative_gain_pct", "ci_lower", "ci_upper", "excludes_zero"]].to_string(index=False))
    print(f"\nPhase 11B run complete in {time.perf_counter() - t_all:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Phase 11B Delay-Aware Likelihood Runner")
    parser.add_argument("--resume", action="store_true", default=True, help="Reuse cached model checkpoints")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Re-run all models from scratch")
    parser.add_argument("--skip-mlp", action="store_true", help="Skip PyTorch MLP track (debug only)")
    args = parser.parse_args()
    run_all(resume=args.resume, skip_mlp=args.skip_mlp)


if __name__ == "__main__":
    main()
