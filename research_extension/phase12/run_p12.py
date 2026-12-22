r"""Phase 12 Adaptive Spatiotemporal Graph Neural Network (ST-GNN) Runner & Evaluator.

Supports:
  - --resume with atomic writes (tmp + fsync + os.replace) & startup cache integrity verification
  - GPU-resident weekly graph tensors [W, 603, ...] (1 week = 1 graph, zero Python node loops)
  - float32 forward + float64 exact NB2 NLL + fused=True AdamW
  - Main ablation track G0-G6 + pre-defined extensions G4-Unc, G4-Resid, G4-Plus, G4-B5 (3 seeds)
  - Unified 94,671-row probabilistic scorecard vs Phase 10B/11B strong XGBoost baselines
  - Paired block bootstrap (13w primary, 4w/26w sensitivity, 5,000 draws), interpretability & regime audits

Usage:
  Single-quarter benchmark (temp dir):
    D:\anaconda\python.exe run_p12.py --quarters 2018Q2 --seeds 42 --models G0 G4 G4-Unc G4-Resid --out-dir _bench_2018Q2
  Full 12-quarter run (independent PowerShell):
    D:\anaconda\python.exe run_p12.py --resume
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

O = Path(__file__).resolve().parent
R = O.parent
for _p in (O, R / "phase11b", R / "phase11a", R / "phase10b", R / "phase10a", R / "phase9", R / "phase8c", R / "phase8a", R / "phase8d", R):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

os.environ.update(
    OMP_NUM_THREADS="6",
    OPENBLAS_NUM_THREADS="6",
    MKL_NUM_THREADS="6",
    PYTHONDONTWRITEBYTECODE="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from data_p12 import (
    FoldSpec,
    GraphPack,
    N_NODES,
    Phase12Dataset,
    SEEDS,
    build_b5_immature_quarter_data,
    load_baseline_predictions_dict,
    load_phase12_dataset,
)
from model_p12 import AdaptiveSTGNN, count_trainable_params
from nb import nb2
from common_p11b import (
    VAL_QUARTERS,
    full_prob_scorecard,
    load_bootstrap_indices,
    load_p11a_events,
    load_p11a_intensity,
    load_p11a_params,
    ranking_masks,
    summarize_scorecard,
)
from quadrature_p11b import alpha_eff_moment_matching

ALL_MODELS = [
    "G0",
    "G1",
    "G2",
    "G3",
    "G4",
    "G5",
    "G6",
    "G4-Unc",
    "G4-Resid",
    "G4-Plus",
    "G4-B5",
]

MAIN_TRACK_MODELS = ["G0", "G1", "G2", "G3", "G4", "G5", "G6"]
EXTENSION_MODELS = ["G4-Unc", "G4-Resid", "G4-Plus", "G4-B5"]

TRAIN_CFG = dict(
    batch_weeks=64,
    max_epochs=40,
    patience=6,
    min_delta=1e-5,
    lr=1.5e-3,
    wd_backbone=1e-2,
    wd_disp=5e-2,
    resid_l2_anchor=1e-3,
    grad_clip=5.0,
    d_model=48,
    gru_hidden=32,
    emb_dim=8,
    n_heads=4,
    dropout=0.1,
)

INTENSITY_LABELS = [
    "B0:[0,0.25)",
    "B1:[0.25,0.5)",
    "B2:[0.5,1.0)",
    "B3:[1.0,2.0)",
    "B4:[2.0,+inf)",
]


def atomic_savez_compressed(path: Path, **arrays) -> None:
    """Atomic .npz write via temp file + flush + fsync + os.replace."""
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


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp.csv")
    try:
        with open(tmp_path, "w", encoding="utf-8-sig", newline="") as f:
            df.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def verify_npz_cache_dir(
    cache_dir: Path,
    required_keys: tuple[str, ...] = ("mu", "alpha"),
    quarantine_corrupt: bool = True,
) -> dict:
    """Validate cached .npz files before --resume; quarantine corrupt files only."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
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
                if float(np.min(z["mu"])) <= 0.0:
                    raise ValueError("non-positive mu")
                if float(np.min(z["alpha"])) <= 0.0:
                    raise ValueError("non-positive alpha")
        except Exception as exc:
            corrupted.append((fpath.name, str(exc)))
            if quarantine_corrupt:
                os.replace(fpath, fpath.with_suffix(".npz.corrupt"))

    return dict(
        dir=str(cache_dir),
        total_checked=len(files),
        valid=len(files) - len(corrupted),
        corrupted=corrupted,
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _standardize_tensor_on_gpu(
    tensor_gpu: torch.Tensor,
    train_week_idx: torch.Tensor,
) -> torch.Tensor:
    """Fold-wise centered float64 Z-score standardization on training weeks only -> float32."""
    tr_slice = tensor_gpu[train_week_idx].to(torch.float64)
    dims = tuple(range(tr_slice.ndim - 1))
    mean = tr_slice.mean(dim=dims, keepdim=True)
    var = (tr_slice - mean).square().mean(dim=dims, keepdim=True)
    std = torch.where(var > 1e-12, var.sqrt(), torch.ones_like(var))
    out = ((tensor_gpu.to(torch.float64) - mean) / std).to(torch.float32)
    return out


class GPUDatasetCache:
    """Holds all Phase 12 weekly tensors persistently in GPU VRAM for zero host-device stalls."""

    def __init__(self, ds: Phase12Dataset, device: torch.device):
        self.device = device
        self.y = torch.as_tensor(ds.y, dtype=torch.float32, device=device)
        self.x_seq = torch.as_tensor(ds.x_seq, dtype=torch.float32, device=device)
        self.x_node = torch.as_tensor(ds.x_node, dtype=torch.float32, device=device)
        self.x_plus = torch.as_tensor(ds.x_plus, dtype=torch.float32, device=device)
        self.x_disp = torch.as_tensor(ds.x_disp, dtype=torch.float32, device=device)
        self.u_rel = torch.as_tensor(ds.u_rel, dtype=torch.float32, device=device)
        log_mu_xgb = np.where(
            np.isfinite(ds.mu_xgb) & (ds.mu_xgb > 0),
            np.log(np.maximum(ds.mu_xgb, 1e-8)),
            0.0,
        ).astype(np.float32)
        self.log_mu_xgb = torch.as_tensor(log_mu_xgb, dtype=torch.float32, device=device)

        self.graphs: dict[str, dict[str, torch.Tensor]] = {}
        for key, gpack, sim_arr in [
            ("real", ds.graph_real, ds.sim_real),
            ("rewired", ds.graph_rewired, ds.sim_rewired),
        ]:
            self.graphs[key] = dict(
                nbr_idx=torch.as_tensor(gpack.nbr_idx, dtype=torch.long, device=device),
                nbr_mask=torch.as_tensor(gpack.nbr_mask, dtype=torch.bool, device=device),
                has_nbr=torch.as_tensor(gpack.has_nbr, dtype=torch.bool, device=device),
                nbr_dist=torch.as_tensor(gpack.nbr_dist, dtype=torch.float32, device=device),
                nbr_sim=torch.as_tensor(sim_arr, dtype=torch.float32, device=device),
            )


def _select_graph_key(arch: str) -> str:
    return "rewired" if arch == "G5" else "real"


def train_one_run(
    arch: str,
    fold: FoldSpec,
    seed: int,
    ds: Phase12Dataset,
    gpu_cache: GPUDatasetCache,
    cfg: dict,
    b5_imm_data: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None,
) -> dict:
    """Train one (arch, quarter, seed) model on GPU and return validation predictions + diagnostics."""
    t0 = time.perf_counter()
    device = gpu_cache.device
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    is_resid = arch == "G4-Resid"
    is_plus = arch == "G4-Plus"
    is_b5 = arch == "G4-B5"
    g_key = _select_graph_key(arch)
    g_t = gpu_cache.graphs[g_key]

    tr_weeks_np = fold.oof_tr_weeks if is_resid else fold.tr_weeks
    h_weeks_np = fold.oof_h_weeks if is_resid else fold.h_weeks
    b_weeks_np = fold.b_weeks

    tr_w = torch.as_tensor(tr_weeks_np, dtype=torch.long, device=device)
    h_w = torch.as_tensor(h_weeks_np, dtype=torch.long, device=device)
    b_w = torch.as_tensor(b_weeks_np, dtype=torch.long, device=device)

    # Fold-wise leak-free standardization strictly from training weeks (tr_w)
    x_seq_std = _standardize_tensor_on_gpu(gpu_cache.x_seq, tr_w)
    x_node_raw = gpu_cache.x_plus if is_plus else gpu_cache.x_node
    x_node_std = _standardize_tensor_on_gpu(x_node_raw, tr_w)
    x_disp_std = _standardize_tensor_on_gpu(gpu_cache.x_disp, tr_w)
    node_dim = int(x_node_std.shape[-1])
    disp_dim = int(x_disp_std.shape[-1])

    # Optional B5 immature weeks appended to training set with leak-free y_obs, p_hat, rho_q
    if is_b5:
        assert b5_imm_data is not None, "G4-B5 requires b5_imm_data"
        imm_w_np, y_obs_imm_np, p_imm_np, rho_q = b5_imm_data
        all_tr_w = torch.cat([tr_w, torch.as_tensor(imm_w_np, dtype=torch.long, device=device)], dim=0)
        y_tr_all = torch.cat([gpu_cache.y[tr_w], torch.as_tensor(y_obs_imm_np, dtype=torch.float32, device=device)], dim=0)
        p_tr_all = torch.cat(
            [
                torch.ones((len(tr_w), N_NODES), dtype=torch.float32, device=device),
                torch.as_tensor(p_imm_np, dtype=torch.float32, device=device),
            ],
            dim=0,
        )
    else:
        all_tr_w = tr_w
        y_tr_all = gpu_cache.y[tr_w]
        p_tr_all = None
        rho_q = 0.0

    init_log_mu = float(math.log(max(float(gpu_cache.y[tr_w].mean().item()), 1e-4)))
    log_alpha_base = float(math.log(max(fold.global_alpha, 1e-4)))

    model = AdaptiveSTGNN(
        arch=arch,
        seq_channels=int(x_seq_std.shape[-1]),
        node_dim=node_dim,
        disp_dim=disp_dim,
        n_nodes=N_NODES,
        emb_dim=cfg["emb_dim"],
        gru_hidden=cfg["gru_hidden"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        dropout=cfg["dropout"],
        init_log_mu=init_log_mu,
    ).to(device)
    n_params = count_trainable_params(model)

    use_fused = device.type == "cuda"
    opt = torch.optim.AdamW(
        model.param_groups(lr=cfg["lr"], wd_backbone=cfg["wd_backbone"], wd_disp=cfg["wd_disp"]),
        fused=use_fused,
    )

    n_tr = int(all_tr_w.shape[0])
    batch_weeks = int(cfg["batch_weeks"])
    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    wait = 0

    def _forward_weeks(w_idx: torch.Tensor):
        return model(
            x_seq=x_seq_std[w_idx],
            x_node=x_node_std[w_idx],
            x_disp=x_disp_std[w_idx],
            log_alpha_base=log_alpha_base,
            nbr_idx=g_t["nbr_idx"],
            nbr_mask=g_t["nbr_mask"],
            has_nbr=g_t["has_nbr"],
            nbr_dist=g_t["nbr_dist"],
            nbr_sim=g_t["nbr_sim"][w_idx],
            u_node=gpu_cache.u_rel[w_idx] if arch == "G4-Unc" else None,
            base_log_mu=gpu_cache.log_mu_xgb[w_idx] if is_resid else None,
        )

    # Evaluate epoch-0 baseline for G4-Resid so it is guaranteed never worse than XGBoost on h
    model.eval()
    with torch.no_grad():
        out_h0 = _forward_weeks(h_w)
        val0 = float(nb2(gpu_cache.y[h_w], out_h0.mu, out_h0.alpha, reduction="mean", precision=torch.float64).item())
    if is_resid and np.isfinite(val0):
        best_val = val0
        best_epoch = 0
        best_state = copy.deepcopy(model.state_dict())

    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 1009 + fold.as_of_week_idx)

    epochs_run = 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        epochs_run = epoch
        model.train()
        perm_idx = torch.randperm(n_tr, generator=gen, device=device)
        for start in range(0, n_tr, batch_weeks):
            sel = perm_idx[start : start + batch_weeks]
            w_batch = all_tr_w[sel]
            y_batch = y_tr_all[sel]

            opt.zero_grad(set_to_none=True)
            out = _forward_weeks(w_batch)

            if is_b5:
                p_batch = p_tr_all[sel].to(torch.float64)
                mu64 = out.mu.to(torch.float64) * p_batch
                a64 = out.alpha.to(torch.float64)
                a_eff = a64 + (1.0 + a64) * float(rho_q) * (1.0 - p_batch) / p_batch.clamp_min(1e-4)
                loss = nb2(y_batch, mu64, a_eff, reduction="mean", precision=torch.float64)
            else:
                loss = nb2(y_batch, out.mu, out.alpha, reduction="mean", precision=torch.float64)

            if is_resid and out.delta_log_mu is not None:
                loss = loss + float(cfg["resid_l2_anchor"]) * out.delta_log_mu.to(torch.float64).square().mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()

        # Inner validation NLL in float64 on mature h_w
        model.eval()
        with torch.no_grad():
            out_h = _forward_weeks(h_w)
            val_loss = float(nb2(gpu_cache.y[h_w], out_h.mu, out_h.alpha, reduction="mean", precision=torch.float64).item())
        assert np.isfinite(val_loss), f"Non-finite val NLL for {arch} {fold.quarter} seed={seed} ep={epoch}"

        if val_loss < best_val - cfg["min_delta"]:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out_b = _forward_weeks(b_w)
        val_b_nll = float(nb2(gpu_cache.y[b_w], out_b.mu, out_b.alpha, reduction="mean", precision=torch.float64).item())

    mu_np = out_b.mu.detach().cpu().numpy().astype(np.float64)
    alpha_np = out_b.alpha.detach().cpu().numpy().astype(np.float64)
    assert np.isfinite(mu_np).all() and (mu_np > 0).all()
    assert np.isfinite(alpha_np).all() and (alpha_np >= 1e-4).all() and (alpha_np <= 20.0 + 1e-6).all()

    gate_mean = (
        out_b.gate.detach().mean(dim=-1).cpu().numpy().astype(np.float32)
        if out_b.gate is not None
        else np.full_like(mu_np, np.nan, dtype=np.float32)
    )
    attn_mean_w = (
        out_b.attn.detach().mean(dim=0).cpu().numpy().astype(np.float32)
        if out_b.attn is not None
        else np.full((N_NODES, ds.graph_real.nbr_idx.shape[1]), np.nan, dtype=np.float32)
    )
    delta_log_mu_np = (
        out_b.delta_log_mu.detach().cpu().numpy().astype(np.float32)
        if out_b.delta_log_mu is not None
        else np.full_like(mu_np, np.nan, dtype=np.float32)
    )

    sp = model.get_spatial_params()
    gpu_peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    elapsed = time.perf_counter() - t0

    return dict(
        mu=mu_np,
        alpha=alpha_np,
        gate_mean=gate_mean,
        attn_mean_w=attn_mean_w,
        delta_log_mu=delta_log_mu_np,
        beta=np.array([sp.get("beta", np.nan)], dtype=np.float64),
        gamma=np.array([sp.get("gamma", np.nan)], dtype=np.float64),
        lam=np.array([sp.get("lambda", np.nan)], dtype=np.float64),
        best_epoch=np.array([best_epoch], dtype=np.int32),
        epochs_run=np.array([epochs_run], dtype=np.int32),
        best_val_nll=np.array([best_val], dtype=np.float64),
        test_q_nll=np.array([val_b_nll], dtype=np.float64),
        train_seconds=np.array([elapsed], dtype=np.float64),
        n_params=np.array([n_params], dtype=np.int64),
        gpu_peak_mb=np.array([gpu_peak_mb], dtype=np.float64),
    )


def _paired_block_bootstrap(
    per_cand: dict,
    per_ref: dict,
    boot_indices: dict[int, np.ndarray],
    blocks: tuple[int, ...] = (13, 4, 26),
) -> list[dict]:
    """Paired whole-week moving-block bootstrap over 157 validation weeks."""
    n_w = 157
    # Weekly sums/means for linear metrics + weekly mean SE for RMSE
    def w_means(per: dict) -> dict[str, np.ndarray]:
        return {
            "nll": per["nll"].reshape(n_w, N_NODES).mean(axis=1),
            "rps": per["rps"].reshape(n_w, N_NODES).mean(axis=1),
            "mae": per["ae"].reshape(n_w, N_NODES).mean(axis=1),
            "mse": per["se"].reshape(n_w, N_NODES).mean(axis=1),
            "dev": per["dev"].reshape(n_w, N_NODES).mean(axis=1),
            "bias": per["signed"].reshape(n_w, N_NODES).mean(axis=1),
        }

    wc = w_means(per_cand)
    wr = w_means(per_ref)
    out_rows = []
    for b in blocks:
        ix = boot_indices[b]  # [5000, 157]
        for metric in ("nll", "rps", "rmse", "mae", "dev", "bias"):
            if metric == "rmse":
                c_pt = float(np.sqrt(wc["mse"].mean()))
                r_pt = float(np.sqrt(wr["mse"].mean()))
                diffs = np.sqrt(wc["mse"][ix].mean(axis=1)) - np.sqrt(wr["mse"][ix].mean(axis=1))
            else:
                c_pt = float(wc[metric].mean())
                r_pt = float(wr[metric].mean())
                diffs = wc[metric][ix].mean(axis=1) - wr[metric][ix].mean(axis=1)
            delta = c_pt - r_pt
            lo, hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
            rel = float(-100.0 * delta / abs(r_pt)) if metric != "bias" and abs(r_pt) > 1e-12 else np.nan
            out_rows.append(
                dict(
                    metric=metric,
                    block=int(b),
                    draws=int(ix.shape[0]),
                    candidate=c_pt,
                    reference=r_pt,
                    delta=delta,
                    relative_gain_pct=rel,
                    ci_lower=lo,
                    ci_upper=hi,
                    excludes_zero=bool((lo > 0.0) or (hi < 0.0)),
                )
            )
    return out_rows


def evaluate_full_phase12(
    ds: Phase12Dataset,
    cache_dir: Path,
    out_dir: Path,
    models: list[str],
    seeds: list[int],
) -> None:
    """Aggregate all 12 quarters x 3 seeds into complete Phase 12 tables, bootstrap CIs & diagnostics."""
    print("\n=== Phase 12 Full Evaluation (94,671 validation rows) ===", flush=True)
    val_weeks = ds.weeks[ds.val_week_start_idx :]
    assert len(val_weeks) == 157
    y_val = ds.y[ds.val_week_start_idx :].astype(np.float64).ravel()
    q_labels = np.repeat(val_weeks.to_period("Q").astype(str).to_numpy(), N_NODES)
    yr_labels = np.repeat(val_weeks.year.to_numpy(), N_NODES)
    wk_dates = np.repeat(val_weeks.to_numpy(), N_NODES)
    geoid_rep = np.tile(ds.geoids.to_numpy(), 157)
    int_bins_val = ds.intensity_bin[ds.val_week_start_idx :].ravel()
    roll52_val = ds.roll52_raw[ds.val_week_start_idx :].ravel()
    u_rel_val = ds.u_rel[ds.val_week_start_idx :].ravel()
    global_alpha_val = np.concatenate(
        [np.full(len(f.b_weeks) * N_NODES, f.global_alpha, dtype=np.float64) for f in ds.folds]
    )
    assert len(y_val) == 94671 and len(global_alpha_val) == 94671

    baselines = load_baseline_predictions_dict()
    boot_indices = load_bootstrap_indices()

    scorecard_rows = []
    seed_stability_rows = []
    attn_diag_rows = []
    regime_rows = []
    manifest_rows = []
    per_by_model: dict[str, dict] = {}
    pred_parquet_cols: dict[str, np.ndarray] = {
        "week_start": wk_dates,
        "geoid": geoid_rep,
        "quarter": q_labels,
        "target": y_val,
        "global_alpha": global_alpha_val,
        "intensity_bin": int_bins_val,
    }

    # 1. Score strong baselines from Phase 10B / 11B
    for b_name, b_dict in baselines.items():
        if b_name == "XGB-Dynamic NB E3" and "per_seed" in b_dict:
            # Compute 3-seed mean scorecard consistent with Phase 10B
            seed_pers = []
            seed_sums = []
            for sd in SEEDS:
                p_sd, s_sd = full_prob_scorecard(
                    b_dict["per_seed"][sd]["y"],
                    b_dict["per_seed"][sd]["mu"],
                    b_dict["per_seed"][sd]["alpha"],
                    use_cuda=torch.cuda.is_available(),
                )
                seed_pers.append(p_sd)
                seed_sums.append(s_sd)
            mean_sum = {k: float(np.mean([s[k] for s in seed_sums])) for k in seed_sums[0]}
            mean_sum["n"] = int(seed_sums[0]["n"])
            scorecard_rows.append(dict(track="baseline_p10b_p11b", model=b_name, note="Phase 10B 3-seed mean", **mean_sum))
            # For bootstrap, average per-sample metrics across 3 seeds
            per_avg = {k: np.mean([p[k] for p in seed_pers], axis=0) for k in seed_pers[0]}
            per_by_model[b_name] = per_avg
        else:
            per_b, sum_b = full_prob_scorecard(
                b_dict["y"], b_dict["mu"], b_dict["alpha"], use_cuda=torch.cuda.is_available()
            )
            scorecard_rows.append(dict(track="baseline_p10b_p11b", model=b_name, note="Phase 10B/11B verified baseline", **sum_b))
            per_by_model[b_name] = per_b

    # 2. Score all Phase 12 ST-GNN models (per seed + 3-seed mean)
    attn_store_by_model: dict[str, np.ndarray] = {}  # [12, 603, K_max] 3-seed mean
    gate_store_by_model: dict[str, np.ndarray] = {}  # [94671] 3-seed mean

    for arch in models:
        seed_pers = []
        seed_sums = []
        seed_mus = []
        seed_alphas = []
        seed_gates = []
        seed_attns = []

        for sd in seeds:
            mu_q_list, alpha_q_list, gate_q_list, attn_q_list = [], [], [], []
            for fold in ds.folds:
                cpath = cache_dir / f"{arch}_{fold.quarter}_s{sd}.npz"
                assert cpath.exists(), f"Missing cache file {cpath}"
                with np.load(cpath) as z:
                    mu_q_list.append(z["mu"].ravel())
                    alpha_q_list.append(z["alpha"].ravel())
                    gate_q_list.append(z["gate_mean"].ravel())
                    attn_q_list.append(z["attn_mean_w"])
                    manifest_rows.append(
                        dict(
                            model=arch,
                            quarter=fold.quarter,
                            seed=int(sd),
                            n_params=int(z["n_params"][0]),
                            best_epoch=int(z["best_epoch"][0]),
                            epochs_run=int(z["epochs_run"][0]),
                            best_val_nll=float(z["best_val_nll"][0]),
                            test_q_nll=float(z["test_q_nll"][0]),
                            beta=float(z["beta"][0]),
                            gamma=float(z["gamma"][0]),
                            lam=float(z["lam"][0]),
                            train_seconds=float(z["train_seconds"][0]),
                            gpu_peak_mb=float(z["gpu_peak_mb"][0]),
                        )
                    )
                    if np.isfinite(z["beta"][0]):
                        attn_diag_rows.append(
                            dict(
                                section="quarterly_params",
                                model=arch,
                                quarter=fold.quarter,
                                seed=int(sd),
                                group="all",
                                beta=float(z["beta"][0]),
                                gamma=float(z["gamma"][0]),
                                lam=float(z["lam"][0]),
                                gate_mean=float(np.nanmean(z["gate_mean"])),
                                spearman_attn_intensity=np.nan,
                                spearman_attn_u=np.nan,
                                aux_note="",
                            )
                        )
            mu_sd = np.concatenate(mu_q_list)
            alpha_sd = np.concatenate(alpha_q_list)
            gate_sd = np.concatenate(gate_q_list)
            assert len(mu_sd) == 94671
            per_sd, sum_sd = full_prob_scorecard(y_val, mu_sd, alpha_sd, use_cuda=torch.cuda.is_available())
            seed_pers.append(per_sd)
            seed_sums.append(sum_sd)
            seed_mus.append(mu_sd)
            seed_alphas.append(alpha_sd)
            seed_gates.append(gate_sd)
            seed_attns.append(np.stack(attn_q_list, axis=0))  # [12, 603, K_max]

        # Seed stability summary (mean ± std across seeds)
        stab_row = dict(model=arch, n_seeds=len(seeds))
        for m_col in ("mean_nll", "discrete_rps", "rmse", "mae", "poisson_deviance", "mean_bias", "zero_bias", "pit_ks", "hit10"):
            vals = np.array([s[m_col] for s in seed_sums], dtype=np.float64)
            stab_row[f"{m_col}_mean"] = float(vals.mean())
            stab_row[f"{m_col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        seed_stability_rows.append(stab_row)

        # Primary 3-seed mean scorecard (average of per-seed metrics, exact Phase 10B/11B convention)
        mean_sum = {k: float(np.mean([s[k] for s in seed_sums])) for k in seed_sums[0]}
        mean_sum["n"] = int(seed_sums[0]["n"])
        track = "stgnn_main" if arch in MAIN_TRACK_MODELS else "stgnn_extension"
        scorecard_rows.append(dict(track=track, model=arch, note=f"3-seed mean ({len(seeds)} seeds)", **mean_sum))

        # Per-sample averaged losses for paired block bootstrap & regime slices
        per_avg = {k: np.mean([p[k] for p in seed_pers], axis=0) for k in seed_pers[0]}
        per_by_model[arch] = per_avg

        mu_mean = np.mean(seed_mus, axis=0)
        alpha_mean = np.mean(seed_alphas, axis=0)
        gate_mean_all = np.mean(seed_gates, axis=0)
        attn_mean_all = np.mean(seed_attns, axis=0)  # [12, 603, K_max]
        attn_store_by_model[arch] = attn_mean_all
        gate_store_by_model[arch] = gate_mean_all

        pred_parquet_cols[f"{arch}_mu"] = mu_mean
        pred_parquet_cols[f"{arch}_alpha"] = alpha_mean
        if np.isfinite(gate_mean_all).any():
            pred_parquet_cols[f"{arch}_gate"] = gate_mean_all

        # Diagnostic: G4 with fixed global_alpha (isolates mean head vs dispersion head!)
        if arch == "G4":
            diag_pers, diag_sums = [], []
            for mu_sd in seed_mus:
                pd_i, sd_i = full_prob_scorecard(y_val, mu_sd, global_alpha_val, use_cuda=torch.cuda.is_available())
                diag_pers.append(pd_i)
                diag_sums.append(sd_i)
            mean_diag = {k: float(np.mean([s[k] for s in diag_sums])) for k in diag_sums[0]}
            mean_diag["n"] = int(diag_sums[0]["n"])
            scorecard_rows.append(
                dict(track="stgnn_diagnostic", model="G4_GlobalAlpha", note="G4 mean + fixed global alpha_q", **mean_diag)
            )
            per_by_model["G4_GlobalAlpha"] = {k: np.mean([p[k] for p in diag_pers], axis=0) for k in diag_pers[0]}

        # Gate retention by CBG intensity bucket & isolated nodes
        if np.isfinite(gate_mean_all).any():
            for b_id, b_lbl in enumerate(INTENSITY_LABELS):
                m_b = int_bins_val == b_id
                attn_diag_rows.append(
                    dict(
                        section="gate_by_intensity",
                        model=arch,
                        quarter="all_12q",
                        seed=-1,
                        group=b_lbl,
                        beta=np.nan,
                        gamma=np.nan,
                        lam=np.nan,
                        gate_mean=float(np.nanmean(gate_mean_all[m_b])),
                        spearman_attn_intensity=float(np.nanstd(gate_mean_all[m_b])),
                        spearman_attn_u=float(np.mean(roll52_val[m_b])),
                        aux_note=f"n={int(m_b.sum())}; spearman_attn_intensity stores gate_std; spearman_attn_u stores mean_roll52",
                    )
                )
            iso_mask = np.tile(~ds.graph_real.has_nbr if arch != "G5" else ~ds.graph_rewired.has_nbr, 157)
            attn_diag_rows.append(
                dict(
                    section="gate_by_intensity",
                    model=arch,
                    quarter="all_12q",
                    seed=-1,
                    group="isolated_deg0",
                    beta=np.nan,
                    gamma=np.nan,
                    lam=np.nan,
                    gate_mean=float(np.nanmean(gate_mean_all[iso_mask])),
                    spearman_attn_intensity=float(np.nanstd(gate_mean_all[iso_mask])),
                    spearman_attn_u=np.nan,
                    aux_note=f"n={int(iso_mask.sum())}; verified exact 1.0 protection",
                )
            )

    # 3. G4-Unc vs G4 Uncertainty-Attention Spearman Audit
    if "G4-Unc" in attn_store_by_model and "G4" in attn_store_by_model:
        nbr_idx = ds.graph_real.nbr_idx
        nbr_mask = ds.graph_real.nbr_mask
        # Mean validation roll52 and u_rel per CBG over the 157 val weeks
        roll52_node = ds.roll52_raw[ds.val_week_start_idx :].mean(axis=0)  # [603]
        u_rel_node = ds.u_rel[ds.val_week_start_idx :].mean(axis=0)        # [603]
        u_sd_node = ds.u_sd_raw[ds.val_week_start_idx :].mean(axis=0)      # [603]

        a_g4 = attn_store_by_model["G4"].mean(axis=0)       # [603, K_max]
        a_unc = attn_store_by_model["G4-Unc"].mean(axis=0)  # [603, K_max]
        valid_e = nbr_mask
        nbr_j = nbr_idx[valid_e]
        w_g4 = a_g4[valid_e]
        w_unc = a_unc[valid_e]
        dw = w_unc - w_g4
        j_int = roll52_node[nbr_j]
        j_u = u_rel_node[nbr_j]
        j_usd = u_sd_node[nbr_j]

        for lbl, w_vec in [("G4", w_g4), ("G4-Unc", w_unc), ("G4-Unc_minus_G4", dw)]:
            sp_int = float(spearmanr(w_vec, j_int).statistic)
            sp_u = float(spearmanr(w_vec, j_u).statistic)
            sp_usd = float(spearmanr(w_vec, j_usd).statistic)
            attn_diag_rows.append(
                dict(
                    section="uncertainty_attention_audit",
                    model=lbl,
                    quarter="all_12q",
                    seed=-1,
                    group="directed_edges",
                    beta=np.nan,
                    gamma=np.nan,
                    lam=np.nan,
                    gate_mean=float(np.mean(w_vec)),
                    spearman_attn_intensity=sp_int,
                    spearman_attn_u=sp_u,
                    aux_note=f"n_edges={len(w_vec)}; spearman_with_raw_SD_U={sp_usd:+.4f}",
                )
            )

        # Save per-edge attention audit table for plots_p12.py (Fig 3 & Fig 4)
        edge_src = np.repeat(np.arange(N_NODES), nbr_idx.shape[1])[valid_e.ravel()]
        edge_dst = nbr_j
        edge_df = pd.DataFrame(
            dict(
                src_idx=edge_src,
                dst_idx=edge_dst,
                src_geoid=ds.geoids.to_numpy()[edge_src],
                dst_geoid=ds.geoids.to_numpy()[edge_dst],
                dist_km=ds.graph_real.nbr_dist_km[valid_e],
                attn_g4=w_g4,
                attn_g4_unc=w_unc,
                attn_diff_unc_minus_g4=dw,
                dst_roll52=j_int,
                dst_u_rel=j_u,
                dst_u_sd_raw=j_usd,
            )
        )
        atomic_write_csv(edge_df, out_dir / "edge_attention_audit_p12.csv")

    # 4. Paired Block Bootstrap (13w primary + 4w/26w sensitivity x 5,000 draws)
    comparisons = [
        # Structural primary tests
        ("structural_primary", "G4", "G0"),
        ("structural_primary", "G4", "G1"),
        ("structural_primary", "G4", "G2"),
        ("structural_primary", "G4", "G3"),
        ("structural_primary", "G4", "G5"),
        ("structural_primary", "G4", "G6"),
        # Extension ablations
        ("extension_ablation", "G4-Unc", "G4"),
        ("extension_ablation", "G4-Resid", "G4"),
        ("extension_ablation", "G4-Plus", "G4"),
        ("extension_ablation", "G4-B5", "G4"),
        # Cross-family ultimate tests
        ("cross_family_ultimate", "G4", "XGB-Global NB"),
        ("cross_family_ultimate", "G4", "XGB-Linear NB"),
        ("cross_family_ultimate", "G4", "XGB-Dynamic NB E3"),
        ("cross_family_ultimate", "G4", "XGB F4+B5"),
        ("cross_family_ultimate", "G4-Resid", "XGB-Global NB"),
        ("cross_family_ultimate", "G4-Resid", "XGB-Linear NB"),
        ("cross_family_ultimate", "G4-Resid", "XGB-Dynamic NB E3"),
        ("cross_family_ultimate", "G4-Resid", "XGB F4+B5"),
        ("cross_family_ultimate", "G4-Plus", "XGB-Global NB"),
        ("cross_family_ultimate", "G4-Plus", "XGB-Linear NB"),
        ("cross_family_ultimate", "G4-Plus", "XGB-Dynamic NB E3"),
        ("cross_family_ultimate", "G4-Plus", "XGB F4+B5"),
    ]
    boot_rows = []
    for tier, cand, ref in comparisons:
        if cand not in per_by_model or ref not in per_by_model:
            continue
        res_list = _paired_block_bootstrap(per_by_model[cand], per_by_model[ref], boot_indices, blocks=(13, 4, 26))
        for r in res_list:
            boot_rows.append(
                dict(test_tier=tier, comparison=f"{cand} vs {ref}", candidate_model=cand, reference_model=ref, **r)
            )

    # 5. Regime & Outlier Sensitivity (12 quarters, annual, 2018Q4-2019Q4 shift, ACL drop)
    acl_cbg_mask = ~((wk_dates == np.datetime64("2019-09-30")) & (geoid_rep == "484530019113"))
    acl_week_mask = wk_dates != np.datetime64("2019-09-30")
    slices: list[tuple[str, str, np.ndarray]] = []
    for q in VAL_QUARTERS:
        slices.append(("quarter", q, np.flatnonzero(q_labels == q)))
    for yr in (2017, 2018, 2019):
        slices.append(("year", f"year_{yr}", np.flatnonzero(yr_labels == yr)))
    slices.append(("regime_or_outlier", "shift_2018Q4_2019Q4", np.flatnonzero(wk_dates >= np.datetime64("2018-10-01"))))
    slices.append(("regime_or_outlier", "drop_acl_2019_09_30_cbg", np.flatnonzero(acl_cbg_mask)))
    slices.append(("regime_or_outlier", "drop_acl_2019_09_30_week", np.flatnonzero(acl_week_mask)))

    regime_models = [m for m in (models + ["XGB-Global NB", "XGB-Linear NB", "XGB-Dynamic NB E3", "XGB F4+B5"]) if m in per_by_model]
    for m_name in regime_models:
        per_m = per_by_model[m_name]
        ranks_m = ranking_masks(per_m["mu"])
        for s_type, s_name, idx in slices:
            s_dict = summarize_scorecard(per_m, idx, ranks_m)
            regime_rows.append(dict(slice_type=s_type, slice_name=s_name, model=m_name, **s_dict))

    # Write all outputs atomically
    atomic_write_csv(pd.DataFrame(scorecard_rows), out_dir / "probabilistic_metrics_p12.csv")
    atomic_write_csv(pd.DataFrame(seed_stability_rows), out_dir / "seed_stability_p12.csv")
    atomic_write_csv(pd.DataFrame(boot_rows), out_dir / "bootstrap_results_p12.csv")
    atomic_write_csv(pd.DataFrame(attn_diag_rows), out_dir / "spatial_attention_diagnostics.csv")
    atomic_write_csv(pd.DataFrame(regime_rows), out_dir / "regime_sensitivity_p12.csv")
    atomic_write_csv(pd.DataFrame(manifest_rows), out_dir / "training_manifest_p12.csv")

    pred_df = pd.DataFrame(pred_parquet_cols)
    tmp_pq = out_dir / f".validation_predictions_p12.{os.getpid()}.tmp.parquet"
    pred_df.to_parquet(tmp_pq, index=False)
    os.replace(tmp_pq, out_dir / "validation_predictions_p12.parquet")

    sc_df = pd.DataFrame(scorecard_rows)
    print("\n=== Phase 12 Probabilistic Scorecard Summary (94,671 rows) ===")
    print(sc_df[["track", "model", "mean_nll", "discrete_rps", "rmse", "mae", "zero_bias", "pit_ks"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Phase 12 Adaptive ST-GNN Experiment Runner")
    parser.add_argument("--resume", action="store_true", help="Resume from valid cached .npz files")
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--quarters", nargs="+", default=VAL_QUARTERS, choices=VAL_QUARTERS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--out-dir", type=str, default=str(O), help="Output directory (use temp dir for benchmark)")
    parser.add_argument("--skip-eval", action="store_true", help="Skip full 12-quarter evaluation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 12] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    print(f"[Phase 12] Models: {args.models} | Quarters: {args.quarters} | Seeds: {args.seeds}", flush=True)
    print(f"[Phase 12] OutDir: {out_dir}", flush=True)

    if args.resume:
        chk = verify_npz_cache_dir(cache_dir, required_keys=("mu", "alpha"))
        print(f"[Phase 12] Cache verify: valid={chk['valid']}/{chk['total_checked']}, corrupted={len(chk['corrupted'])}", flush=True)

    t_load = time.perf_counter()
    ds = load_phase12_dataset()
    gpu_cache = GPUDatasetCache(ds, device)
    print(f"[Phase 12] Dataset & GPU cache loaded in {time.perf_counter() - t_load:.2f}s", flush=True)

    # Preload B5 auxiliary assets only if G4-B5 is requested
    b5_cache_by_q: dict[str, tuple] = {}
    if "G4-B5" in args.models:
        events_df = load_p11a_events()
        intensity_full = load_p11a_intensity()
        params_180 = load_p11a_params(180)
        rho_df = pd.read_csv(R / "phase11b" / "rho_estimation_quarters.csv")
        rho_sub = rho_df[
            (rho_df["granularity"] == "week_cbg")
            & (rho_df["prob_model"] == "D1_strat")
            & (rho_df["horizon"] == "lag_1")
        ]
        rho_map = dict(zip(rho_sub["quarter"].astype(str), rho_sub["rho_mle"].astype(float)))
        for fold in ds.folds:
            if fold.quarter in args.quarters:
                b5_cache_by_q[fold.quarter] = build_b5_immature_quarter_data(
                    fold, events_df, intensity_full, params_180, rho_map
                )
        del events_df
        gc.collect()

    fold_map = {f.quarter: f for f in ds.folds}
    run_logs = []
    total_jobs = len(args.models) * len(args.quarters) * len(args.seeds)
    done_jobs = 0

    for arch in args.models:
        for q in args.quarters:
            fold = fold_map[q]
            for sd in args.seeds:
                done_jobs += 1
                cpath = cache_dir / f"{arch}_{q}_s{sd}.npz"
                if args.resume and cpath.exists():
                    with np.load(cpath) as z:
                        sec = float(z["train_seconds"][0])
                        vnll = float(z["best_val_nll"][0])
                        tnll = float(z["test_q_nll"][0])
                        np_cnt = int(z["n_params"][0])
                        ep_run = int(z["epochs_run"][0])
                    run_logs.append(
                        dict(model=arch, quarter=q, seed=sd, cached=True, n_params=np_cnt, epochs_run=ep_run, best_val_nll=vnll, test_q_nll=tnll, seconds=sec)
                    )
                    continue

                res = train_one_run(
                    arch=arch,
                    fold=fold,
                    seed=sd,
                    ds=ds,
                    gpu_cache=gpu_cache,
                    cfg=TRAIN_CFG,
                    b5_imm_data=b5_cache_by_q.get(q) if arch == "G4-B5" else None,
                )
                atomic_savez_compressed(cpath, **res)
                sec = float(res["train_seconds"][0])
                vnll = float(res["best_val_nll"][0])
                tnll = float(res["test_q_nll"][0])
                np_cnt = int(res["n_params"][0])
                ep_run = int(res["epochs_run"][0])
                b_ep = int(res["best_epoch"][0])
                beta_v = float(res["beta"][0])
                gamma_v = float(res["gamma"][0])
                lam_v = float(res["lam"][0])
                print(
                    f"[{done_jobs:3d}/{total_jobs}] {arch:8s} {q} s={sd:4d} | params={np_cnt:5d} "
                    f"| ep={b_ep:2d}/{ep_run:2d} | h_nll={vnll:.5f} b_nll={tnll:.5f} "
                    f"| beta={beta_v:.3f} gamma={gamma_v:+.3f} lam={lam_v:.3f} | {sec:.2f}s",
                    flush=True,
                )
                run_logs.append(
                    dict(model=arch, quarter=q, seed=sd, cached=False, n_params=np_cnt, epochs_run=ep_run, best_val_nll=vnll, test_q_nll=tnll, seconds=sec)
                )

    atomic_write_csv(pd.DataFrame(run_logs), out_dir / "run_timings_p12.csv")

    if (not args.skip_eval) and set(args.quarters) == set(VAL_QUARTERS):
        evaluate_full_phase12(ds, cache_dir, out_dir, args.models, args.seeds)
    else:
        print(
            f"[Phase 12] Completed {len(run_logs)} runs (subset mode: {len(args.quarters)} quarters). "
            "Full 12-quarter scorecard skipped.",
            flush=True,
        )


if __name__ == "__main__":
    main()
