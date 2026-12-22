"""Tasks 2 & 3: Vectorized Global Moran's I (with 999 batch permutations & paired block
Bootstrap) and Local Moran's I (LISA with strict conditional permutation & weekly BH-FDR).

Zero new dependencies: uses NumPy, SciPy, PyTorch (CUDA float64), Pandas.
"""

import json
import time

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import torch

from common import (
    MODELS,
    N_CBG,
    N_WEEKS,
    R,
    SEED,
    bh_fdr,
    intensity_bins,
    load_aligned_data,
    load_bootstrap_indices,
    save_csv,
    to_matrix,
)
from spatial import load_weights_npz


def _resolve_device(device="auto"):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def global_moran_batch(W_csr, X, n_perm=999, seed=SEED, device="auto", drop_islands=False, chunk_size=128):
    """Vectorized Global Moran's I across T columns with exact S0 and batch row permutations.

    Parameters
    ----------
    W_csr : scipy.sparse.spmatrix or np.ndarray, shape (N, N)
        Spatial weights matrix (typically row-normalized, zero diagonal).
    X : np.ndarray, shape (N,) or (N, T)
        Values for N regions over T periods.
    n_perm : int
        Number of random row permutations (default 999).
    seed : int
        Fixed RNG seed (default 42).
    device : str
        'auto', 'cuda', or 'cpu'.
    drop_islands : bool
        If True, restrict calculation to non-island nodes (row sum > 0).
        If False (default), retain all N nodes and use exact S0 = sum_{i,j} w_ij (never assume N/S0=1).
    """
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    X_arr = np.asarray(X, dtype=np.float64)
    squeeze_1d = X_arr.ndim == 1
    if squeeze_1d:
        X_arr = X_arr[:, None]

    W_dense = W_csr.toarray().astype(np.float64) if hasattr(W_csr, "toarray") else np.asarray(W_csr, dtype=np.float64)
    row_sums = W_dense.sum(axis=1)
    n_islands = int((row_sums == 0).sum())
    if drop_islands and n_islands > 0:
        keep = row_sums > 0
        W_dense = W_dense[np.ix_(keep, keep)]
        X_arr = X_arr[keep, :]
        row_sums = W_dense.sum(axis=1)

    N, T = X_arr.shape
    S0 = float(W_dense.sum())
    assert N >= 2, "Need at least 2 spatial units"
    assert S0 > 0.0, "Total weight S0 must be positive"

    Z = X_arr - X_arr.mean(axis=0, keepdims=True)
    den = np.sum(Z * Z, axis=0)  # (T,)
    valid = den > 1e-15
    e_analytic = -1.0 / (N - 1.0)

    I_obs = np.full(T, np.nan, dtype=np.float64)
    perm_mean = np.full(T, np.nan, dtype=np.float64)
    perm_sd = np.full(T, np.nan, dtype=np.float64)
    z_perm = np.full(T, np.nan, dtype=np.float64)
    p_pos = np.full(T, np.nan, dtype=np.float64)
    p_neg = np.full(T, np.nan, dtype=np.float64)
    p_two = np.full(T, np.nan, dtype=np.float64)

    if valid.any():
        Zv = Z[:, valid]
        den_v = den[valid]
        WZv = W_dense @ Zv
        num_v = np.sum(Zv * WZv, axis=0)
        I_v = (N / S0) * (num_v / den_v)
        I_obs[valid] = I_v

        if n_perm > 0:
            rng = np.random.default_rng(seed)
            # Generate deterministic (n_perm, N) row permutations
            perms = np.empty((n_perm, N), dtype=np.int64)
            for p in range(n_perm):
                perms[p] = rng.permutation(N)

            if dev == "cuda":
                torch.cuda.synchronize()
            W_t = torch.as_tensor(W_dense, dtype=torch.float64, device=dev)
            Z_t = torch.as_tensor(Zv, dtype=torch.float64, device=dev)
            den_t = torch.as_tensor(den_v, dtype=torch.float64, device=dev)
            scale = N / S0

            I_perm_chunks = []
            for start in range(0, n_perm, chunk_size):
                p_idx = torch.as_tensor(perms[start : start + chunk_size], dtype=torch.long, device=dev)
                Zp = Z_t[p_idx]  # (C, N, Tv)
                WZp = torch.matmul(W_t, Zp)  # (C, N, Tv) via batched DGEMM
                num_p = (Zp * WZp).sum(dim=1)  # (C, Tv)
                I_perm_chunks.append((scale * (num_p / den_t)).cpu().numpy())
            if dev == "cuda":
                torch.cuda.synchronize()
            I_perm = np.vstack(I_perm_chunks)  # (n_perm, Tv)

            pm = I_perm.mean(axis=0)
            ps = I_perm.std(axis=0, ddof=1)
            zp = np.where(ps > 1e-15, (I_v - pm) / ps, np.nan)
            ge = np.sum(I_perm >= I_v[None, :] - 1e-15, axis=0)
            le = np.sum(I_perm <= I_v[None, :] + 1e-15, axis=0)
            pp = (1.0 + ge) / (n_perm + 1.0)
            pn = (1.0 + le) / (n_perm + 1.0)
            pt = np.minimum(1.0, 2.0 * np.minimum(pp, pn))

            perm_mean[valid] = pm
            perm_sd[valid] = ps
            z_perm[valid] = zp
            p_pos[valid] = pp
            p_neg[valid] = pn
            p_two[valid] = pt

    elapsed = time.perf_counter() - t0
    out = dict(
        I=I_obs[0] if squeeze_1d else I_obs,
        e_analytic=e_analytic,
        N=N,
        S0=S0,
        n_islands=n_islands,
        perm_mean=perm_mean[0] if squeeze_1d else perm_mean,
        perm_sd=perm_sd[0] if squeeze_1d else perm_sd,
        z_perm=z_perm[0] if squeeze_1d else z_perm,
        p_pos=p_pos[0] if squeeze_1d else p_pos,
        p_neg=p_neg[0] if squeeze_1d else p_neg,
        p_two=p_two[0] if squeeze_1d else p_two,
        valid=bool(valid[0]) if squeeze_1d else valid,
        seconds=elapsed,
        device=dev,
    )
    return out


def local_moran_conditional(W_csr, X, n_perm=999, seed=SEED, device="auto"):
    """Local Moran's I (LISA) with STRICT conditional permutation (z_i held fixed).

    For each unit i with degree k_i > 0:
      - z_{i,t} = (x_{i,t} - mean_t) / sqrt(m_{2,t}), m_{2,t} = (1/N) sum_j (x_{j,t} - mean_t)^2
      - I_{i,t} = z_{i,t} * sum_j w_{ij} z_{j,t}  (satisfies (1/S0) sum_i I_{i,t} == I_global_t)
      - Conditional permutation fixes z_{i,t} and samples k_i distinct neighbors WITHOUT
        replacement from {0, ..., N-1} \\ {i} across n_perm replicates.
      - Applies weekly Benjamini-Hochberg FDR across all N regions.
    """
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    X_arr = np.asarray(X, dtype=np.float64)
    squeeze_1d = X_arr.ndim == 1
    if squeeze_1d:
        X_arr = X_arr[:, None]

    W = W_csr.tocsr().astype(np.float64)
    N, T = X_arr.shape
    S0 = float(W.sum())

    d = X_arr - X_arr.mean(axis=0, keepdims=True)
    m2 = np.mean(d * d, axis=0)  # (T,)
    valid_t = m2 > 1e-15

    Z = np.zeros_like(d)
    Z[:, valid_t] = d[:, valid_t] / np.sqrt(m2[valid_t])[None, :]
    WZ = W @ Z
    I_local = Z * WZ  # (N, T)

    # Quadrant encoding: 1=HH, 2=LL, 3=HL, 4=LH, 0=Neutral/Island
    deg = np.diff(W.indptr)
    quad = np.zeros((N, T), dtype=np.int8)
    non_island = deg > 0
    quad[non_island[:, None] & (Z > 0) & (WZ > 0)] = 1  # HH
    quad[non_island[:, None] & (Z < 0) & (WZ < 0)] = 2  # LL
    quad[non_island[:, None] & (Z > 0) & (WZ < 0)] = 3  # HL
    quad[non_island[:, None] & (Z < 0) & (WZ > 0)] = 4  # LH

    p_two = np.ones((N, T), dtype=np.float64)
    z_sim = np.zeros((N, T), dtype=np.float64)
    p_z_sim = np.ones((N, T), dtype=np.float64)
    if n_perm > 0 and valid_t.any():
        if dev == "cuda":
            torch.cuda.synchronize()
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        Z_t = torch.as_tensor(Z[:, valid_t], dtype=torch.float64, device=dev)  # (N, Tv)
        I_obs_t = torch.as_tensor(I_local[:, valid_t], dtype=torch.float64, device=dev)  # (N, Tv)
        Tv = Z_t.shape[1]
        p_valid = np.ones((N, Tv), dtype=np.float64)
        z_valid = np.zeros((N, Tv), dtype=np.float64)
        pz_valid = np.ones((N, Tv), dtype=np.float64)

        all_nodes_t = torch.arange(N, dtype=torch.long, device=dev)
        for i in range(N):
            start, end = W.indptr[i], W.indptr[i + 1]
            k_i = end - start
            if k_i == 0:
                continue
            w_vals = W.data[start:end]
            # Pool of N-1 indices strictly excluding i (z_i held fixed)
            pool_t = torch.cat([all_nodes_t[:i], all_nodes_t[i + 1 :]])
            # Exact without-replacement draw of k_i distinct neighbors via uniform topk
            keys = torch.rand((n_perm, N - 1), device=dev, generator=gen, dtype=torch.float32)
            part = torch.topk(keys, k_i, dim=1, largest=True, sorted=not np.allclose(w_vals, w_vals[0])).indices
            nbr_t = pool_t[part]  # (n_perm, k_i)

            if np.allclose(w_vals, w_vals[0]):
                lag_perm = Z_t[nbr_t].mean(dim=1) * float(w_vals.sum())  # (n_perm, Tv)
            else:
                wt = torch.as_tensor(w_vals, dtype=torch.float64, device=dev)[None, :, None]
                lag_perm = (Z_t[nbr_t] * wt).sum(dim=1)  # (n_perm, Tv)

            zi = Z_t[i]  # (Tv,)
            I_perm = zi[None, :] * lag_perm  # (n_perm, Tv)
            obs_i = I_obs_t[i][None, :]  # (1, Tv)
            ge = (I_perm >= obs_i - 1e-15).sum(dim=0).cpu().numpy()
            le = (I_perm <= obs_i + 1e-15).sum(dim=0).cpu().numpy()
            p_hi = (1.0 + ge) / (n_perm + 1.0)
            p_lo = (1.0 + le) / (n_perm + 1.0)
            pt_i = np.minimum(1.0, 2.0 * np.minimum(p_hi, p_lo))

            # Conditional permutation z-score (matches PySAL esda.Moran_Local z_sim / p_z_sim)
            pm = I_perm.mean(dim=0).cpu().numpy()
            ps = I_perm.std(dim=0, unbiased=True).cpu().numpy()
            obs_np = I_local[i, valid_t]
            zi_sim = np.divide(obs_np - pm, ps, out=np.zeros_like(obs_np), where=ps > 1e-15)
            pzi = 2.0 * sp_stats.norm.sf(np.abs(zi_sim))

            # If z_i == 0, local Moran's I is trivially 0 -> p = 1.0
            zero_zi = np.abs(Z[i, valid_t]) <= 1e-15
            pt_i[zero_zi] = 1.0
            zi_sim[zero_zi] = 0.0
            pzi[zero_zi] = 1.0
            p_valid[i] = pt_i
            z_valid[i] = zi_sim
            pz_valid[i] = pzi

        if dev == "cuda":
            torch.cuda.synchronize()
        p_two[:, valid_t] = p_valid
        z_sim[:, valid_t] = z_valid
        p_z_sim[:, valid_t] = pz_valid

    # Weekly Benjamini-Hochberg FDR across all N regions (both discrete pseudo-p and perm-z p)
    q_fdr = np.full((N, T), np.nan, dtype=np.float64)
    q_fdr_z = np.full((N, T), np.nan, dtype=np.float64)
    for t in range(T):
        if valid_t[t]:
            q_fdr[:, t] = bh_fdr(p_two[:, t])
            q_fdr_z[:, t] = bh_fdr(p_z_sim[:, t])

    elapsed = time.perf_counter() - t0
    if squeeze_1d:
        return dict(
            I_local=I_local[:, 0],
            z=Z[:, 0],
            Wz=WZ[:, 0],
            quad=quad[:, 0],
            p_two=p_two[:, 0],
            q_fdr=q_fdr[:, 0],
            z_sim=z_sim[:, 0],
            p_z_sim=p_z_sim[:, 0],
            q_fdr_z=q_fdr_z[:, 0],
            S0=S0,
            seconds=elapsed,
            device=dev,
        )
    return dict(
        I_local=I_local,
        z=Z,
        Wz=WZ,
        quad=quad,
        p_two=p_two,
        q_fdr=q_fdr,
        z_sim=z_sim,
        p_z_sim=p_z_sim,
        q_fdr_z=q_fdr_z,
        S0=S0,
        seconds=elapsed,
        device=dev,
    )


def summarize_weekly_moran(df_weekly):
    rows = []
    for (mat, series, rtype), g in df_weekly.groupby(["matrix", "series", "residual_type"], sort=False):
        I = g["moran_I"].to_numpy(dtype=np.float64)
        p_pos = g["p_pos"].to_numpy(dtype=np.float64)
        p_two = g["p_two"].to_numpy(dtype=np.float64)
        q25, q50, q75 = np.nanpercentile(I, [25, 50, 75])
        rows.append(
            dict(
                matrix=mat,
                series=series,
                residual_type=rtype,
                n_weeks=len(g),
                n_valid=int(np.isfinite(I).sum()),
                S0=float(g["S0"].iloc[0]),
                e_analytic=float(g["e_analytic"].iloc[0]),
                mean_I=float(np.nanmean(I)),
                sd_I=float(np.nanstd(I, ddof=1)),
                median_I=float(q50),
                q25_I=float(q25),
                q75_I=float(q75),
                iqr_I=float(q75 - q25),
                min_I=float(np.nanmin(I)),
                max_I=float(np.nanmax(I)),
                mean_z_perm=float(np.nanmean(g["z_perm"])),
                pct_sig_pos_005=float(np.mean(p_pos < 0.05)),
                pct_sig_pos_001=float(np.mean(p_pos < 0.01)),
                pct_sig_two_005=float(np.mean(p_two < 0.05)),
                pct_fdr_pos_005=float(np.mean(bh_fdr(p_pos) < 0.05)),
            )
        )
    return pd.DataFrame(rows)


def run_moran_bootstrap(weekly_df, boot_indices):
    """Paired moving-block Bootstrap (4/13/26 weeks, 5000 draws) on weekly Global Moran's I."""
    rows = []
    queen_df = weekly_df[weekly_df["matrix"] == "queen"].copy()
    series_map = {}
    for (s, rt), g in queen_df.groupby(["series", "residual_type"], sort=False):
        g = g.sort_values("week_start")
        assert len(g) == N_WEEKS
        series_map[(s, rt)] = g["moran_I"].to_numpy(dtype=np.float64)

    pairs = [
        ("xgboost", "poisson"),
        ("poisson_corrected", "xgboost"),
        ("mse_corrected", "xgboost"),
        ("mse_corrected", "mse_legacy"),
        ("poisson_corrected", "poisson"),
    ]

    for block, idx in boot_indices.items():
        # Individual series mean Moran's I CIs
        for (s, rt), vals in series_map.items():
            draws = vals[idx].mean(axis=1)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            pt = float(vals.mean())
            rows.append(
                dict(
                    block=block,
                    comparison_type="single",
                    residual_type=rt,
                    left=s,
                    right="none",
                    point=pt,
                    lower=float(lo),
                    upper=float(hi),
                    excludes_zero=bool(lo > 0 or hi < 0),
                )
            )
        # Paired model differences (left - right)
        for rt in ["raw", "pearson"]:
            for left, right in pairs:
                v_l = series_map[(left, rt)]
                v_r = series_map[(right, rt)]
                delta_draws = (v_l[idx] - v_r[idx]).mean(axis=1)
                lo, hi = np.quantile(delta_draws, [0.025, 0.975])
                pt = float((v_l - v_r).mean())
                rows.append(
                    dict(
                        block=block,
                        comparison_type="paired_diff",
                        residual_type=rt,
                        left=left,
                        right=right,
                        point=pt,
                        lower=float(lo),
                        upper=float(hi),
                        excludes_zero=bool(lo > 0 or hi < 0),
                    )
                )
            # Model vs Actual Count reduction (raw_residual - actual_count)
            v_act = series_map[("actual_count", "count")]
            for m in MODELS:
                v_m = series_map[(m, rt)]
                delta_draws = (v_m[idx] - v_act[idx]).mean(axis=1)
                lo, hi = np.quantile(delta_draws, [0.025, 0.975])
                rows.append(
                    dict(
                        block=block,
                        comparison_type="vs_actual",
                        residual_type=rt,
                        left=m,
                        right="actual_count",
                        point=float((v_m - v_act).mean()),
                        lower=float(lo),
                        upper=float(hi),
                        excludes_zero=bool(lo > 0 or hi < 0),
                    )
                )
    return pd.DataFrame(rows)


def main():
    t_all = time.perf_counter()
    bundle = load_aligned_data()
    weeks = bundle["weeks"]
    geoids = bundle["geoids"]
    y, mu = bundle["y"], bundle["mu"]
    raw_res, pearson_res = bundle["raw_res"], bundle["pearson_res"]
    feat = bundle["feat"]

    # Load spatial weights and assert exact GEOID order match
    weights = {}
    for wname in ["queen", "rook", "knn6", "knn4", "knn8"]:
        _, W, w_geoids, meta = load_weights_npz(R / f"spatial_weights_{wname}.npz")
        assert w_geoids.equals(geoids), f"GEOID ordering mismatch in {wname}"
        weights[wname] = (W, meta)

    # Assemble (603, 157) matrices
    mats = {("actual_count", "count"): to_matrix(y, weeks, geoids)}
    for m in MODELS:
        mats[(m, "raw")] = to_matrix(raw_res[m], weeks, geoids)
        mats[(m, "pearson")] = to_matrix(pearson_res[m], weeks, geoids)

    # --- Task 2: Global Moran's I (Primary Queen + Rook & KNN6 sensitivity) ---
    weekly_rows = []
    timings = {}
    dev_used = _resolve_device("auto")
    # Warm up CUDA context once before timing Global Moran's I
    if dev_used == "cuda":
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()

    queen_W, _ = weights["queen"]
    t_g_queen = time.perf_counter()
    for (series, rtype), X in mats.items():
        res = global_moran_batch(queen_W, X, n_perm=999, seed=SEED, device=dev_used)
        timings[f"global_queen_{series}_{rtype}_sec"] = res["seconds"]
        for t_idx, wk in enumerate(weeks):
            weekly_rows.append(
                dict(
                    matrix="queen",
                    series=series,
                    residual_type=rtype,
                    week_start=wk,
                    moran_I=float(res["I"][t_idx]),
                    e_analytic=float(res["e_analytic"]),
                    N=int(res["N"]),
                    S0=float(res["S0"]),
                    perm_mean=float(res["perm_mean"][t_idx]),
                    perm_sd=float(res["perm_sd"][t_idx]),
                    z_perm=float(res["z_perm"][t_idx]),
                    p_pos=float(res["p_pos"][t_idx]),
                    p_two=float(res["p_two"][t_idx]),
                )
            )
    timings["global_queen_total_sec"] = time.perf_counter() - t_g_queen

    # Sensitivity: Rook and KNN6 (and KNN4/KNN8) on actual_count and key models
    sens_targets = [
        ("actual_count", "count"),
        ("poisson", "raw"),
        ("poisson", "pearson"),
        ("xgboost", "raw"),
        ("xgboost", "pearson"),
        ("mse_corrected", "raw"),
        ("mse_corrected", "pearson"),
        ("poisson_corrected", "raw"),
        ("poisson_corrected", "pearson"),
    ]
    t_g_sens = time.perf_counter()
    for wname in ["rook", "knn6", "knn4", "knn8"]:
        Ww, _ = weights[wname]
        for series, rtype in sens_targets:
            res = global_moran_batch(Ww, mats[(series, rtype)], n_perm=999, seed=SEED, device=dev_used)
            for t_idx, wk in enumerate(weeks):
                weekly_rows.append(
                    dict(
                        matrix=wname,
                        series=series,
                        residual_type=rtype,
                        week_start=wk,
                        moran_I=float(res["I"][t_idx]),
                        e_analytic=float(res["e_analytic"]),
                        N=int(res["N"]),
                        S0=float(res["S0"]),
                        perm_mean=float(res["perm_mean"][t_idx]),
                        perm_sd=float(res["perm_sd"][t_idx]),
                        z_perm=float(res["z_perm"][t_idx]),
                        p_pos=float(res["p_pos"][t_idx]),
                        p_two=float(res["p_two"][t_idx]),
                    )
                )
    # Non-island subgraph sensitivity (N=600, S0=600) for Queen
    for series, rtype in sens_targets:
        res = global_moran_batch(queen_W, mats[(series, rtype)], n_perm=999, seed=SEED, device=dev_used, drop_islands=True)
        for t_idx, wk in enumerate(weeks):
            weekly_rows.append(
                dict(
                    matrix="queen_active600",
                    series=series,
                    residual_type=rtype,
                    week_start=wk,
                    moran_I=float(res["I"][t_idx]),
                    e_analytic=float(res["e_analytic"]),
                    N=int(res["N"]),
                    S0=float(res["S0"]),
                    perm_mean=float(res["perm_mean"][t_idx]),
                    perm_sd=float(res["perm_sd"][t_idx]),
                    z_perm=float(res["z_perm"][t_idx]),
                    p_pos=float(res["p_pos"][t_idx]),
                    p_two=float(res["p_two"][t_idx]),
                )
            )
    timings["global_sensitivity_total_sec"] = time.perf_counter() - t_g_sens

    weekly_df = pd.DataFrame(weekly_rows)
    weekly_df.to_parquet(R / "global_moran_weekly.parquet", index=False)
    summary_df = summarize_weekly_moran(weekly_df)
    save_csv(summary_df, "global_moran_summary")

    t_boot = time.perf_counter()
    boot_indices = load_bootstrap_indices()
    boot_df = run_moran_bootstrap(weekly_df, boot_indices)
    save_csv(boot_df, "moran_bootstrap")
    timings["moran_bootstrap_sec"] = time.perf_counter() - t_boot

    # --- Task 3: Local Moran's I (LISA) with Strict Conditional Permutation & Weekly BH-FDR ---
    lisa_targets = [
        ("actual_count", "count"),
        ("poisson", "raw"),
        ("poisson", "pearson"),
        ("xgboost", "raw"),
        ("xgboost", "pearson"),
        ("mse_corrected", "raw"),
        ("mse_corrected", "pearson"),
    ]
    # Forecast-time-visible initial intensity stratum (at 2017-01-02) & full validation average intensity
    init_intensity = feat.loc[weeks[0]].loc[geoids, "total_rolling_mean_52"].to_numpy(dtype=np.float64)
    init_bin = intensity_bins(pd.Series(init_intensity)).astype(str).to_numpy()
    mean_actual_cbg = mats[("actual_count", "count")].mean(axis=1)

    persist_rows = []
    t_lisa = time.perf_counter()
    for series, rtype in lisa_targets:
        X = mats[(series, rtype)]
        res = local_moran_conditional(queen_W, X, n_perm=999, seed=SEED, device=dev_used)
        timings[f"lisa_{series}_{rtype}_sec"] = res["seconds"]

        # Verify exact algebraic identity: (1/S0) * sum_i I_local[i,t] == I_global[t]
        g_check = weekly_df[
            (weekly_df["matrix"] == "queen")
            & (weekly_df["series"] == series)
            & (weekly_df["residual_type"] == rtype)
        ].sort_values("week_start")["moran_I"].to_numpy()
        np.testing.assert_allclose(res["I_local"].sum(axis=0) / res["S0"], g_check, rtol=1e-10, atol=1e-10)

        sig_fdr_perm = res["q_fdr"] < 0.05
        sig_fdr_z = res["q_fdr_z"] < 0.05
        sig_raw = res["p_two"] < 0.05
        quad = res["quad"]

        # Time-averaged (157-week mean) LISA with 9,999 conditional permutations (resolves discrete BH-FDR floor)
        avg_res = local_moran_conditional(queen_W, X.mean(axis=1), n_perm=9999, seed=SEED, device=dev_used)
        q_names = {0: "Neutral", 1: "HH", 2: "LL", 3: "HL", 4: "LH"}

        for i, g in enumerate(geoids):
            sf = sig_fdr_z[i]
            sfp = sig_fdr_perm[i]
            sr = sig_raw[i]
            q_i = quad[i]
            hh_fdr = int(np.sum(sf & (q_i == 1)))
            ll_fdr = int(np.sum(sf & (q_i == 2)))
            hl_fdr = int(np.sum(sf & (q_i == 3)))
            lh_fdr = int(np.sum(sf & (q_i == 4)))
            hh_raw = int(np.sum(sr & (q_i == 1)))
            ll_raw = int(np.sum(sr & (q_i == 2)))
            persist_rows.append(
                dict(
                    series=series,
                    residual_type=rtype,
                    geoid=str(g),
                    init_intensity_52w=float(init_intensity[i]),
                    init_intensity_bin=str(init_bin[i]),
                    mean_actual=float(mean_actual_cbg[i]),
                    mean_value=float(X[i].mean()),
                    sd_value=float(X[i].std(ddof=1)),
                    mean_I_local=float(res["I_local"][i].mean()),
                    n_weeks_fdr_perm_sig=int(sfp.sum()),
                    n_weeks_fdr_sig=int(sf.sum()),
                    pct_weeks_fdr_sig=float(sf.mean()),
                    pct_weeks_raw_sig=float(sr.mean()),
                    n_hh_fdr=hh_fdr,
                    n_ll_fdr=ll_fdr,
                    n_hl_fdr=hl_fdr,
                    n_lh_fdr=lh_fdr,
                    pct_hh_fdr=hh_fdr / N_WEEKS,
                    pct_ll_fdr=ll_fdr / N_WEEKS,
                    pct_hl_fdr=hl_fdr / N_WEEKS,
                    pct_lh_fdr=lh_fdr / N_WEEKS,
                    pct_hh_raw=hh_raw / N_WEEKS,
                    pct_ll_raw=ll_raw / N_WEEKS,
                    dominant_fdr_quad=(
                        "None"
                        if (hh_fdr + ll_fdr + hl_fdr + lh_fdr) == 0
                        else ["HH", "LL", "HL", "LH"][int(np.argmax([hh_fdr, ll_fdr, hl_fdr, lh_fdr]))]
                    ),
                    avg_I_local=float(avg_res["I_local"][i]),
                    avg_quad=q_names[int(avg_res["quad"][i])],
                    avg_p_two_9999=float(avg_res["p_two"][i]),
                    avg_q_fdr_9999=float(avg_res["q_fdr"][i]),
                    avg_q_fdr_z=float(avg_res["q_fdr_z"][i]),
                )
            )
    timings["lisa_total_sec"] = time.perf_counter() - t_lisa

    persist_df = pd.DataFrame(persist_rows)
    save_csv(persist_df, "local_moran_persistence")

    # Cross-analysis: XGBoost vs MLP-MSE Corrected spatial error difference by CBG & intensity bin
    xgb_raw = mats[("xgboost", "raw")]  # y - mu_xgb (>0 underestimation)
    mlp_raw = mats[("mse_corrected", "raw")]  # y - mu_mlp (>0 underestimation)
    xgb_mae_cbg = np.abs(xgb_raw).mean(axis=1)
    mlp_mae_cbg = np.abs(mlp_raw).mean(axis=1)
    diff_df = pd.DataFrame(
        dict(
            geoid=[str(g) for g in geoids],
            init_intensity_52w=init_intensity,
            init_intensity_bin=init_bin,
            mean_actual=mean_actual_cbg,
            xgb_mean_res=xgb_raw.mean(axis=1),
            mlp_mean_res=mlp_raw.mean(axis=1),
            res_diff_mlp_minus_xgb=(mlp_raw - xgb_raw).mean(axis=1),
            xgb_mae=xgb_mae_cbg,
            mlp_mae=mlp_mae_cbg,
            mae_diff_mlp_minus_xgb=mlp_mae_cbg - xgb_mae_cbg,
            xgb_pct_hh_fdr=persist_df[(persist_df.series == "xgboost") & (persist_df.residual_type == "raw")]["pct_hh_fdr"].to_numpy(),
            xgb_pct_ll_fdr=persist_df[(persist_df.series == "xgboost") & (persist_df.residual_type == "raw")]["pct_ll_fdr"].to_numpy(),
            mlp_pct_hh_fdr=persist_df[(persist_df.series == "mse_corrected") & (persist_df.residual_type == "raw")]["pct_hh_fdr"].to_numpy(),
            mlp_pct_ll_fdr=persist_df[(persist_df.series == "mse_corrected") & (persist_df.residual_type == "raw")]["pct_ll_fdr"].to_numpy(),
        )
    )
    save_csv(diff_df, "lisa_spatial_error_comparison")

    # Intensity-stratified LISA summary
    strat_rows = []
    for (s, rt, ibin), g in persist_df.groupby(["series", "residual_type", "init_intensity_bin"], sort=False):
        strat_rows.append(
            dict(
                series=s,
                residual_type=rt,
                init_intensity_bin=ibin,
                n_cbgs=len(g),
                mean_value=float(g["mean_value"].mean()),
                mean_pct_fdr_sig=float(g["pct_weeks_fdr_sig"].mean()),
                mean_pct_hh_fdr=float(g["pct_hh_fdr"].mean()),
                mean_pct_ll_fdr=float(g["pct_ll_fdr"].mean()),
                cbgs_persistent_10pct=int((g["pct_weeks_fdr_sig"] >= 0.10).sum()),
                cbgs_persistent_25pct=int((g["pct_weeks_fdr_sig"] >= 0.25).sum()),
            )
        )
    save_csv(strat_rows, "lisa_intensity_summary")

    timings["total_sec"] = time.perf_counter() - t_all
    timings["device"] = dev_used
    (R / "moran_timing.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")

    print("=== Tasks 2 & 3 Complete ===")
    print(f"Device: {dev_used} | Global Queen: {timings['global_queen_total_sec']:.2f}s | LISA: {timings['lisa_total_sec']:.2f}s | Total: {timings['total_sec']:.2f}s")
    print("\n--- Global Moran's I Summary (Queen) ---")
    print(
        summary_df[summary_df["matrix"] == "queen"][
            ["series", "residual_type", "mean_I", "median_I", "iqr_I", "pct_sig_pos_005", "pct_fdr_pos_005"]
        ].to_string(index=False)
    )
    print("\n--- Paired Block Bootstrap (13w, Queen) ---")
    print(
        boot_df[(boot_df["block"] == 13) & (boot_df["comparison_type"] == "paired_diff")][
            ["residual_type", "left", "right", "point", "lower", "upper", "excludes_zero"]
        ].to_string(index=False)
    )
    print("\n--- LISA Persistence Summary (Queen, Raw Residuals & Actual) ---")
    for (s, rt), g in persist_df[persist_df["residual_type"].isin(["count", "raw"])].groupby(["series", "residual_type"], sort=False):
        print(
            f"  {s:15s} ({rt:5s}): ever_FDR_z={(g.n_weeks_fdr_sig>0).sum():3d}/603, "
            f">=10%wks={(g.pct_weeks_fdr_sig>=0.10).sum():3d}, >=25%wks={(g.pct_weeks_fdr_sig>=0.25).sum():3d}, "
            f"max_HH_wks={g.n_hh_fdr.max():3d}, max_LL_wks={g.n_ll_fdr.max():3d}, "
            f"avg9999_FDR_HH={((g.avg_q_fdr_9999<0.05)&(g.avg_quad=='HH')).sum():2d}, "
            f"avg9999_FDR_LL={((g.avg_q_fdr_9999<0.05)&(g.avg_quad=='LL')).sum():2d}"
        )


if __name__ == "__main__":
    main()
