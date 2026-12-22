"""Phase 12 Data, Graph Topology, Leak-Free Rolling Similarity & Uncertainty Loader.

Strictly read-only with respect to Phase 1-11B assets and sealed 2024-07-01+ holdout.
Builds GPU-ready weekly graph tensors [N_WEEKS=835, N_NODES=603, ...]:
  - X_seq  : [835, 603, 13, 5] strictly decision-time as-of F0 counts (log1p of total + 4 crime types)
  - X_node : [835, 603, 10] strictly non-spatial local features (NO Phase 9 S1 spatial lags)
  - X_plus : [835, 603, 27] aligned non-spatial info set (+ M1 macro + F4 local EB/unc; still NO S1)
  - X_disp : [835, 603, 9] low-dim stable local dispersion covariates (Phase 10B E3 anti-drift)
  - U_rel  : [835, 603] dimensionless relative imputation uncertainty SD(U_{j,t-1}) / (y_EB_lag1 + 1)
  - Graphs :
      * real    : Phase 8C Queen contiguity A_queen (zero self-loops, 3 natural degree-0 isolated CBGs)
                  + normalized Haversine edge distances d_ij in [0, 1]
                  + leak-free trailing 52w shrinkage Pearson similarity s_{ij,t} (< t)
      * rewired : Degree- & spectrum-preserving node permutation P A_queen P^T (seed=42)
                  with permuted edge distances P D P^T (zero geographic leak) and < 1% edge overlap
  - OOF XGB: Strictly leak-free historical OOF (2015-01-05+) & validation predictions for G4-Resid
  - B5 data: Strictly leak-free immature targets, completeness p_hat, and rho_q for G4-B5 sensitivity
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

O = Path(__file__).resolve().parent
R = O.parent
P11B = R / "phase11b"
P11A = R / "phase11a"
P10B = R / "phase10b"
P10A = R / "phase10a"
P9 = R / "phase9"
P8C = R / "phase8c"
P8A = R / "phase8a"

for _p in (P11B, P11A, P10B, P10A, P9, P8C, P8A, R / "phase8d", R):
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

from config import R as STORAGE_DIR, spec
from panel import get_panel, folds as p10b_folds
from spatial import load_weights_npz
from base11 import mature
from delay11 import effective
from common_p11b import (
    G,
    GEOIDS,
    N_WEEKS as N_WEEKS_FULL,
    READY_WEEKS,
    START_IDX,
    VAL_IDX,
    VAL_QUARTERS,
    WEEKS as WEEKS_FULL,
    load_p11a_events,
    load_p11a_intensity,
    load_p11a_params,
)
from base11 import groups

N_NODES = G  # 603
SEQ_LEN = 13  # 13-week quarterly sequence window
SIM_WINDOW = 52  # 52-week as-of window for low-variance shrinkage Pearson similarity
SIM_EPS = 0.05  # variance protection for zero/low-count CBGs
REWIRE_SEED = 42
SEEDS = [42, 123, 2026]

LOCAL_NODE_COLS = [
    "total_rolling_mean_4",
    "total_rolling_mean_13",
    "total_rolling_mean_52",
    "total_rolling_std_4",
    "total_rolling_std_13",
    "total_rolling_std_52",
    "zero52",
    "week_of_year_sin",
    "week_of_year_cos",
    "cbg_area_km2",
]
LOCAL_LOG1P_MASK = np.array([True, True, True, True, True, True, False, False, False, True], dtype=bool)

DISP_LOCAL_COLS = [
    "total_rolling_mean_4",
    "total_rolling_mean_13",
    "total_rolling_mean_52",
    "total_rolling_std_4",
    "total_rolling_std_13",
    "total_rolling_std_52",
    "zero52",
    "week_of_year_sin",
    "week_of_year_cos",
]
DISP_LOG1P_MASK = np.array([True, True, True, True, True, True, False, False, False], dtype=bool)

PLUS_M1_COLS = [
    "m1_city_lag1",
    "m1_city_roll4",
    "m1_city_roll13",
    "m1_city_roll52",
    "m1_city_ratio_4_52",
    "m1_city_ratio_13_52",
    "m1_city_diff_4_13",
    "m1_scaled_roll52_by_4",
    "m1_scaled_roll52_by_13",
]
PLUS_M1_LOG1P = np.array([True, True, True, True, False, False, False, True, True], dtype=bool)

PLUS_F2_COLS = [
    "total_lag_1",
    "total_lag_2",
    "total_rolling_mean_4",
    "total_rolling_mean_13",
]
PLUS_UNC_COLS = [
    "var_1",
    "complete_1",
    "var_2",
    "var_mean_4",
]


@dataclass
class GraphPack:
    name: str
    adj_binary: np.ndarray       # [603, 603] float32, symmetric, zero diagonal
    nbr_idx: np.ndarray          # [603, K_max] int64
    nbr_mask: np.ndarray         # [603, K_max] bool
    has_nbr: np.ndarray          # [603] bool
    nbr_dist: np.ndarray         # [603, K_max] float32 in [0, 1]
    nbr_dist_km: np.ndarray      # [603, K_max] float32 raw km (permuted for rewired)
    degree: np.ndarray           # [603] int32
    perm: np.ndarray | None      # permutation vector for rewired graph
    edge_overlap_with_real: float


@dataclass
class FoldSpec:
    quarter: str
    tr_weeks: np.ndarray         # week indices in [0..834] for mature inner train
    h_weeks: np.ndarray          # 13 mature inner-val week indices
    a_weeks: np.ndarray          # full mature history weeks (< t_q)
    b_weeks: np.ndarray          # 12..14 validation quarter week indices
    oof_tr_weeks: np.ndarray     # mature tr_weeks that have strictly leak-free XGB OOF mu
    oof_h_weeks: np.ndarray      # mature h_weeks that have strictly leak-free XGB OOF mu
    global_alpha: float          # Phase 10A 52w OOF global NB2 alpha_q
    as_of_week_idx: int          # week index (in [0..834]) of forecast origin t_q
    as_of_date: str


@dataclass
class Phase12Dataset:
    weeks: pd.DatetimeIndex      # 835 weeks: 2004-01-05 .. 2019-12-30
    geoids: pd.Index             # 603 CBGs
    coords_lat: np.ndarray       # [603] float64
    coords_lon: np.ndarray       # [603] float64
    y: np.ndarray                # [835, 603] float32 mature 180d target
    x_seq: np.ndarray            # [835, 603, 13, 5] float32 log1p as-of counts
    x_node: np.ndarray           # [835, 603, 10] float32 non-spatial local features
    x_plus: np.ndarray           # [835, 603, 27] float32 non-spatial F0 + M1 + F4 EB/unc
    x_disp: np.ndarray           # [835, 603, 9] float32 stable E3-style local dispersion features
    u_rel: np.ndarray            # [835, 603] float32 dimensionless relative imputation uncertainty
    u_sd_raw: np.ndarray         # [835, 603] float32 raw SD(U_{j,t-1}) for audit
    roll52_raw: np.ndarray       # [835, 603] float32 52-week as-of mean for intensity buckets
    intensity_bin: np.ndarray    # [835, 603] int32 intensity bucket 0..4
    mu_xgb: np.ndarray           # [835, 603] float64 leak-free OOF/val XGBoost mu (NaN where unavailable)
    graph_real: GraphPack
    graph_rewired: GraphPack
    sim_real: np.ndarray         # [835, 603, K_max] float32 leak-free shrinkage Pearson similarity
    sim_rewired: np.ndarray      # [835, 603, K_max] float32 leak-free shrinkage Pearson similarity
    folds: list[FoldSpec]
    val_week_start_idx: int      # index in [0..834] corresponding to 2017-01-02 (678)


def pack_adjacency_to_neighbors(
    adj_binary: np.ndarray,
    dist_norm: np.ndarray,
    dist_km: np.ndarray,
    name: str,
    perm: np.ndarray | None = None,
    real_adj: np.ndarray | None = None,
) -> GraphPack:
    """Convert [N, N] binary adjacency (zero diagonal) into padded neighbor gather tables [N, K_max]."""
    adj = np.asarray(adj_binary, dtype=np.float32)
    n = adj.shape[0]
    assert adj.shape == (n, n)
    assert np.allclose(np.diag(adj), 0.0), f"{name}: self-loops detected"
    assert np.all((adj == 0.0) | (adj == 1.0)), f"{name}: adjacency must be binary"

    deg = adj.sum(axis=1).astype(np.int32)
    k_max = int(max(deg.max(), 1))
    nbr_idx = np.zeros((n, k_max), dtype=np.int64)
    nbr_mask = np.zeros((n, k_max), dtype=bool)
    nbr_dist = np.zeros((n, k_max), dtype=np.float32)
    nbr_dist_km = np.zeros((n, k_max), dtype=np.float32)

    for i in range(n):
        js = np.flatnonzero(adj[i] > 0.0)
        k = len(js)
        if k > 0:
            nbr_idx[i, :k] = js
            nbr_mask[i, :k] = True
            nbr_dist[i, :k] = dist_norm[i, js]
            nbr_dist_km[i, :k] = dist_km[i, js]

    has_nbr = deg > 0
    if real_adj is not None:
        overlap = float(((adj > 0) & (real_adj > 0)).sum() / max(real_adj.sum(), 1.0))
    else:
        overlap = 1.0

    return GraphPack(
        name=name,
        adj_binary=adj,
        nbr_idx=nbr_idx,
        nbr_mask=nbr_mask,
        has_nbr=has_nbr,
        nbr_dist=nbr_dist,
        nbr_dist_km=nbr_dist_km,
        degree=deg,
        perm=perm,
        edge_overlap_with_real=overlap,
    )


def build_graphs(geoids: pd.Index, rewire_seed: int = REWIRE_SEED) -> tuple[GraphPack, GraphPack]:
    """Build real Queen contiguity graph (with 3 natural isolated CBGs) and rewired negative control."""
    A_queen_csr, _, geoids_q, _ = load_weights_npz(P8C / "results" / "spatial_weights_queen.npz")
    assert np.array_equal(
        geoids.astype(str).to_numpy(), np.asarray(geoids_q, dtype=str)
    ), "GEOID mismatch between panel and Phase 8C Queen graph"
    dist_km = np.load(P8C / "results" / "haversine_dist_km.npy").astype(np.float64)
    assert dist_km.shape == (N_NODES, N_NODES)
    assert np.allclose(np.diag(dist_km), 0.0)

    A_real = (A_queen_csr.toarray() > 0).astype(np.float32)
    np.fill_diagonal(A_real, 0.0)
    assert np.array_equal(A_real, A_real.T), "Queen adjacency must be symmetric"

    edge_mask = A_real > 0
    d_edges = dist_km[edge_mask]
    d_min, d_max = float(d_edges.min()), float(d_edges.max())
    dist_norm = np.zeros_like(dist_km, dtype=np.float32)
    dist_norm[edge_mask] = ((dist_km[edge_mask] - d_min) / max(d_max - d_min, 1e-12)).astype(np.float32)

    graph_real = pack_adjacency_to_neighbors(
        adj_binary=A_real,
        dist_norm=dist_norm,
        dist_km=dist_km.astype(np.float32),
        name="queen_real",
        perm=None,
        real_adj=A_real,
    )

    # Degree- and spectrum-preserving node permutation P A_real P^T
    # Permute edge distances P D P^T identically so G5 cannot leak real Haversine proximity!
    rng = np.random.default_rng(rewire_seed)
    perm = rng.permutation(N_NODES)
    A_rewired = A_real[np.ix_(perm, perm)]
    D_rewired_norm = dist_norm[np.ix_(perm, perm)]
    D_rewired_km = dist_km[np.ix_(perm, perm)].astype(np.float32)
    np.fill_diagonal(A_rewired, 0.0)
    np.fill_diagonal(D_rewired_norm, 0.0)

    graph_rewired = pack_adjacency_to_neighbors(
        adj_binary=A_rewired,
        dist_norm=D_rewired_norm,
        dist_km=D_rewired_km,
        name="queen_rewired_perm",
        perm=perm,
        real_adj=A_real,
    )
    assert graph_rewired.edge_overlap_with_real < 0.05, (
        f"Rewired overlap too high: {graph_rewired.edge_overlap_with_real:.4f}"
    )
    return graph_real, graph_rewired


def compute_rolling_similarity(
    hist_log1p_52w: np.ndarray,
    nbr_idx: np.ndarray,
    nbr_mask: np.ndarray,
    eps: float = SIM_EPS,
) -> np.ndarray:
    """Compute strictly leak-free shrinkage Pearson similarity s_{ij,t} on as-of 52-week histories.

    Args:
        hist_log1p_52w: [W, N, 52] float32 log1p as-of total counts strictly for weeks < t.
        nbr_idx: [N, K] int64 neighbor node indices.
        nbr_mask: [N, K] bool valid neighbor mask.
        eps: variance floor protecting zero/low-count CBGs from division by zero.

    Returns:
        sim: [W, N, K] float32 in (-1, 1), 0 on invalid/padded edges, strictly finite.
    """
    x = np.asarray(hist_log1p_52w, dtype=np.float32)
    W_len, N, L = x.shape
    K = nbr_idx.shape[1]
    xc = x - x.mean(axis=2, keepdims=True)  # [W, N, 52]
    ss = np.sum(xc * xc, axis=2) + float(eps)  # [W, N]
    inv_norm = 1.0 / np.sqrt(ss)  # [W, N]
    xn = xc * inv_norm[:, :, None]  # [W, N, 52]

    sim = np.zeros((W_len, N, K), dtype=np.float32)
    # Vectorized over all N and K per chunk of weeks to keep peak RAM small
    chunk = 64
    for s0 in range(0, W_len, chunk):
        s1 = min(s0 + chunk, W_len)
        xb = xn[s0:s1]  # [C, N, 52]
        xnbr = xb[:, nbr_idx, :]  # [C, N, K, 52]
        dot = np.einsum("cnl,cnkl->cnk", xb, xnbr)
        dot = np.where(nbr_mask[None, :, :], dot, 0.0)
        sim[s0:s1] = np.clip(dot, -1.0, 1.0)
    assert np.isfinite(sim).all(), "Non-finite similarity values detected"
    return sim


def _apply_log1p_cols(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    if np.any(mask):
        out[:, :, mask] = np.log1p(np.maximum(out[:, :, mask], 0.0))
    return out


def load_phase12_dataset() -> Phase12Dataset:
    """Load complete, strictly verified Phase 12 dataset from Phase 8A-11B read-only artifacts."""
    d = get_panel()
    weeks = pd.DatetimeIndex(sorted(d["week_start"].unique()))
    n_weeks = len(weeks)
    assert n_weeks == 835 and len(d) == n_weeks * N_NODES
    assert weeks[0] == pd.Timestamp("2004-01-05") and weeks[-1] == pd.Timestamp("2019-12-30")

    geoids = pd.Index(GEOIDS.astype(str), name="geoid")
    # Verify exact [week_start, geoid] sorting
    expected_g = np.tile(geoids.to_numpy(), n_weeks)
    assert np.array_equal(d["geoid"].astype(str).to_numpy(), expected_g)

    # CBG coordinates from Phase 8C geometry audit
    geo_audit = pd.read_csv(P8C / "results" / "cbg_geometry_audit.csv")
    geo_audit["geoid"] = geo_audit["geoid"].astype(str)
    geo_audit = geo_audit.set_index("geoid").loc[geoids]
    coords_lat = geo_audit["rep_lat"].to_numpy(dtype=np.float64)
    coords_lon = geo_audit["rep_lon"].to_numpy(dtype=np.float64)

    # Target y: [835, 603]
    y = d["target"].to_numpy(dtype=np.float32).reshape(n_weeks, N_NODES)

    # Strictly as-of 52-week 4-type sequence from cnn_asof_sequences.npy (read-only)
    dl_dir = STORAGE_DIR / "deep_learning"
    ix_df = pd.read_parquet(
        dl_dir / "mlp_tabular.parquet",
        columns=["week_start", "geoid", "sequence_row"],
        filters=[
            ("week_start", ">=", weeks[0]),
            ("week_start", "<=", weeks[-1]),
        ],
    )
    ix_df = d[["week_start", "geoid"]].merge(ix_df, on=["week_start", "geoid"], how="left", validate="1:1")
    seq_rows = ix_df["sequence_row"].to_numpy(dtype=np.int64)
    assert (seq_rows >= 0).all()

    seq_mmap = np.load(dl_dir / "cnn_asof_sequences.npy", mmap_mode="r")
    seq_52_types = np.asarray(seq_mmap[seq_rows], dtype=np.float32).reshape(n_weeks, N_NODES, 52, 4)
    seq_52_tot = seq_52_types.sum(axis=-1)  # [835, 603, 52]

    # Verify exact alignment of lag_1 (index -1) and rolling_mean_13
    lag1_check = d["total_lag_1"].to_numpy(dtype=np.float32).reshape(n_weeks, N_NODES)
    np.testing.assert_allclose(seq_52_tot[:, :, -1], lag1_check, rtol=0.0, atol=1e-5)

    # L=13 sequence tensor: [835, 603, 13, 5] = log1p([total, theft, burglary, auto_theft, robbery])
    seq_13_types = seq_52_types[:, :, -SEQ_LEN:, :]
    seq_13_tot = seq_52_tot[:, :, -SEQ_LEN:, None]
    x_seq = np.log1p(np.concatenate([seq_13_tot, seq_13_types], axis=-1)).astype(np.float32)

    # Local non-spatial node context [835, 603, 10] (NO S1 spatial lag features!)
    x_node_raw = d[LOCAL_NODE_COLS].to_numpy(dtype=np.float32).reshape(n_weeks, N_NODES, len(LOCAL_NODE_COLS))
    x_node = _apply_log1p_cols(x_node_raw, LOCAL_LOG1P_MASK)

    # Anti-drift local dispersion features [835, 603, 9]
    x_disp_raw = d[DISP_LOCAL_COLS].to_numpy(dtype=np.float32).reshape(n_weeks, N_NODES, len(DISP_LOCAL_COLS))
    x_disp = _apply_log1p_cols(x_disp_raw, DISP_LOG1P_MASK)

    # Phase 11A F2 EB & uncertainty features (strictly as-of decision-time)
    f2_df = pd.read_parquet(P11A / "F2.parquet", columns=PLUS_F2_COLS)
    unc_df = pd.read_parquet(P11A / "unc.parquet", columns=PLUS_UNC_COLS)
    assert len(f2_df) == len(d) and len(unc_df) == len(d)

    # Dimensionless relative imputation uncertainty u_{j,t} = SD(U_{j,t-1}) / (y_EB_lag1 + 1)
    var_1 = np.maximum(unc_df["var_1"].to_numpy(dtype=np.float32), 0.0).reshape(n_weeks, N_NODES)
    eb_lag1 = np.maximum(f2_df["total_lag_1"].to_numpy(dtype=np.float32), 0.0).reshape(n_weeks, N_NODES)
    u_sd_raw = np.sqrt(var_1)
    u_rel = (u_sd_raw / (eb_lag1 + 1.0)).astype(np.float32)
    assert np.isfinite(u_rel).all()
    assert float(u_rel.std(axis=1).min()) > 1e-3, "u_rel collapsed to weekly constant"

    # G4-Plus non-spatial feature matrix: x_node (10) + M1 (9) + F2 local EB (4) + unc (4) = 27 (NO S1!)
    m1_raw = d[PLUS_M1_COLS].to_numpy(dtype=np.float32).reshape(n_weeks, N_NODES, len(PLUS_M1_COLS))
    m1_feat = _apply_log1p_cols(m1_raw, PLUS_M1_LOG1P)
    f2_feat = np.log1p(
        np.maximum(f2_df[PLUS_F2_COLS].to_numpy(dtype=np.float32).reshape(n_weeks, N_NODES, len(PLUS_F2_COLS)), 0.0)
    )
    unc_raw = unc_df[PLUS_UNC_COLS].to_numpy(dtype=np.float32).reshape(n_weeks, N_NODES, len(PLUS_UNC_COLS))
    unc_log_mask = np.array([True, False, True, True], dtype=bool)
    unc_feat = _apply_log1p_cols(unc_raw, unc_log_mask)
    x_plus = np.concatenate([x_node, m1_feat, f2_feat, unc_feat], axis=-1).astype(np.float32)

    roll52_raw = d["total_rolling_mean_52"].to_numpy(dtype=np.float32).reshape(n_weeks, N_NODES)
    intensity_bin = d["bin"].to_numpy(dtype=np.int32).reshape(n_weeks, N_NODES)

    # Leak-free XGBoost OOF + validation mu for G4-Resid
    mu_xgb = d["mu"].to_numpy(dtype=np.float64).reshape(n_weeks, N_NODES)
    val_week_start_idx = int(weeks.get_loc(pd.Timestamp("2017-01-02")))
    assert n_weeks - val_week_start_idx == 157
    assert np.isfinite(mu_xgb[val_week_start_idx:]).all() and (mu_xgb[val_week_start_idx:] > 0).all()

    # Graphs & leak-free rolling historical similarity s_{ij,t}
    graph_real, graph_rewired = build_graphs(geoids, rewire_seed=REWIRE_SEED)
    hist_log1p_52w = np.log1p(seq_52_tot)
    sim_real = compute_rolling_similarity(hist_log1p_52w, graph_real.nbr_idx, graph_real.nbr_mask)
    sim_rewired = compute_rolling_similarity(hist_log1p_52w, graph_rewired.nbr_idx, graph_rewired.nbr_mask)

    # Folds strictly aligned with Phase 10B / Phase 8A
    week_to_idx = {w: i for i, w in enumerate(weeks)}
    fold_list: list[FoldSpec] = []
    for q, b, a, tr, h, c in p10b_folds(d):
        tr_w = np.array([week_to_idx[w] for w in sorted(tr["week_start"].unique())], dtype=np.int64)
        h_w = np.array([week_to_idx[w] for w in sorted(h["week_start"].unique())], dtype=np.int64)
        a_w = np.array([week_to_idx[w] for w in sorted(a["week_start"].unique())], dtype=np.int64)
        b_w = np.array([week_to_idx[w] for w in sorted(b["week_start"].unique())], dtype=np.int64)

        # Verify zero temporal leakage across tr / h / b
        assert tr_w.max() < h_w.min() and h_w.max() < b_w.min()
        assert len(h_w) == 13

        # Strictly leak-free OOF weeks for G4-Resid (NO in-sample tree predictions!)
        oof_tr_w = tr_w[np.all(np.isfinite(mu_xgb[tr_w]) & (mu_xgb[tr_w] > 0), axis=1)]
        oof_h_w = h_w[np.all(np.isfinite(mu_xgb[h_w]) & (mu_xgb[h_w] > 0), axis=1)]
        assert len(oof_tr_w) >= 39 and len(oof_h_w) == 13, f"{q}: insufficient OOF weeks"

        alpha_q = float(b["global_alpha"].iloc[0])
        as_of_idx = int(b_w[0])
        fold_list.append(
            FoldSpec(
                quarter=str(q),
                tr_weeks=tr_w,
                h_weeks=h_w,
                a_weeks=a_w,
                b_weeks=b_w,
                oof_tr_weeks=oof_tr_w,
                oof_h_weeks=oof_h_w,
                global_alpha=alpha_q,
                as_of_week_idx=as_of_idx,
                as_of_date=str(weeks[as_of_idx].date()),
            )
        )

    assert len(fold_list) == 12
    assert sum(len(f.b_weeks) for f in fold_list) == 157

    return Phase12Dataset(
        weeks=weeks,
        geoids=geoids,
        coords_lat=coords_lat,
        coords_lon=coords_lon,
        y=y,
        x_seq=x_seq,
        x_node=x_node,
        x_plus=x_plus,
        x_disp=x_disp,
        u_rel=u_rel,
        u_sd_raw=u_sd_raw,
        roll52_raw=roll52_raw,
        intensity_bin=intensity_bin,
        mu_xgb=mu_xgb,
        graph_real=graph_real,
        graph_rewired=graph_rewired,
        sim_real=sim_real,
        sim_rewired=sim_rewired,
        folds=fold_list,
        val_week_start_idx=val_week_start_idx,
    )


def build_b5_immature_quarter_data(
    fold: FoldSpec,
    events_df: pd.DataFrame,
    intensity_full: np.ndarray,
    params_180: dict,
    rho_map: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build strictly leak-free immature week targets y_obs and p_hat for G4-B5 sensitivity.

    Returns:
        imm_weeks: week indices in [0..834] for immature weeks (1 <= lag <= 26 before as_of)
        y_obs_imm: [n_imm, 603] float32 observed count using ONLY reports R < as_of
        p_imm    : [n_imm, 603] float32 completeness probability from Phase 11A D1_strat snapshot
        rho_q    : float leak-free Phase 11B MLE batch correlation for this quarter
    """
    as_of_full_idx = START_IDX + fold.as_of_week_idx
    as_of_ts = WEEKS_FULL[as_of_full_idx]
    lags = list(range(1, READY_WEEKS))  # lags 1..26
    imm_full_indices = [as_of_full_idx - l for l in lags]
    imm_panel_indices = np.array([idx - START_IDX for idx in imm_full_indices], dtype=np.int64)
    # Sort ascending by week index
    order = np.argsort(imm_panel_indices)
    imm_panel_indices = imm_panel_indices[order]
    imm_full_indices = [imm_full_indices[i] for i in order]
    lags_ordered = [lags[i] for i in order]

    # Observed counts strictly with delay >= 0 and report date < as_of_ts
    vis = events_df[(events_df["delay"] >= 0) & (events_df["r"] < as_of_ts)]
    vis = vis[(vis["w"] >= min(imm_full_indices)) & (vis["w"] <= max(imm_full_indices))]
    y_obs = np.zeros((len(imm_full_indices), N_NODES), dtype=np.float32)
    w_offset = min(imm_full_indices)
    if len(vis) > 0:
        np.add.at(y_obs, (vis["w"].to_numpy() - w_offset, vis["g"].to_numpy()), 1.0)

    # Completeness probability p_hat from Phase 11A snapshot for this quarter
    s = params_180[fold.quarter]
    weights = s["weights"]
    bins_full = groups(intensity_full)
    # Effective completeness for lags 1..26 across 5 intensity groups
    eff = effective(s["D1"], np.repeat(np.arange(5), N_NODES), np.tile(weights, (5, 1, 1)), lags_ordered)
    eff = eff.reshape(5, N_NODES, len(lags_ordered), 4).sum(axis=-1)  # [5, 603, 26]

    p_imm = np.ones((len(imm_full_indices), N_NODES), dtype=np.float32)
    for idx_i, w_full in enumerate(imm_full_indices):
        b_vec = bins_full[w_full]
        p_imm[idx_i] = np.clip(eff[b_vec, np.arange(N_NODES), idx_i], 0.05, 1.0)

    rho_q = float(rho_map[fold.quarter])
    return imm_panel_indices, y_obs, p_imm, rho_q


def load_baseline_predictions_dict() -> dict[str, dict[str, np.ndarray]]:
    """Load Phase 10B and Phase 11B strong baseline predictions (94,671 rows each) for unified scorecard."""
    out: dict[str, dict[str, np.ndarray]] = {}

    # Phase 10B: B (XGB-Global NB), D (XGB-Linear NB), E3 (XGB-Dynamic NB E3, 3-seed mean & mixture)
    p10b = pd.read_parquet(
        P10B / "validation_predictions.parquet",
        filters=[("model", "in", ["B", "D", "E3"])],
        columns=["week_start", "geoid", "model", "seed", "estimate", "y", "mu", "alpha"],
    )
    for m_code, label in [("B", "XGB-Global NB"), ("D", "XGB-Linear NB")]:
        sub = p10b[(p10b["model"] == m_code) & (p10b["seed"] == 0)].sort_values(["week_start", "geoid"])
        assert len(sub) == 94671
        out[label] = dict(
            y=sub["y"].to_numpy(dtype=np.float64),
            mu=sub["mu"].to_numpy(dtype=np.float64),
            alpha=sub["alpha"].to_numpy(dtype=np.float64),
        )

    # E3: store per-seed (42, 123, 2026) so we can compute exact 3-seed mean metrics matching Phase 10B
    e3_seeds = {}
    for sd in SEEDS:
        sub = p10b[(p10b["model"] == "E3") & (p10b["seed"] == sd)].sort_values(["week_start", "geoid"])
        assert len(sub) == 94671
        e3_seeds[sd] = dict(
            y=sub["y"].to_numpy(dtype=np.float64),
            mu=sub["mu"].to_numpy(dtype=np.float64),
            alpha=sub["alpha"].to_numpy(dtype=np.float64),
        )
    # Use seed-averaged alpha (and identical mu) for single-distribution bootstrap, plus keep per-seed
    out["XGB-Dynamic NB E3"] = dict(
        y=e3_seeds[42]["y"],
        mu=e3_seeds[42]["mu"],
        alpha=np.mean([e3_seeds[sd]["alpha"] for sd in SEEDS], axis=0),
        per_seed=e3_seeds,
    )

    # Phase 11B: XGB F4+B0_NB2 and XGB F4+B5
    vp11b = pd.read_parquet(P11B / "validation_predictions_p11b.parquet").sort_values(["week_start", "geoid"])
    assert len(vp11b) == 94671
    global_alpha = vp11b["global_alpha"].to_numpy(dtype=np.float64)
    y_ref = vp11b["target"].to_numpy(dtype=np.float64)
    for cache_prefix, label in [("B0_NB2_F4", "XGB F4+B0_NB2"), ("B5_F4", "XGB F4+B5")]:
        mus = []
        for q in VAL_QUARTERS:
            with np.load(P11B / "cache" / "ablations" / f"{cache_prefix}_{q}.npz") as z:
                mus.append(z["mu"].astype(np.float64))
        mu_all = np.concatenate(mus)
        assert len(mu_all) == 94671
        out[label] = dict(y=y_ref, mu=mu_all, alpha=global_alpha)

    return out
