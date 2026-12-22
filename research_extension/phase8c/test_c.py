"""Task 6: Automated Unit, Numerical, Anti-Leakage, and Quarantine Tests for Phase 8C."""

import json
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from common import (
    A,
    B,
    MODELS,
    N_CBG,
    N_WEEKS,
    QUARANTINE_START,
    R,
    TZ,
    VAL_END,
    VAL_START,
    bh_fdr,
    load_aligned_data,
    load_historical_mature_panel,
)
from hotspot import aggregate_metrics, build_static_expanding_baselines, weekly_hotspot_and_errors
from moran import global_moran_batch, local_moran_conditional
from spatial import load_weights_npz, row_normalize_csr
from temporal import analyze_cbg_panel, compute_series_acf_pacf_lb


def _grid_weights(rows, cols, queen=False):
    """Helper: build binary & row-normalized contiguity matrix on a rows x cols lattice."""
    n = rows * cols
    rr, cc = [], []
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if queen:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            for dr, dc in offsets:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    v = nr * cols + nc
                    rr.append(u)
                    cc.append(v)
    adj = sparse.csr_matrix((np.ones(len(rr), dtype=np.float64), (rr, cc)), shape=(n, n))
    W, _ = row_normalize_csr(adj)
    return adj, W


# ---------------------------------------------------------------------------
# 1. Synthetic Grid Validation for Global & Local Moran's I
# ---------------------------------------------------------------------------
def test_moran_checkerboard_negative():
    _, W_rook = _grid_weights(6, 6, queen=False)
    x = np.array([(r + c) % 2 for r in range(6) for c in range(6)], dtype=np.float64)
    res = global_moran_batch(W_rook, x, n_perm=999, seed=42, device="cpu")
    # On an even-dimension checkerboard with Rook contiguity, every neighbor has opposite sign -> I = -1.0
    np.testing.assert_allclose(res["I"], -1.0, atol=1e-12)
    np.testing.assert_allclose(res["S0"], 36.0, atol=1e-12)
    np.testing.assert_allclose(res["e_analytic"], -1.0 / 35.0, atol=1e-12)
    assert res["p_neg"] <= 0.005 and res["p_pos"] >= 0.99


def test_moran_block_cluster_positive():
    _, W_queen = _grid_weights(6, 6, queen=True)
    x = np.array([1.0 if c >= 3 else 0.0 for r in range(6) for c in range(6)], dtype=np.float64)
    res = global_moran_batch(W_queen, x, n_perm=999, seed=42, device="cpu")
    assert res["I"] > 0.65
    assert res["p_pos"] <= 0.005 and res["z_perm"] > 4.0


def test_moran_isolated_node_exact_s0():
    _, W_base = _grid_weights(4, 4, queen=False)
    # Append 1 isolated island node -> N = 17, S0 = 16.0 != 17.0
    W_island = sparse.block_diag([W_base, sparse.csr_matrix((1, 1), dtype=np.float64)], format="csr")
    x = np.array([1.0 if c >= 2 else 0.0 for r in range(4) for c in range(4)] + [0.5], dtype=np.float64)

    res_full = global_moran_batch(W_island, x, n_perm=199, seed=42, device="cpu", drop_islands=False)
    assert res_full["N"] == 17
    assert res_full["n_islands"] == 1
    np.testing.assert_allclose(res_full["S0"], 16.0, atol=1e-12)
    np.testing.assert_allclose(res_full["e_analytic"], -1.0 / 16.0, atol=1e-12)

    # Verify N/S0 scaling differs from naive N/S0=1 by exact factor 17/16
    z = x - x.mean()
    naive_I = (z @ (W_island @ z)) / (z @ z)
    np.testing.assert_allclose(res_full["I"], (17.0 / 16.0) * naive_I, atol=1e-12)

    # Active-subgraph mode drops island -> N=16, S0=16
    res_drop = global_moran_batch(W_island, x, n_perm=199, seed=42, device="cpu", drop_islands=True)
    assert res_drop["N"] == 16
    np.testing.assert_allclose(res_drop["S0"], 16.0, atol=1e-12)


def test_moran_constant_vector():
    _, W = _grid_weights(4, 4, queen=True)
    x = np.full(16, 3.14, dtype=np.float64)
    res = global_moran_batch(W, x, n_perm=99, seed=42, device="cpu")
    assert not res["valid"]
    assert np.isnan(res["I"]) and np.isnan(res["p_pos"]) and np.isnan(res["z_perm"])


def test_moran_cuda_vs_cpu_equivalence():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    _, W = _grid_weights(6, 6, queen=True)
    rng = np.random.default_rng(123)
    X = rng.normal(size=(36, 10))
    r_cpu = global_moran_batch(W, X, n_perm=199, seed=42, device="cpu")
    r_gpu = global_moran_batch(W, X, n_perm=199, seed=42, device="cuda")
    np.testing.assert_allclose(r_cpu["I"], r_gpu["I"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(r_cpu["perm_mean"], r_gpu["perm_mean"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(r_cpu["p_pos"], r_gpu["p_pos"], atol=1e-12)


def test_local_moran_identity_and_conditional_permutation():
    _, W_base = _grid_weights(6, 6, queen=True)
    W_island = sparse.block_diag([W_base, sparse.csr_matrix((1, 1), dtype=np.float64)], format="csr")
    x = np.array([10.0 if (r < 3 and c < 3) else 0.0 for r in range(6) for c in range(6)] + [0.0], dtype=np.float64)

    g_res = global_moran_batch(W_island, x, n_perm=0, device="cpu")
    l_res = local_moran_conditional(W_island, x, n_perm=499, seed=42, device="cpu")

    # Exact Anselin LISA identity: (1 / S0) * sum_i I_i == I_global
    np.testing.assert_allclose(l_res["I_local"].sum() / l_res["S0"], g_res["I"], atol=1e-12)

    # Island node (index 36) has I_local=0, quad=0, p_two=1.0
    assert l_res["I_local"][36] == 0.0
    assert l_res["quad"][36] == 0
    assert l_res["p_two"][36] == 1.0

    # Core HH cluster node (0,0) has positive local I, HH quadrant (1), and significant conditional p-value
    assert l_res["quad"][0] == 1 and l_res["I_local"][0] > 0
    assert l_res["p_two"][0] < 0.05 and l_res["q_fdr_z"][0] < 0.05 and l_res["z_sim"][0] > 2.0

    # Exact conditional check: if z_i == 0, local I must be 0 and p_two must be 1.0
    x_zero_center = np.array([1.0, -1.0, 1.0, -1.0, 0.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    _, W3 = _grid_weights(3, 3, queen=False)
    l3 = local_moran_conditional(W3, x_zero_center, n_perm=199, seed=42, device="cpu")
    assert abs(l3["z"][4]) < 1e-12
    assert l3["I_local"][4] == 0.0 and l3["p_two"][4] == 1.0


def test_bh_fdr_properties():
    p = np.array([0.001, 0.01, 0.04, 0.2, np.nan])
    q = bh_fdr(p)
    assert np.isnan(q[4])
    np.testing.assert_allclose(q[:4], [0.004, 0.02, 0.05333333333333334, 0.2], atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Graph Topology & EPSG:3083 Area Verification
# ---------------------------------------------------------------------------
def test_spatial_weights_alignment_and_properties():
    bundle = load_aligned_data()
    geoids = bundle["geoids"]
    A_q, W_q, g_q, _ = load_weights_npz(R / "spatial_weights_queen.npz")
    A_r, W_r, g_r, _ = load_weights_npz(R / "spatial_weights_rook.npz")
    A_k, W_k, g_k, _ = load_weights_npz(R / "spatial_weights_knn6.npz")

    for name, g in [("queen", g_q), ("rook", g_r), ("knn6", g_k)]:
        assert len(g) == N_CBG and g.equals(geoids), f"GEOID mismatch in {name}"

    for A_mat, W_mat in [(A_q, W_q), (A_r, W_r)]:
        assert A_mat.shape == (N_CBG, N_CBG)
        assert A_mat.diagonal().sum() == 0
        assert (A_mat - A_mat.T).nnz == 0
        rs = np.asarray(W_mat.sum(axis=1)).ravel()
        deg = np.asarray(A_mat.sum(axis=1)).ravel()
        np.testing.assert_allclose(rs[deg > 0], 1.0, atol=1e-12)
        np.testing.assert_allclose(rs[deg == 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(W_mat.sum(), float((deg > 0).sum()), atol=1e-12)

    # Queen edges are a superset of Rook edges
    diff_rq = (A_r - A_q).tocsr()
    assert (diff_rq.data <= 0).all()

    # KNN6: every node has out-degree 6, zero diagonal, S0 = 603
    assert A_k.diagonal().sum() == 0
    np.testing.assert_allclose(np.asarray(A_k.sum(axis=1)).ravel(), 6.0)
    np.testing.assert_allclose(W_k.sum(), float(N_CBG), atol=1e-12)

    # Edge parquet matches CSR matrix
    edges = pd.read_parquet(R / "spatial_edges_queen.parquet")
    assert len(edges) == A_q.nnz
    assert not (edges["src_idx"] == edges["dst_idx"]).any()


def test_epsg3083_area_verification():
    audit = pd.read_csv(R / "cbg_geometry_audit.csv", dtype={"geoid": "string"})
    assert len(audit) == N_CBG
    assert audit["valid_orig"].all()
    assert audit["rel_err"].max() < 1e-6, f"Max area rel error too large: {audit['rel_err'].max()}"
    assert audit["abs_err_km2"].max() < 1e-6


# ---------------------------------------------------------------------------
# 3. Index Type Consistency
# ---------------------------------------------------------------------------
def test_index_normalization_and_alignment():
    # Confirm raw Phase 8B parquet indeed had object dtype while normalized loader unifies both
    raw_res_b = pd.read_parquet(B / "results" / "residuals.parquet")
    assert raw_res_b.index.get_level_values(1).dtype == object

    bundle = load_aligned_data()
    y, mu, raw_res, pearson_res = bundle["y"], bundle["mu"], bundle["raw_res"], bundle["pearson_res"]
    assert len(y) == N_CBG * N_WEEKS == 94671
    assert y.index.equals(mu.index)
    assert y.index.equals(raw_res.index)
    assert y.index.equals(pearson_res.index)
    assert str(y.index.get_level_values(1).dtype) == "string"
    assert y.index.is_unique and y.index.is_monotonic_increasing


# ---------------------------------------------------------------------------
# 4. Per-CBG Temporal ACF Anti-Concatenation & Zero-Variance Handling
# ---------------------------------------------------------------------------
def test_temporal_acf_no_concatenation_and_zero_var():
    rng = np.random.default_rng(42)
    T = 157
    # CBG 0: AR(1) with phi=0.7; CBG 1: alternating; CBG 2: constant (zero variance)
    s0 = np.zeros(T)
    for t in range(1, T):
        s0[t] = 0.7 * s0[t - 1] + rng.normal()
    s1 = np.tile([1.0, -1.0], T // 2 + 1)[:T]
    s2 = np.full(T, 5.0)

    X1 = np.vstack([s0, s1, s2])
    geoids = pd.Index(["480000000001", "480000000002", "480000000003"], dtype="string[python]")
    init_int = np.array([1.0, 2.0, 0.0])
    init_bin = np.array(["[1, 2)", "[2, 4)", "[0, 0.25)"])

    df1 = analyze_cbg_panel(X1, geoids, init_int, init_bin, "synth", "raw")
    # Permute CBG order AND drastically alter s1 -> s0's ACF must remain bit-for-bit identical
    s1_mod = s1 * 100.0 + 500.0
    X2 = np.vstack([s2, s1_mod, s0])
    df2 = analyze_cbg_panel(X2, geoids[[2, 1, 0]], init_int[[2, 1, 0]], init_bin[[2, 1, 0]], "synth", "raw")

    r1 = df1.set_index("geoid").loc["480000000001"]
    r2 = df2.set_index("geoid").loc["480000000001"]
    for k in [1, 2, 4, 8, 13, 26, 52]:
        np.testing.assert_allclose(r1[f"acf_{k}"], r2[f"acf_{k}"], atol=1e-12)
        np.testing.assert_allclose(r1[f"pacf_{k}"], r2[f"pacf_{k}"], atol=1e-12)

    # Constant CBG flagged as zero_variance with NaN statistics
    rc = df1.set_index("geoid").loc["480000000003"]
    assert bool(rc["zero_variance"]) is True
    assert np.isnan(rc["acf_1"]) and np.isnan(rc["lb_p_1"]) and np.isnan(rc["lb_q_1"])
    # Valid CBGs still get valid finite BH-FDR q-values
    assert np.isfinite(r1["lb_q_1"]) and r1["acf_1"] > 0.4


def test_temporal_outputs_integrity():
    cbg_df = pd.read_parquet(R / "temporal_acf_cbg.parquet")
    summary = pd.read_csv(R / "temporal_acf_summary.csv")
    tier1 = summary[summary["level"] == "cbg"]
    assert (tier1["n_valid"] + tier1["n_zero_var"] == N_CBG).all()
    assert cbg_df.groupby(["series", "residual_type"]).size().eq(N_CBG).all()


# ---------------------------------------------------------------------------
# 5. Static Hotspot Baseline Anti-Leakage & Phase 8A Metric Alignment
# ---------------------------------------------------------------------------
def test_static_baseline_maturity_gate():
    audit = pd.read_csv(R / "static_baseline_maturity_audit.csv")
    assert len(audit) == N_WEEKS
    wks = pd.to_datetime(audit["week_start"])
    last_w = pd.to_datetime(audit["last_mature_week_weekly"])
    max_u = pd.to_datetime(audit["max_usable_weekly"], utc=True).dt.tz_convert(TZ)
    orig = wks.dt.tz_localize(TZ)
    assert (last_w < wks).all()
    assert (max_u <= orig).all()
    # 180d maturity means week_start - last_mature_week >= 187 days
    assert ((wks - last_w).dt.days >= 187).all()


def test_static_baseline_future_perturbation():
    bundle = load_aligned_data()
    hist_df = load_historical_mature_panel()
    weeks = bundle["weeks"]
    geoids = bundle["geoids"]

    sw_before, sq_before, _ = build_static_expanding_baselines(hist_df, weeks, geoids)

    # Perturb ALL rows that are NOT yet mature by cutoff = 2018-01-01 00:00 America/Chicago
    cutoff = pd.Timestamp("2018-01-01")
    cutoff_tz = cutoff.tz_localize(TZ)
    hist_pert = hist_df.copy()
    immature_or_future = (hist_pert["week_start"] >= cutoff) | (hist_pert["usable_from_local"] > cutoff_tz)
    assert immature_or_future.any()
    hist_pert.loc[immature_or_future, "target"] = hist_pert.loc[immature_or_future, "target"] + 999

    sw_after, sq_after, _ = build_static_expanding_baselines(hist_pert, weeks, geoids)

    pre_mask = weeks <= cutoff
    assert pre_mask.any()
    np.testing.assert_array_equal(sw_before[pre_mask], sw_after[pre_mask])
    np.testing.assert_array_equal(sq_before[pre_mask], sq_after[pre_mask])
    # Positive control: sufficiently later weeks (after perturbed labels mature) MUST change
    assert not np.array_equal(sw_before[-1], sw_after[-1])


def test_hotspot_metrics_match_phase8a():
    bundle = load_aligned_data()
    weeks, geoids = bundle["weeks"], bundle["geoids"]
    y_tn = bundle["y"].unstack("geoid").reindex(index=weeks, columns=geoids).to_numpy(dtype=np.float64)
    ref = pd.read_csv(A / "model_metrics.csv").set_index("model")
    for m in MODELS:
        p_tn = bundle["mu"][m].unstack("geoid").reindex(index=weeks, columns=geoids).to_numpy(dtype=np.float64)
        got = aggregate_metrics(weekly_hotspot_and_errors(y_tn, p_tn))
        for k in ["mae", "rmse", "deviance", "bias", "hit5", "lift5", "hit10", "lift10", "hit20", "lift20"]:
            np.testing.assert_allclose(got[k], ref.loc[m, k], atol=1e-10, rtol=1e-10)


# ---------------------------------------------------------------------------
# 6. Quarantined Holdout Isolation (2024-07-01+)
# ---------------------------------------------------------------------------
def test_quarantine_isolation():
    gm = pd.read_parquet(R / "global_moran_weekly.parquet")
    assert pd.to_datetime(gm["week_start"]).max() <= VAL_END
    assert pd.to_datetime(gm["week_start"]).lt(QUARANTINE_START).all()

    sp = pd.read_parquet(R / "static_historical_predictions.parquet")
    assert pd.to_datetime(sp["week_start"]).between(VAL_START, VAL_END).all()
    assert pd.to_datetime(sp["week_start"]).lt(QUARANTINE_START).all()

    audit = pd.read_csv(R / "static_baseline_maturity_audit.csv")
    assert pd.to_datetime(audit["week_start"]).max() <= VAL_END
    assert pd.to_datetime(audit["last_mature_week_weekly"]).max() < VAL_END
    assert pd.to_datetime(audit["max_usable_weekly"], utc=True).dt.tz_convert(TZ).max() < QUARANTINE_START.tz_localize(TZ)
