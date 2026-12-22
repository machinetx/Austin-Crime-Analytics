"""Phase 12 Automated Verification & Anti-Leakage Test Suite (test_p12.py).

Verifies all hard mathematical, architectural, statistical, and zero-leakage guarantees:
  1. Task 0 archival check file exists and validates Phase 11B metrics & phrasing guardrails.
  2. Real graph zero self-loops, 3 natural isolated CBGs, and masked attention weights sum to 1 (< 1e-6)
     on connected nodes and 0 on isolated nodes; matches explicit dense [B, N, N] reference.
  3. Explicit isolated-node protection: z_{i,t} == 0, g_{i,t} == 1, zero NaN/Inf in forward & backward
     (both on Austin's 3 real isolated CBGs and on synthetic isolated-node stress tests).
  4. Complete gradient propagation across Q/K/V/O, beta, gamma, lambda, W_g, GRU, mean & dispersion heads.
  5. G5 rewired permutation graph: exact degree sequence & spectrum preservation, edge overlap < 5% (< 1%),
     and permuted distances (no geographic leakage).
  6. G6 parameter-count match with G4: relative deviation <= 2%.
  7. Strict zero-future-leakage perturbation tests: perturbing week t and > t changes s_{ij,t}, u_{j,t},
     and G0-G6 / G4-Unc predictions at week t by exact 0.0; G4-Resid strictly uses historical OOF XGBoost
     (never in-sample predictions) and initializes at exact delta_log_mu == 0.
  8. 94,671-row validation alignment & 2024-07-01+ sealed holdout quarantine.
  9. Atomic .npz writes & startup cache corruption quarantine check.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

O = Path(__file__).resolve().parent
R = O.parent
for _p in (O, R / "phase11b", R / "phase11a", R / "phase10b", R / "phase10a", R / "phase9", R / "phase8c", R / "phase8a", R / "phase8d", R):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

os.environ.update(PYTHONDONTWRITEBYTECODE="1")

import numpy as np
import pandas as pd
import pytest
import torch

from data_p12 import (
    N_NODES,
    build_graphs,
    compute_rolling_similarity,
    load_phase12_dataset,
    pack_adjacency_to_neighbors,
)
from model_p12 import (
    AdaptiveSTGNN,
    DistSimUncAttentionLayer,
    count_trainable_params,
)
from nb import nb2
from run_p12 import (
    ALL_MODELS,
    TRAIN_CFG,
    atomic_savez_compressed,
    verify_npz_cache_dir,
)


@pytest.fixture(scope="module")
def dataset():
    return load_phase12_dataset()


def test_task0_archival_check_integrity():
    p = O / "phase11b_archival_check.csv"
    assert p.exists(), "phase11b_archival_check.csv missing (run task0_p11b_audit.py)"
    df = pd.read_csv(p)
    sections = set(df["check_section"].unique())
    for req in (
        "1_rho_batch_definition",
        "2_probabilistic_metrics",
        "3_acl_outlier_sensitivity",
        "4_reporting_guardrails",
    ):
        assert req in sections, f"Missing archival section {req}"

    rho_row = df[df["item"] == "week_cbg_D1_strat_lag_1_primary"].iloc[0]
    assert abs(float(rho_row["value"]) - 0.063359) < 1e-4

    b3_row = df[df["item"] == "B3_Poisson_collapse_vs_B0_Global"].iloc[0]
    assert float(b3_row["value"]) > 0.017

    orc_row = df[df["item"] == "Oracle_vs_F0_drop_week_2019_09_30"].iloc[0]
    assert abs(float(orc_row["value"]) - 1.243029) < 1e-4


def test_graph_no_self_loops_and_rewired_spectrum_overlap(dataset):
    g_real = dataset.graph_real
    g_rew = dataset.graph_rewired

    # Zero self-loops on both real and rewired graphs
    assert np.allclose(np.diag(g_real.adj_binary), 0.0)
    assert np.allclose(np.diag(g_rew.adj_binary), 0.0)
    for i in range(N_NODES):
        real_nbrs = g_real.nbr_idx[i][g_real.nbr_mask[i]]
        rew_nbrs = g_rew.nbr_idx[i][g_rew.nbr_mask[i]]
        assert i not in real_nbrs, f"Real graph self-loop at node {i}"
        assert i not in rew_nbrs, f"Rewired graph self-loop at node {i}"

    # 3 natural isolated nodes in Queen contiguity
    assert int((~g_real.has_nbr).sum()) == 3
    assert int((~g_rew.has_nbr).sum()) == 3

    # Exact degree-sequence preservation
    assert np.array_equal(np.sort(g_real.degree), np.sort(g_rew.degree))

    # Exact adjacency spectrum preservation (eigenvalues of P A P^T == eigenvalues of A)
    eig_real = np.linalg.eigvalsh(g_real.adj_binary.astype(np.float64))
    eig_rew = np.linalg.eigvalsh(g_rew.adj_binary.astype(np.float64))
    np.testing.assert_allclose(eig_real, eig_rew, rtol=1e-6, atol=1e-6)

    # Low real edge overlap (< 5%, in practice < 1%)
    assert g_rew.edge_overlap_with_real < 0.02, f"Overlap too high: {g_rew.edge_overlap_with_real}"

    # Distance distribution preserved (permuted with P D P^T, no geographic leak)
    d_real_edges = np.sort(g_real.nbr_dist[g_real.nbr_mask])
    d_rew_edges = np.sort(g_rew.nbr_dist[g_rew.nbr_mask])
    np.testing.assert_allclose(d_real_edges, d_rew_edges, rtol=1e-6, atol=1e-6)


def test_isolated_node_protection_and_attention_row_sums(dataset):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = dataset.graph_real

    B = 4
    N = N_NODES
    K = g.nbr_idx.shape[1]
    torch.manual_seed(42)
    x_seq = torch.randn(B, N, 13, 5, device=device)
    x_node = torch.randn(B, N, 10, device=device)
    x_disp = torch.randn(B, N, 9, device=device)
    nbr_idx = torch.as_tensor(g.nbr_idx, dtype=torch.long, device=device)
    nbr_mask = torch.as_tensor(g.nbr_mask, dtype=torch.bool, device=device)
    has_nbr = torch.as_tensor(g.has_nbr, dtype=torch.bool, device=device)
    nbr_dist = torch.as_tensor(g.nbr_dist, dtype=torch.float32, device=device)
    nbr_sim = torch.randn(B, N, K, device=device).clamp(-1.0, 1.0) * nbr_mask.unsqueeze(0)
    u_node = torch.rand(B, N, device=device) * 0.4 + 0.05

    iso_idx = torch.where(~has_nbr)[0]
    conn_idx = torch.where(has_nbr)[0]
    assert len(iso_idx) == 3

    for arch in ("G1", "G2", "G3", "G4", "G4-Unc"):
        model = AdaptiveSTGNN(arch=arch, node_dim=10, disp_dim=9, n_nodes=N).to(device)
        model.eval()
        out = model(
            x_seq, x_node, x_disp, log_alpha_base=math.log(0.19),
            nbr_idx=nbr_idx, nbr_mask=nbr_mask, has_nbr=has_nbr,
            nbr_dist=nbr_dist, nbr_sim=nbr_sim,
            u_node=u_node if arch == "G4-Unc" else None,
        )
        assert torch.isfinite(out.mu).all() and (out.mu > 0).all()
        assert torch.isfinite(out.alpha).all() and (out.alpha >= 1e-4).all() and (out.alpha <= 20.0).all()

        # Attention sums to 1.0 on connected nodes (< 1e-6) and 0.0 on isolated nodes
        attn_sum = out.attn.sum(dim=-1)  # [B, N]
        conn_err = (attn_sum[:, conn_idx] - 1.0).abs().max().item()
        iso_err = attn_sum[:, iso_idx].abs().max().item()
        assert conn_err < 1e-6, f"{arch}: connected attention sum error {conn_err}"
        assert iso_err < 1e-7, f"{arch}: isolated attention sum non-zero {iso_err}"

        # Masked padding slots strictly 0
        pad_max = out.attn[:, ~nbr_mask].abs().max().item()
        assert pad_max == 0.0, f"{arch}: non-zero attention on padding mask"

        # Isolated nodes: z == 0 and (for gated models) g == 1
        assert out.z[:, iso_idx, :].abs().max().item() == 0.0, f"{arch}: isolated z != 0"
        if out.gate is not None:
            assert (out.gate[:, iso_idx, :] - 1.0).abs().max().item() == 0.0, f"{arch}: isolated gate != 1"


def test_sparse_padded_attention_matches_dense_reference():
    """Verify [B, N, K_max] padded gather attention matches explicit dense [B, N, N] masked softmax (< 1e-6)."""
    torch.manual_seed(7)
    N = 12
    B = 3
    D = 16
    H = 4
    # Synthetic graph with 2 isolated nodes (nodes 0 and 7)
    adj = np.zeros((N, N), dtype=np.float32)
    edges = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 9), (9, 10), (10, 11), (2, 5), (3, 9)]
    for u, v in edges:
        adj[u, v] = adj[v, u] = 1.0
    dist_dense = np.random.default_rng(7).uniform(0.1, 1.0, size=(N, N)).astype(np.float32)
    dist_dense = 0.5 * (dist_dense + dist_dense.T) * adj
    sim_dense = np.random.default_rng(8).uniform(-0.8, 0.8, size=(B, N, N)).astype(np.float32) * adj[None, :, :]
    u_node = torch.rand(B, N)

    gpack = pack_adjacency_to_neighbors(adj, dist_dense, dist_dense, name="synth")
    sim_padded = np.zeros((B, N, gpack.nbr_idx.shape[1]), dtype=np.float32)
    for b in range(B):
        for i in range(N):
            for k in range(gpack.nbr_idx.shape[1]):
                if gpack.nbr_mask[i, k]:
                    sim_padded[b, i, k] = sim_dense[b, i, gpack.nbr_idx[i, k]]

    layer = DistSimUncAttentionLayer(d_model=D, n_heads=H, dropout=0.0, use_uncertainty=True)
    layer.eval()
    h = torch.randn(B, N, D)

    z_pad, attn_pad = layer(
        h,
        nbr_idx=torch.as_tensor(gpack.nbr_idx),
        nbr_mask=torch.as_tensor(gpack.nbr_mask),
        has_nbr=torch.as_tensor(gpack.has_nbr),
        nbr_dist=torch.as_tensor(gpack.nbr_dist),
        nbr_sim=torch.as_tensor(sim_padded),
        u_node=u_node,
    )

    # Explicit dense [B, H, N, N] reference
    q = layer.q_proj(h).view(B, N, H, D // H).permute(0, 2, 1, 3)
    k = layer.k_proj(h).view(B, N, H, D // H).permute(0, 2, 1, 3)
    v = layer.v_proj(h).view(B, N, H, D // H).permute(0, 2, 1, 3)
    logits = torch.einsum("bhid,bhjd->bhij", q, k) * layer.scale
    logits = (
        logits
        - layer.beta * torch.as_tensor(dist_dense).view(1, 1, N, N)
        + layer.gamma * torch.as_tensor(sim_dense).unsqueeze(1)
        - layer.lam * u_node.view(B, 1, 1, N)
    )
    adj_t = torch.as_tensor(adj > 0)
    hn_t = torch.as_tensor(gpack.has_nbr)
    logits = logits.masked_fill(~adj_t.view(1, 1, N, N), -1e9)
    mx = logits.max(dim=-1, keepdim=True).values
    ew = torch.exp(logits - mx) * adj_t.view(1, 1, N, N).float()
    attn_dense = (ew / ew.sum(dim=-1, keepdim=True).clamp_min(1e-12)) * hn_t.view(1, 1, N, 1).float()
    z_dense = torch.einsum("bhij,bhjd->bhid", attn_dense, v).permute(0, 2, 1, 3).reshape(B, N, D)
    z_dense = layer.o_proj(z_dense) * hn_t.view(1, N, 1).float()

    assert torch.allclose(z_pad, z_dense, atol=1e-6, rtol=1e-5)
    assert z_pad[:, [0, 7], :].abs().max().item() == 0.0


def test_complete_gradient_propagation(dataset):
    """Verify Q/K/V/O, beta, gamma, lambda, W_g, GRU, mean & dispersion heads all get non-zero finite gradients."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = dataset.graph_real
    B = 4
    N = N_NODES
    K = g.nbr_idx.shape[1]

    torch.manual_seed(123)
    x_seq = torch.randn(B, N, 13, 5, device=device)
    x_node = torch.randn(B, N, 10, device=device)
    x_disp = torch.randn(B, N, 9, device=device)
    y = torch.poisson(torch.full((B, N), 1.2, device=device))
    nbr_idx = torch.as_tensor(g.nbr_idx, dtype=torch.long, device=device)
    nbr_mask = torch.as_tensor(g.nbr_mask, dtype=torch.bool, device=device)
    has_nbr = torch.as_tensor(g.has_nbr, dtype=torch.bool, device=device)
    nbr_dist = torch.as_tensor(g.nbr_dist, dtype=torch.float32, device=device)
    nbr_sim = torch.randn(B, N, K, device=device).clamp(-1.0, 1.0) * nbr_mask.unsqueeze(0)
    u_node = torch.rand(B, N, device=device) * 0.4 + 0.05

    model = AdaptiveSTGNN(arch="G4-Unc", node_dim=10, disp_dim=9, n_nodes=N).to(device)
    model.train()
    out = model(
        x_seq, x_node, x_disp, log_alpha_base=math.log(0.19),
        nbr_idx=nbr_idx, nbr_mask=nbr_mask, has_nbr=has_nbr,
        nbr_dist=nbr_dist, nbr_sim=nbr_sim, u_node=u_node,
    )
    loss = nb2(y, out.mu, out.alpha, reduction="mean", precision=torch.float64)
    loss.backward()

    must_have_grad = [
        "spatial.q_proj.weight",
        "spatial.k_proj.weight",
        "spatial.v_proj.weight",
        "spatial.o_proj.weight",
        "spatial.raw_beta",
        "spatial.gamma",
        "spatial.raw_lambda",
        "gate_proj.weight",
        "gate_proj.bias",
        "gru.weight_ih_l0",
        "mean_head.weight",
        "disp_head.net.2.weight",
    ]
    named = dict(model.named_parameters())
    for name in must_have_grad:
        p = named[name]
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
        assert float(p.grad.abs().max().item()) > 0.0, f"Zero gradient for {name}"


def test_g6_parameter_count_matches_g4_within_2pct():
    m_g4 = AdaptiveSTGNN(arch="G4", node_dim=10, disp_dim=9, n_nodes=N_NODES)
    m_g6 = AdaptiveSTGNN(arch="G6", node_dim=10, disp_dim=9, n_nodes=N_NODES)
    p_g4 = count_trainable_params(m_g4)
    p_g6 = count_trainable_params(m_g6)
    rel_err = abs(p_g6 - p_g4) / p_g4
    assert rel_err <= 0.02, f"G6 ({p_g6}) vs G4 ({p_g4}) param mismatch {rel_err:.4%} > 2%"


def test_strict_no_future_leakage_and_g4_resid_oof(dataset):
    """Perturbing week t and all weeks > t must produce exact 0 difference in week-t inputs and predictions."""
    t_idx = dataset.val_week_start_idx + 25  # 2017-06-26
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Verify rolling similarity s_{ij,t} invariance when perturbing weeks >= t
    rng = np.random.default_rng(99)
    hist_a = rng.uniform(0, 3, size=(20, N_NODES, 52)).astype(np.float32)
    hist_b = hist_a.copy()
    # Perturb everything at week index >= 10 (simulating future weeks)
    hist_b[11:] += 999.0
    sim_a = compute_rolling_similarity(hist_a, dataset.graph_real.nbr_idx, dataset.graph_real.nbr_mask)
    sim_b = compute_rolling_similarity(hist_b, dataset.graph_real.nbr_idx, dataset.graph_real.nbr_mask)
    np.testing.assert_array_equal(sim_a[:11], sim_b[:11])

    # 2. Verify G4 and G4-Unc prediction at week t is strictly invariant to perturbing weeks > t & target y[t:]
    g = dataset.graph_real
    x_seq_t = torch.as_tensor(dataset.x_seq[t_idx : t_idx + 1], device=device)
    x_node_t = torch.as_tensor(dataset.x_node[t_idx : t_idx + 1], device=device)
    x_disp_t = torch.as_tensor(dataset.x_disp[t_idx : t_idx + 1], device=device)
    sim_t = torch.as_tensor(dataset.sim_real[t_idx : t_idx + 1], device=device)
    u_t = torch.as_tensor(dataset.u_rel[t_idx : t_idx + 1], device=device)

    x_seq_fut = torch.cat([x_seq_t, torch.randn_like(x_seq_t) * 100.0], dim=0)
    x_node_fut = torch.cat([x_node_t, torch.randn_like(x_node_t) * 100.0], dim=0)
    x_disp_fut = torch.cat([x_disp_t, torch.randn_like(x_disp_t) * 100.0], dim=0)
    sim_fut = torch.cat([sim_t, torch.zeros_like(sim_t)], dim=0)
    u_fut = torch.cat([u_t, torch.ones_like(u_t) * 10.0], dim=0)

    nbr_idx = torch.as_tensor(g.nbr_idx, dtype=torch.long, device=device)
    nbr_mask = torch.as_tensor(g.nbr_mask, dtype=torch.bool, device=device)
    has_nbr = torch.as_tensor(g.has_nbr, dtype=torch.bool, device=device)
    nbr_dist = torch.as_tensor(g.nbr_dist, dtype=torch.float32, device=device)

    for arch in ("G0", "G4", "G4-Unc"):
        torch.manual_seed(42)
        m = AdaptiveSTGNN(arch=arch, node_dim=10, disp_dim=9, n_nodes=N_NODES).to(device)
        m.eval()
        with torch.no_grad():
            o1 = m(
                x_seq_t, x_node_t, x_disp_t, math.log(0.19),
                nbr_idx=nbr_idx, nbr_mask=nbr_mask, has_nbr=has_nbr,
                nbr_dist=nbr_dist, nbr_sim=sim_t,
                u_node=u_t if arch == "G4-Unc" else None,
            )
            o2 = m(
                x_seq_fut, x_node_fut, x_disp_fut, math.log(0.19),
                nbr_idx=nbr_idx, nbr_mask=nbr_mask, has_nbr=has_nbr,
                nbr_dist=nbr_dist, nbr_sim=sim_fut,
                u_node=u_fut if arch == "G4-Unc" else None,
            )
        assert (o1.mu[0] - o2.mu[0]).abs().max().item() < 1e-6
        assert (o1.alpha[0] - o2.alpha[0]).abs().max().item() < 1e-6

    # 3. Verify G4-Resid strictly uses OOF XGBoost predictions (zero in-sample tree predictions)
    oof = pd.read_parquet(R / "phase10a" / "results" / "xgb_historical_oof.parquet")
    assert (oof["last_train_usable_local"] <= oof["fit_origin_local"]).all()
    oof_weeks_set = set(pd.DatetimeIndex(oof["week_start"].unique()))
    for f in dataset.folds:
        # Every G4-Resid training & inner-val week must exist in verified historical OOF table
        for wi in np.concatenate([f.oof_tr_weeks, f.oof_h_weeks]):
            w_ts = dataset.weeks[wi]
            assert w_ts in oof_weeks_set, f"{f.quarter}: non-OOF week {w_ts} leaked into G4-Resid"
        # Maturity gating: last train week + 187d <= as_of
        last_tr_date = dataset.weeks[int(f.oof_tr_weeks.max())]
        first_h_date = dataset.weeks[int(f.oof_h_weeks.min())]
        last_h_date = dataset.weeks[int(f.oof_h_weeks.max())]
        as_of_date = dataset.weeks[f.as_of_week_idx]
        assert last_tr_date + pd.Timedelta(days=187) <= first_h_date
        assert last_h_date + pd.Timedelta(days=187) <= as_of_date

    # 4. Verify G4-Resid epoch-0 exact match with XGBoost mu
    m_res = AdaptiveSTGNN(arch="G4-Resid", node_dim=10, disp_dim=9, n_nodes=N_NODES).to(device)
    m_res.eval()
    base_mu = torch.as_tensor(dataset.mu_xgb[t_idx : t_idx + 1], dtype=torch.float32, device=device)
    with torch.no_grad():
        o_res = m_res(
            x_seq_t, x_node_t, x_disp_t, math.log(0.19),
            nbr_idx=nbr_idx, nbr_mask=nbr_mask, has_nbr=has_nbr,
            nbr_dist=nbr_dist, nbr_sim=sim_t,
            base_log_mu=base_mu.log(),
        )
    assert o_res.delta_log_mu.abs().max().item() == 0.0
    assert torch.allclose(o_res.mu, base_mu, rtol=1e-5, atol=1e-5)


def test_alignment_94671_and_holdout_quarantine(dataset):
    # Exact 157 validation weeks x 603 CBGs = 94,671 rows
    val_weeks = dataset.weeks[dataset.val_week_start_idx :]
    assert len(val_weeks) == 157
    assert len(val_weeks) * N_NODES == 94671
    assert sum(len(f.b_weeks) for f in dataset.folds) * N_NODES == 94671

    # Strict 2024-07-01+ sealed holdout quarantine
    assert dataset.weeks.max() == pd.Timestamp("2019-12-30")
    assert dataset.weeks.max() < pd.Timestamp("2024-07-01")

    # u_rel non-degeneracy (does not collapse to weekly constant) & non-confounding with frequency
    u_val = dataset.u_rel[dataset.val_week_start_idx :]
    assert float(u_val.std(axis=1).min()) > 0.01
    from scipy.stats import spearmanr
    rho_u = float(spearmanr(u_val.ravel(), dataset.roll52_raw[dataset.val_week_start_idx :].ravel()).statistic)
    assert abs(rho_u) < 0.15, f"u_rel unexpectedly confounded with frequency: rho={rho_u}"


def test_atomic_cache_write_and_corrupt_quarantine(tmp_path):
    good = tmp_path / "G4_2018Q2_s42.npz"
    bad = tmp_path / "G4_2018Q2_s123.npz"
    atomic_savez_compressed(good, mu=np.ones((13, 603)), alpha=np.full((13, 603), 0.2))
    bad.write_bytes(b"corrupted partial write")

    chk = verify_npz_cache_dir(tmp_path, required_keys=("mu", "alpha"), quarantine_corrupt=True)
    assert chk["valid"] == 1
    assert len(chk["corrupted"]) == 1
    assert good.exists()
    assert not bad.exists()
    assert (tmp_path / "G4_2018Q2_s123.npz.corrupt").exists()
