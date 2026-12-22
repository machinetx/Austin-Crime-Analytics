"""Phase 9 Task 1: Build and persist 4 static, zero-diagonal, row-normalized 603x603 spatial weights matrices.

Reuses verified 2020 TIGER/Line topology and Haversine distance matrix from Phase 8C (zero time leakage):
  1. W_queen_1nn  : Phase 8C Queen contiguity + undirected 1-NN fallback for the 3 isolated CBGs
  2. W_knn6       : Phase 8C K=6 nearest neighbors by Haversine distance
  3. W_dist_decay : Gaussian distance decay exp(-d^2 / (2*sigma^2)) with static geometric prior sigma
                    (median Queen edge distance in km), zero diagonal, row-normalized
  4. W_shuffled   : Seed-42 random node permutation P W_queen_1nn P^T (negative control, same degree dist)
"""
import json
import os
import sys
from pathlib import Path

os.environ.update(PYTHONDONTWRITEBYTECODE="1")

import numpy as np
import pandas as pd
from scipy import sparse

O = Path(__file__).resolve().parent
RE = O.parent
P8C_R = RE / "phase8c" / "results"
sys.path.insert(0, str(RE / "phase8c"))

from spatial import load_weights_npz, row_normalize_csr

EXPECTED_ISLANDS = ["484530022191", "484530024532", "484530340001"]
SEED = 42


def build_all_weights():
    A_queen, W_queen_raw, geoids, meta_q = load_weights_npz(P8C_R / "spatial_weights_queen.npz")
    A_knn6, W_knn6, geoids_k, _ = load_weights_npz(P8C_R / "spatial_weights_knn6.npz")
    dist_km = np.load(P8C_R / "haversine_dist_km.npy")

    assert geoids.equals(geoids_k), "GEOID order mismatch between Queen and KNN-6"
    n = len(geoids)
    assert n == 603 and dist_km.shape == (603, 603)
    assert np.allclose(np.diag(dist_km), 0.0)

    # 1. W_queen_1nn: connect the 3 islands to their nearest neighbor (undirected, symmetric binary A)
    deg_raw = np.asarray(A_queen.sum(axis=1)).ravel()
    island_idx = np.where(deg_raw == 0)[0]
    island_geoids = sorted([str(geoids[i]) for i in island_idx])
    assert island_geoids == sorted(EXPECTED_ISLANDS), f"Unexpected islands: {island_geoids}"

    A_q1 = A_queen.tolil(copy=True)
    fallback_links = []
    for i in island_idx:
        d_row = dist_km[i].copy()
        d_row[i] = np.inf
        j = int(np.argmin(d_row))
        assert deg_raw[j] > 0, f"Island {geoids[i]}'s 1-NN {geoids[j]} is also an island"
        A_q1[i, j] = 1.0
        A_q1[j, i] = 1.0
        fallback_links.append(
            dict(island_geoid=str(geoids[i]), nn_geoid=str(geoids[j]), dist_km=float(d_row[j]))
        )
    A_q1 = A_q1.tocsr()
    A_q1.sum_duplicates()
    A_q1.data[:] = 1.0
    assert A_q1.diagonal().sum() == 0
    assert (A_q1 - A_q1.T).nnz == 0
    W_queen_1nn, _ = row_normalize_csr(A_q1)

    # 2. W_knn6: already verified from Phase 8C
    assert A_knn6.diagonal().sum() == 0

    # 3. W_dist_decay: Gaussian kernel with static geometric prior sigma = median Queen edge distance
    r_q, c_q = sparse.triu(A_queen, k=1).nonzero()
    queen_edge_dists = dist_km[r_q, c_q]
    sigma_km = float(np.median(queen_edge_dists))
    W_dd_raw = np.exp(-(dist_km ** 2) / (2.0 * sigma_km ** 2))
    np.fill_diagonal(W_dd_raw, 0.0)
    W_dd_dense = W_dd_raw / W_dd_raw.sum(axis=1, keepdims=True)

    # 4. W_shuffled: negative control random node permutation P W_queen_1nn P^T (seed 42)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    W_q1_dense = W_queen_1nn.toarray()
    W_shuf_dense = W_q1_dense[np.ix_(perm, perm)]

    weights_dict = {
        "W_queen_1nn": W_q1_dense,
        "W_knn6": W_knn6.toarray(),
        "W_dist_decay": W_dd_dense,
        "W_shuffled": W_shuf_dense,
    }

    # Strict validation of all 4 matrices
    audit_rows = []
    A_q1_dense = A_q1.toarray()
    for name, W in weights_dict.items():
        assert W.shape == (603, 603)
        assert np.isfinite(W).all(), f"{name}: non-finite entries"
        assert np.all(W >= 0.0), f"{name}: negative entries"
        assert np.allclose(np.diag(W), 0.0, atol=1e-15), f"{name}: non-zero diagonal"
        row_sums = W.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-12), f"{name}: row sums not 1.0"

        eff_nbrs = 1.0 / np.sum(W ** 2, axis=1)
        nnz_1e3 = (W > 1e-3).sum(axis=1)
        nz_cnt = (W > 0).sum(axis=1)
        overlap = float(((W > 1e-3) & (A_q1_dense > 0)).sum() / A_q1_dense.sum())
        corr_with_q1 = float(np.corrcoef(W.ravel(), W_q1_dense.ravel())[0, 1])

        audit_rows.append(
            dict(
                matrix=name,
                n_nodes=n,
                row_sum_min=float(row_sums.min()),
                row_sum_max=float(row_sums.max()),
                s0=float(W.sum()),
                min_nz=int(nz_cnt.min()),
                mean_nz=float(nz_cnt.mean()),
                max_nz=int(nz_cnt.max()),
                mean_eff_neighbors=float(eff_nbrs.mean()),
                median_eff_neighbors=float(np.median(eff_nbrs)),
                mean_entries_gt_1e3=float(nnz_1e3.mean()),
                queen_edge_overlap=overlap,
                pearson_corr_with_queen1nn=corr_with_q1,
            )
        )

    assert audit_rows[3]["queen_edge_overlap"] < 0.05, "W_shuffled unexpectedly overlaps with W_queen_1nn"

    meta = dict(
        seed=SEED,
        sigma_km=sigma_km,
        sigma_source="median Haversine distance of 1,826 undirected Phase 8C Queen contiguity edges (static 2020 geometry)",
        island_fallback_links=fallback_links,
        shuffle_perm=perm.tolist(),
    )

    np.savez_compressed(
        O / "spatial_weights_p9.npz",
        geoids=np.asarray([str(g) for g in geoids], dtype="<U12"),
        W_queen_1nn=weights_dict["W_queen_1nn"],
        W_knn6=weights_dict["W_knn6"],
        W_dist_decay=weights_dict["W_dist_decay"],
        W_shuffled=weights_dict["W_shuffled"],
        sigma_km=np.array([sigma_km], dtype=np.float64),
        meta_json=np.array(json.dumps(meta)),
    )
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(O / "weights_audit_p9.csv", index=False)

    print("=== Phase 9 Task 1: Static Spatial Weights Built ===", flush=True)
    print(f"Static Gaussian prior sigma_km = {sigma_km:.4f} km (median of {len(queen_edge_dists)} Queen edges)", flush=True)
    print("Island 1-NN fallback links:", fallback_links, flush=True)
    print(audit_df.to_string(index=False), flush=True)
    return weights_dict, geoids, meta


def load_p9_weights(path=None):
    p = O / "spatial_weights_p9.npz" if path is None else Path(path)
    z = np.load(p, allow_pickle=False)
    geoids = pd.Index(z["geoids"].astype(str), name="geoid")
    weights = {k: z[k].astype(np.float64) for k in ["W_queen_1nn", "W_knn6", "W_dist_decay", "W_shuffled"]}
    meta = json.loads(str(z["meta_json"]))
    return weights, geoids, meta


if __name__ == "__main__":
    build_all_weights()
