"""Task 1: Pure-Python + Shapely 2020 TIGER/Line parser, EPSG:3083 area verification,
and Queen / Rook / KNN spatial weights construction with NetworkX topology audit.

Zero new dependencies: uses stdlib (zipfile, struct), shapely 2.2.0, networkx 3.5, numpy, scipy.
"""

from pathlib import Path
import json
import struct
import time
import zipfile

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.strtree import STRtree
from shapely.validation import make_valid

from common import GEO, N_CBG, R, load_aligned_data, save_csv


# EPSG:3083 — NAD83 / Texas Centric Albers Equal Area (GRS80 ellipsoid)
_A = 6378137.0
_F = 1.0 / 298.257222101
_E2 = 2.0 * _F - _F * _F
_E = np.sqrt(_E2)
_LAT1 = np.deg2rad(27.5)
_LAT2 = np.deg2rad(35.0)
_LAT0 = np.deg2rad(18.0)
_LON0 = np.deg2rad(-100.0)
_X0 = 1500000.0
_Y0 = 6000000.0


def _albers_q(lat):
    s = np.sin(lat)
    es = _E * s
    return (1.0 - _E2) * (s / (1.0 - es * es) - (1.0 / (2.0 * _E)) * np.log((1.0 - es) / (1.0 + es)))


def _albers_m(lat):
    s = np.sin(lat)
    return np.cos(lat) / np.sqrt(1.0 - _E2 * s * s)


_M1, _M2 = _albers_m(_LAT1), _albers_m(_LAT2)
_Q1, _Q2, _Q0 = _albers_q(_LAT1), _albers_q(_LAT2), _albers_q(_LAT0)
_N_ALBERS = (_M1 * _M1 - _M2 * _M2) / (_Q2 - _Q1)
_C_ALBERS = _M1 * _M1 + _N_ALBERS * _Q1
_RHO0 = _A * np.sqrt(_C_ALBERS - _N_ALBERS * _Q0) / _N_ALBERS


def project_epsg3083(lon_deg, lat_deg):
    """Exact Snyder (1987) ellipsoidal Albers Equal Area projection (NAD83 -> EPSG:3083 meters)."""
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    q = _albers_q(lat)
    rho = _A * np.sqrt(np.maximum(0.0, _C_ALBERS - _N_ALBERS * q)) / _N_ALBERS
    theta = _N_ALBERS * (lon - _LON0)
    x = _X0 + rho * np.sin(theta)
    y = _Y0 + _RHO0 - rho * np.cos(theta)
    return x, y


def _ring_signed_area(coords):
    """Shoelace signed area: negative => clockwise (ESRI exterior), positive => CCW (ESRI hole)."""
    x = coords[:, 0]
    y = coords[:, 1]
    return 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])


def _polygon_from_rings(rings_xy):
    """Reconstruct a Shapely Polygon/MultiPolygon from ESRI Shapefile rings."""
    exteriors = []
    holes = []
    for ring in rings_xy:
        if len(ring) < 4:
            continue
        if not np.allclose(ring[0], ring[-1]):
            ring = np.vstack([ring, ring[0]])
        area = _ring_signed_area(ring)
        if area < 0:
            exteriors.append(ring)
        else:
            holes.append(ring)

    # Fallback if a single-part polygon has inverted winding order
    if not exteriors and holes:
        holes.sort(key=lambda r: abs(_ring_signed_area(r)), reverse=True)
        exteriors.append(holes.pop(0))

    if len(exteriors) == 1:
        geom = Polygon(exteriors[0], holes)
    else:
        ext_polys = [Polygon(e) for e in exteriors]
        ext_holes = [[] for _ in exteriors]
        for h in holes:
            hp = Polygon(h)
            pt = hp.representative_point()
            assigned = False
            for idx, ep in enumerate(ext_polys):
                if ep.covers(pt):
                    ext_holes[idx].append(h)
                    assigned = True
                    break
            if not assigned:
                # Assign to exterior with largest intersection area
                best = int(np.argmax([ep.intersection(hp).area for ep in ext_polys]))
                ext_holes[best].append(h)
        geom = MultiPolygon([Polygon(e, hs) for e, hs in zip(exteriors, ext_holes)])

    was_valid = bool(geom.is_valid)
    repaired = False
    if not was_valid:
        geom = make_valid(geom)
        repaired = True
    return geom, was_valid, repaired


def parse_tiger_bg_zip(zip_path, target_geoids):
    """Read 2020 TIGER/Line block group ZIP (.dbf + .shp) for target GEOIDs only.

    Returns dict[geoid -> dict(geom_nad83, geom_3083, valid_orig, repaired, area_km2)].
    """
    target_set = set(str(g) for g in target_geoids)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        dbf_name = next(n for n in names if n.endswith(".dbf"))
        shp_name = next(n for n in names if n.endswith(".shp"))
        dbf = zf.read(dbf_name)
        shp = zf.read(shp_name)

    # 1. Parse DBF header and extract GEOID column
    n_rec, header_len, rec_len = struct.unpack_from("<IHH", dbf, 4)
    pos = 1
    geoid_slice = None
    for off in range(32, header_len - 1, 32):
        if dbf[off] == 0x0D:
            break
        fname = dbf[off : off + 11].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
        flen = dbf[off + 16]
        if fname == "GEOID":
            geoid_slice = (pos, pos + flen)
            break
        pos += flen
    assert geoid_slice is not None, "GEOID field not found in DBF"

    dbf_geoids = []
    start, end = geoid_slice
    for r in range(n_rec):
        base = header_len + r * rec_len
        dbf_geoids.append(dbf[base + start : base + end].decode("ascii").strip())

    # 2. Stream SHP records (100-byte file header, then big-endian record headers)
    file_code = struct.unpack_from(">i", shp, 0)[0]
    assert file_code == 9994, f"Unexpected SHP file code: {file_code}"
    offset = 100
    shp_len = len(shp)
    rec_idx = 0
    results = {}

    while offset < shp_len:
        rec_num, content_words = struct.unpack_from(">ii", shp, offset)
        offset += 8
        content_bytes = content_words * 2
        geoid = dbf_geoids[rec_idx]
        rec_idx += 1

        if geoid in target_set:
            shape_type = struct.unpack_from("<i", shp, offset)[0]
            assert shape_type == 5, f"Expected Polygon (5) for {geoid}, got {shape_type}"
            num_parts, num_points = struct.unpack_from("<ii", shp, offset + 36)
            parts = struct.unpack_from(f"<{num_parts}i", shp, offset + 44)
            pts_off = offset + 44 + 4 * num_parts
            pts = np.frombuffer(shp, dtype="<f8", count=2 * num_points, offset=pts_off).reshape(num_points, 2)

            # Build rings in NAD83 and EPSG:3083
            x3083, y3083 = project_epsg3083(pts[:, 0], pts[:, 1])
            pts_3083 = np.column_stack([x3083, y3083])

            ring_bounds = list(parts) + [num_points]
            rings_nad83 = [pts[a:b] for a, b in zip(ring_bounds[:-1], ring_bounds[1:])]
            rings_3083 = [pts_3083[a:b] for a, b in zip(ring_bounds[:-1], ring_bounds[1:])]

            geom_nad83, valid_n, rep_n = _polygon_from_rings(rings_nad83)
            geom_3083, valid_p, rep_p = _polygon_from_rings(rings_3083)

            results[geoid] = dict(
                geom_nad83=geom_nad83,
                geom_3083=geom_3083,
                valid_orig=valid_n and valid_p,
                repaired=rep_n or rep_p,
                area_km2=float(geom_3083.area / 1e6),
            )

        offset += content_bytes

    assert rec_idx == n_rec, f"SHP record count ({rec_idx}) != DBF count ({n_rec})"
    assert len(results) == len(target_set), f"Matched {len(results)} / {len(target_set)} target GEOIDs"
    return results


def row_normalize_csr(adj_csr):
    """Row-normalize a binary/nonnegative CSR adjacency matrix; islands remain all-zero rows."""
    adj = adj_csr.tocsr().astype(np.float64)
    row_sum = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.zeros_like(row_sum)
    nz = row_sum > 0
    inv[nz] = 1.0 / row_sum[nz]
    W = sparse.diags(inv) @ adj
    return W.tocsr(), row_sum


def build_contiguity_weights(geoms_3083, geoids):
    """Build exact symmetric Queen and Rook contiguity matrices via Shapely STRtree."""
    n = len(geoms_3083)
    tree = STRtree(geoms_3083)
    queen_rows, queen_cols = [], []
    rook_rows, rook_cols = [], []

    for i, gi in enumerate(geoms_3083):
        cand = tree.query(gi, predicate="intersects")
        for j in cand:
            j = int(j)
            if j <= i:
                continue
            gj = geoms_3083[j]
            # Queen: intersects (shared edge or vertex)
            queen_rows.extend([i, j])
            queen_cols.extend([j, i])
            # Rook: positive-length shared boundary (excludes point-only touches)
            inter = gi.intersection(gj)
            if inter.length > 0.0 or inter.area > 0.0:
                rook_rows.extend([i, j])
                rook_cols.extend([j, i])

    A_queen = sparse.csr_matrix(
        (np.ones(len(queen_rows), dtype=np.float64), (queen_rows, queen_cols)), shape=(n, n)
    )
    A_rook = sparse.csr_matrix(
        (np.ones(len(rook_rows), dtype=np.float64), (rook_rows, rook_cols)), shape=(n, n)
    )
    # Remove any accidental duplicates & assert zero diagonal and exact symmetry
    A_queen.sum_duplicates()
    A_rook.sum_duplicates()
    A_queen.data[:] = 1.0
    A_rook.data[:] = 1.0
    assert A_queen.diagonal().sum() == 0 and A_rook.diagonal().sum() == 0
    assert (A_queen - A_queen.T).nnz == 0 and (A_rook - A_rook.T).nnz == 0

    W_queen, deg_queen = row_normalize_csr(A_queen)
    W_rook, deg_rook = row_normalize_csr(A_rook)
    return (A_queen, W_queen, deg_queen), (A_rook, W_rook, deg_rook)


def haversine_distance_matrix(lat_deg, lon_deg):
    """Exact pairwise Haversine great-circle distance matrix in kilometers (zero diagonal)."""
    R_EARTH_KM = 6371.0088
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2.0) ** 2
    dist = 2.0 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    np.fill_diagonal(dist, 0.0)
    return dist


def build_knn_weights(dist_km, k=6):
    """Build directed row-normalized K-Nearest-Neighbors matrix (excluding self)."""
    n = dist_km.shape[0]
    d = dist_km.copy()
    np.fill_diagonal(d, np.inf)
    # Stable sort ensures deterministic tie-breaking by GEOID order
    nbrs = np.argsort(d, axis=1, kind="stable")[:, :k]
    rows = np.repeat(np.arange(n), k)
    cols = nbrs.ravel()
    A_knn = sparse.csr_matrix((np.ones(n * k, dtype=np.float64), (rows, cols)), shape=(n, n))
    assert A_knn.diagonal().sum() == 0
    W_knn, deg_knn = row_normalize_csr(A_knn)
    return A_knn, W_knn, deg_knn


def audit_topology(name, A_csr, W_csr, geoids, directed=False):
    """Audit spatial graph topology via NetworkX 3.5."""
    n = A_csr.shape[0]
    if directed:
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        r, c = A_csr.nonzero()
        G.add_edges_from(zip(r.tolist(), c.tolist()))
        undir = G.to_undirected()
        n_edges = int(G.number_of_edges())
        degrees = np.array([G.out_degree(i) for i in range(n)], dtype=int)
    else:
        G = nx.Graph()
        G.add_nodes_from(range(n))
        r, c = sparse.triu(A_csr, k=1).nonzero()
        G.add_edges_from(zip(r.tolist(), c.tolist()))
        undir = G
        n_edges = int(G.number_of_edges())
        degrees = np.array([G.degree(i) for i in range(n)], dtype=int)

    comps = sorted([len(c) for c in nx.connected_components(undir)], reverse=True)
    islands = [str(geoids[i]) for i in range(n) if degrees[i] == 0]
    giant_nodes = max(nx.connected_components(undir), key=len)
    giant_diam = nx.diameter(undir.subgraph(giant_nodes)) if len(giant_nodes) > 1 else 0
    return dict(
        matrix=name,
        directed=directed,
        n_nodes=n,
        n_edges=n_edges,
        s0_binary=float(A_csr.sum()),
        s0_row_norm=float(W_csr.sum()),
        min_degree=int(degrees.min()),
        median_degree=float(np.median(degrees)),
        mean_degree=float(degrees.mean()),
        max_degree=int(degrees.max()),
        n_components=len(comps),
        component_sizes=json.dumps(comps),
        giant_component_diameter=int(giant_diam),
        n_islands=len(islands),
        islands=json.dumps(islands),
        density=float(nx.density(G)),
    )


def save_weights_npz(path, A_csr, W_csr, geoids, meta):
    np.savez_compressed(
        path,
        A_data=A_csr.data,
        A_indices=A_csr.indices,
        A_indptr=A_csr.indptr,
        W_data=W_csr.data,
        W_indices=W_csr.indices,
        W_indptr=W_csr.indptr,
        shape=np.array(A_csr.shape, dtype=np.int64),
        geoids=np.asarray([str(g) for g in geoids], dtype="<U12"),
        meta_json=np.array(json.dumps(meta)),
    )


def load_weights_npz(path):
    z = np.load(path, allow_pickle=False)
    shape = tuple(z["shape"].tolist())
    A = sparse.csr_matrix((z["A_data"], z["A_indices"], z["A_indptr"]), shape=shape)
    W = sparse.csr_matrix((z["W_data"], z["W_indices"], z["W_indptr"]), shape=shape)
    geoids = pd.Index(z["geoids"].astype(str), dtype="string[python]", name="geoid")
    meta = json.loads(str(z["meta_json"]))
    return A, W, geoids, meta


def save_edge_parquet(path, A_csr, W_csr, geoids):
    coo_a = A_csr.tocoo()
    W_map = W_csr.todok()
    rows = []
    g_arr = [str(g) for g in geoids]
    for i, j, val in zip(coo_a.row.tolist(), coo_a.col.tolist(), coo_a.data.tolist()):
        rows.append(
            dict(
                src_idx=i,
                dst_idx=j,
                src_geoid=g_arr[i],
                dst_geoid=g_arr[j],
                weight_binary=float(val),
                weight_row_norm=float(W_map[i, j]),
            )
        )
    df = pd.DataFrame(rows).sort_values(["src_idx", "dst_idx"], ignore_index=True)
    df.to_parquet(path, index=False)
    return df


def save_polygons_wkb(path, geoids, parsed):
    """Save 603 validated EPSG:3083 polygon WKBs for plotting without re-parsing ZIP."""
    rows = [
        dict(geoid=str(g), wkb_3083=parsed[str(g)]["geom_3083"].wkb)
        for g in geoids
    ]
    pd.DataFrame(rows).to_parquet(path, index=False)


def main():
    t0 = time.perf_counter()
    bundle = load_aligned_data()
    geoids = bundle["geoids"]
    feat = bundle["feat"]
    first_week = bundle["weeks"][0]
    static_geo = feat.loc[first_week].loc[geoids]
    assert len(static_geo) == N_CBG

    zip_path = GEO / "tl_2020_48_bg.zip"
    t_parse = time.perf_counter()
    parsed = parse_tiger_bg_zip(zip_path, geoids)
    parse_sec = time.perf_counter() - t_parse

    geoms_3083 = [parsed[str(g)]["geom_3083"] for g in geoids]

    t_w = time.perf_counter()
    (A_queen, W_queen, deg_queen), (A_rook, W_rook, deg_rook) = build_contiguity_weights(geoms_3083, geoids)
    dist_km = haversine_distance_matrix(
        static_geo["representative_latitude"].to_numpy(dtype=np.float64),
        static_geo["representative_longitude"].to_numpy(dtype=np.float64),
    )
    A_knn6, W_knn6, deg_knn6 = build_knn_weights(dist_km, k=6)
    A_knn4, W_knn4, deg_knn4 = build_knn_weights(dist_km, k=4)
    A_knn8, W_knn8, deg_knn8 = build_knn_weights(dist_km, k=8)
    weights_sec = time.perf_counter() - t_w

    # Cross-check EPSG:3083 area against panel cbg_area_km2
    audit_rows = []
    for idx, g in enumerate(geoids):
        gs = str(g)
        rec = parsed[gs]
        panel_area = float(static_geo.loc[g, "cbg_area_km2"])
        calc_area = rec["area_km2"]
        abs_err = abs(calc_area - panel_area)
        rel_err = abs_err / max(panel_area, 1e-12)
        c3083 = rec["geom_3083"].representative_point()
        audit_rows.append(
            dict(
                idx=idx,
                geoid=gs,
                valid_orig=rec["valid_orig"],
                repaired=rec["repaired"],
                area_km2_epsg3083=calc_area,
                cbg_area_km2_panel=panel_area,
                abs_err_km2=abs_err,
                rel_err=rel_err,
                queen_degree=int(deg_queen[idx]),
                rook_degree=int(deg_rook[idx]),
                rep_lat=float(static_geo.loc[g, "representative_latitude"]),
                rep_lon=float(static_geo.loc[g, "representative_longitude"]),
                rep_x_3083=float(c3083.x),
                rep_y_3083=float(c3083.y),
            )
        )
    audit_df = pd.DataFrame(audit_rows)
    save_csv(audit_df, "cbg_geometry_audit")

    topo = [
        audit_topology("queen", A_queen, W_queen, geoids, directed=False),
        audit_topology("rook", A_rook, W_rook, geoids, directed=False),
        audit_topology("knn6", A_knn6, W_knn6, geoids, directed=True),
        audit_topology("knn4", A_knn4, W_knn4, geoids, directed=True),
        audit_topology("knn8", A_knn8, W_knn8, geoids, directed=True),
    ]
    topo_df = pd.DataFrame(topo)
    save_csv(topo_df, "graph_topology")

    # Save reusable spatial weight artifacts
    save_weights_npz(
        R / "spatial_weights_queen.npz",
        A_queen,
        W_queen,
        geoids,
        dict(type="queen", crs="EPSG:3083", symmetric=True, row_normalized=True, s0=float(W_queen.sum())),
    )
    save_weights_npz(
        R / "spatial_weights_rook.npz",
        A_rook,
        W_rook,
        geoids,
        dict(type="rook", crs="EPSG:3083", symmetric=True, row_normalized=True, s0=float(W_rook.sum())),
    )
    save_weights_npz(
        R / "spatial_weights_knn6.npz",
        A_knn6,
        W_knn6,
        geoids,
        dict(type="knn6", metric="haversine_km", directed=True, row_normalized=True, s0=float(W_knn6.sum())),
    )
    save_weights_npz(
        R / "spatial_weights_knn4.npz",
        A_knn4,
        W_knn4,
        geoids,
        dict(type="knn4", metric="haversine_km", directed=True, row_normalized=True, s0=float(W_knn4.sum())),
    )
    save_weights_npz(
        R / "spatial_weights_knn8.npz",
        A_knn8,
        W_knn8,
        geoids,
        dict(type="knn8", metric="haversine_km", directed=True, row_normalized=True, s0=float(W_knn8.sum())),
    )
    np.save(R / "haversine_dist_km.npy", dist_km)
    save_edge_parquet(R / "spatial_edges_queen.parquet", A_queen, W_queen, geoids)
    save_edge_parquet(R / "spatial_edges_rook.parquet", A_rook, W_rook, geoids)
    save_polygons_wkb(R / "cbg_polygons_3083.parquet", geoids, parsed)

    total_sec = time.perf_counter() - t0
    timing = dict(parse_tiger_sec=parse_sec, build_weights_sec=weights_sec, total_sec=total_sec)
    (R / "spatial_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")

    print("=== Task 1 Complete ===")
    print(f"Timing: parse={parse_sec:.3f}s, weights={weights_sec:.3f}s, total={total_sec:.3f}s")
    print(
        f"Geometry validity: orig_valid={audit_df['valid_orig'].sum()}/{len(audit_df)}, "
        f"repaired={audit_df['repaired'].sum()}"
    )
    print(
        f"EPSG:3083 Area vs panel cbg_area_km2: max_abs_err={audit_df['abs_err_km2'].max():.6e} km2, "
        f"max_rel_err={audit_df['rel_err'].max():.6e}"
    )
    print(topo_df[["matrix", "n_nodes", "n_edges", "s0_row_norm", "min_degree", "mean_degree", "max_degree", "n_components", "n_islands", "islands"]].to_string(index=False))


if __name__ == "__main__":
    main()
