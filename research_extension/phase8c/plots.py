"""Generate publication-quality academic figures for Phase 8C (English titles & axes)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import pandas as pd
from shapely import wkb as shapely_wkb

from common import G, MODEL_LABELS, MODELS, R, load_aligned_data
from spatial import load_weights_npz

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 160,
        "savefig.dpi": 260,
    }
)

PALETTE = {
    "actual_count": "#222222",
    "poisson": "#0072B2",
    "xgboost": "#D55E00",
    "mse_corrected": "#009E73",
    "mse_legacy": "#56B4E9",
    "poisson_corrected": "#CC79A7",
    "static_expanding": "#666666",
    "rolling_4w_average": "#E69F00",
}


def _geom_patches(geom):
    """Convert Shapely Polygon/MultiPolygon (EPSG:3083 meters) into matplotlib patches in km."""
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    out = []
    for p in polys:
        xy = np.asarray(p.exterior.coords) / 1000.0
        out.append(MplPolygon(xy, closed=True))
    return out


def _plot_choropleth(ax, geoms, values, cmap, vmin, vmax, title, cbar_label, islands_mask=None):
    patches = []
    vals = []
    for geom, val in zip(geoms, values):
        for p in _geom_patches(geom):
            patches.append(p)
            vals.append(val)
    pc = PatchCollection(patches, cmap=cmap, edgecolor="#444444", linewidth=0.22)
    pc.set_array(np.asarray(vals, dtype=float))
    pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    if islands_mask is not None and islands_mask.any():
        isl_patches = []
        for geom, is_i in zip(geoms, islands_mask):
            if is_i:
                isl_patches.extend(_geom_patches(geom))
        ipc = PatchCollection(isl_patches, facecolor="none", edgecolor="#D62728", linewidth=1.2)
        ax.add_collection(ipc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("EPSG:3083 Easting (km)")
    ax.set_ylabel("EPSG:3083 Northing (km)")
    cb = plt.colorbar(pc, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label(cbar_label, fontsize=8.5)
    return pc


def fig1_spatial_network():
    audit = pd.read_csv(R / "cbg_geometry_audit.csv", dtype={"geoid": "string"})
    poly_df = pd.read_parquet(R / "cbg_polygons_3083.parquet")
    geoms = [shapely_wkb.loads(b) for b in poly_df["wkb_3083"]]
    A_q, _, _, _ = load_weights_npz(R / "spatial_weights_queen.npz")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]}, layout="constrained")

    # Panel A: Spatial Queen Contiguity Graph over Austin CBGs
    ax = axes[0]
    patches = [p for g in geoms for p in _geom_patches(g)]
    pc = PatchCollection(patches, facecolor="#F2F4F7", edgecolor="#B8C0CC", linewidth=0.35)
    ax.add_collection(pc)

    xs = audit["rep_x_3083"].to_numpy() / 1000.0
    ys = audit["rep_y_3083"].to_numpy() / 1000.0
    r_idx, c_idx = A_q.nonzero()
    mask_u = r_idx < c_idx
    seg_x = np.column_stack([xs[r_idx[mask_u]], xs[c_idx[mask_u]], np.full(mask_u.sum(), np.nan)]).ravel()
    seg_y = np.column_stack([ys[r_idx[mask_u]], ys[c_idx[mask_u]], np.full(mask_u.sum(), np.nan)]).ravel()
    ax.plot(seg_x, seg_y, color="#4C78A8", alpha=0.32, linewidth=0.55, zorder=2)

    deg = audit["queen_degree"].to_numpy()
    isl = deg == 0
    sc = ax.scatter(xs[~isl], ys[~isl], c=deg[~isl], cmap="viridis", s=11, zorder=3, edgecolors="none")
    if isl.any():
        ax.scatter(xs[isl], ys[isl], color="#D62728", marker="x", s=45, linewidths=1.5, zorder=4, label=f"Islands (n={isl.sum()})")
        ax.legend(loc="lower right", fontsize=8.5)
    cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Queen Degree", fontsize=8.5)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title("(A) Austin Scenario A (603 CBGs) Queen Contiguity Network")
    ax.set_xlabel("EPSG:3083 Easting (km)")
    ax.set_ylabel("EPSG:3083 Northing (km)")

    # Panel B: Degree Distribution Comparison (Queen vs Rook)
    ax2 = axes[1]
    max_d = int(max(audit["queen_degree"].max(), audit["rook_degree"].max()))
    bins = np.arange(-0.5, max_d + 1.5, 1.0)
    ax2.hist(audit["queen_degree"], bins=bins, alpha=0.65, color="#0072B2", edgecolor="white", label=f"Queen (mean={audit['queen_degree'].mean():.2f}, E=1,826)")
    ax2.hist(audit["rook_degree"], bins=bins, alpha=0.55, color="#D55E00", edgecolor="white", label=f"Rook (mean={audit['rook_degree'].mean():.2f}, E=1,487)")
    ax2.set_xlabel("Contiguity Degree (Number of Neighbors)")
    ax2.set_ylabel("Number of CBGs")
    ax2.set_title("(B) Queen vs. Rook Degree Distribution (3 Islands)")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(G / "fig1_spatial_network.png")
    plt.close(fig)


def fig2_global_moran():
    wk = pd.read_parquet(R / "global_moran_weekly.parquet")
    boot = pd.read_csv(R / "moran_bootstrap.csv")
    summ = pd.read_csv(R / "global_moran_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]}, layout="constrained")

    # Panel A: Weekly Global Moran's I time series (Queen, Actual + Raw Residuals)
    ax = axes[0]
    q = wk[wk["matrix"] == "queen"]
    plot_items = [
        ("actual_count", "count", "Actual Count"),
        ("poisson", "raw", "Poisson Raw Res."),
        ("xgboost", "raw", "XGBoost Raw Res."),
        ("mse_corrected", "raw", "MLP-MSE (Corr.) Raw Res."),
        ("poisson_corrected", "raw", "MLP-Poisson Raw Res."),
    ]
    for s, rt, lbl in plot_items:
        sub = q[(q["series"] == s) & (q["residual_type"] == rt)].sort_values("week_start")
        ax.plot(sub["week_start"], sub["moran_I"], label=lbl, color=PALETTE[s], lw=1.25 if s == "actual_count" else 1.0, alpha=0.88)
    ax.axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.set_title("(A) Weekly Global Moran's I (Queen, 2017–2019, 157 Weeks)")
    ax.set_xlabel("Forecast Week Start")
    ax.set_ylabel("Global Moran's I (Exact S0 = 600)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)

    # Panel B: 13-week Paired Bootstrap 95% CI (Raw vs Pearson Residuals across models + Matrix Sensitivity)
    ax2 = axes[1]
    b13 = boot[(boot["block"] == 13) & (boot["comparison_type"] == "single")]
    order = ["actual_count", "poisson", "xgboost", "mse_corrected", "poisson_corrected"]
    y_pos = np.arange(len(order))

    raw_pts, raw_lo, raw_hi = [], [], []
    prs_pts, prs_lo, prs_hi = [], [], []
    for s in order:
        rt = "count" if s == "actual_count" else "raw"
        row_r = b13[(b13["left"] == s) & (b13["residual_type"] == rt)].iloc[0]
        raw_pts.append(row_r["point"])
        raw_lo.append(row_r["point"] - row_r["lower"])
        raw_hi.append(row_r["upper"] - row_r["point"])
        if s != "actual_count":
            row_p = b13[(b13["left"] == s) & (b13["residual_type"] == "pearson")].iloc[0]
            prs_pts.append(row_p["point"])
            prs_lo.append(row_p["point"] - row_p["lower"])
            prs_hi.append(row_p["upper"] - row_p["point"])
        else:
            prs_pts.append(np.nan)
            prs_lo.append(0.0)
            prs_hi.append(0.0)

    ax2.errorbar(raw_pts, y_pos - 0.14, xerr=[raw_lo, raw_hi], fmt="o", color="#0072B2", capsize=3.5, lw=1.5, label="Raw Residual / Count (Queen, 95% CI)")
    valid_p = np.isfinite(prs_pts)
    ax2.errorbar(
        np.array(prs_pts)[valid_p],
        y_pos[valid_p] + 0.14,
        xerr=[np.array(prs_lo)[valid_p], np.array(prs_hi)[valid_p]],
        fmt="s",
        color="#D55E00",
        capsize=3.5,
        lw=1.5,
        label="Pearson Residual (Queen, 95% CI)",
    )
    # Overlay KNN6 mean raw/count as open triangles for matrix sensitivity
    knn_pts = []
    for s in order:
        rt = "count" if s == "actual_count" else "raw"
        r_k = summ[(summ["matrix"] == "knn6") & (summ["series"] == s) & (summ["residual_type"] == rt)]
        knn_pts.append(r_k["mean_I"].iloc[0] if len(r_k) else np.nan)
    ax2.scatter(knn_pts, y_pos - 0.14, marker="^", facecolors="none", edgecolors="#009E73", s=55, linewidths=1.3, zorder=5, label="KNN-6 Mean (Raw / Count)")

    ax2.axvline(0.0, color="black", ls="--", lw=0.8, alpha=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([MODEL_LABELS[s] for s in order])
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Weekly Global Moran's I (13-Week Block Bootstrap 95% CI)")
    ax2.set_title("(B) Residual Spatial Autocorrelation & Weight Sensitivity")
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.grid(axis="x", alpha=0.25)

    fig.savefig(G / "fig2_global_moran_comparison.png")
    plt.close(fig)


def fig3_lisa_persistence():
    pers = pd.read_csv(R / "local_moran_persistence.csv", dtype={"geoid": "string"})
    diff = pd.read_csv(R / "lisa_spatial_error_comparison.csv", dtype={"geoid": "string"})
    audit = pd.read_csv(R / "cbg_geometry_audit.csv", dtype={"geoid": "string"})
    poly_df = pd.read_parquet(R / "cbg_polygons_3083.parquet")
    geoms = [shapely_wkb.loads(b) for b in poly_df["wkb_3083"]]
    isl_mask = audit["queen_degree"].to_numpy() == 0

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 11.2), layout="constrained")

    # (A) Actual Count LISA Persistence (Signed: +HH% vs -LL%)
    sub_act = pers[(pers["series"] == "actual_count") & (pers["residual_type"] == "count")].set_index("geoid").loc[audit["geoid"]]
    signed_act = (sub_act["pct_hh_fdr"] - sub_act["pct_ll_fdr"]).to_numpy() * 100.0
    _plot_choropleth(axes[0, 0], geoms, signed_act, "RdBu_r", -60, 60, "(A) Actual Count LISA Persistence (HH% − LL%, FDR q<0.05)", "Signed Persistence (% Weeks)", isl_mask)

    # (B) XGBoost Raw Residual LISA Persistence (HH=Underest. cluster, LL=Overest. cluster)
    sub_xgb = pers[(pers["series"] == "xgboost") & (pers["residual_type"] == "raw")].set_index("geoid").loc[audit["geoid"]]
    signed_xgb = (sub_xgb["pct_hh_fdr"] - sub_xgb["pct_ll_fdr"]).to_numpy() * 100.0
    vmax_r = max(10.0, float(np.nanpercentile(np.abs(signed_xgb), 99.5)))
    _plot_choropleth(axes[0, 1], geoms, signed_xgb, "RdBu_r", -vmax_r, vmax_r, "(B) XGBoost Raw Residual LISA (HH=Underest., LL=Overest.)", "Signed Persistence (% Weeks)", isl_mask)

    # (C) MLP-MSE (Corrected) Raw Residual LISA Persistence
    sub_mlp = pers[(pers["series"] == "mse_corrected") & (pers["residual_type"] == "raw")].set_index("geoid").loc[audit["geoid"]]
    signed_mlp = (sub_mlp["pct_hh_fdr"] - sub_mlp["pct_ll_fdr"]).to_numpy() * 100.0
    vmax_m = max(10.0, float(np.nanpercentile(np.abs(signed_mlp), 99.5)))
    _plot_choropleth(axes[1, 0], geoms, signed_mlp, "RdBu_r", -vmax_m, vmax_m, "(C) MLP-MSE (Corr.) Raw Residual LISA (HH=Underest.)", "Signed Persistence (% Weeks)", isl_mask)

    # (D) Mean Residual Spatial Difference: MLP-MSE minus XGBoost (>0 => MLP underestimates more)
    diff_ord = diff.set_index("geoid").loc[audit["geoid"]]
    delta_res = diff_ord["res_diff_mlp_minus_xgb"].to_numpy()
    vlim = float(np.nanpercentile(np.abs(delta_res), 98))
    _plot_choropleth(axes[1, 1], geoms, delta_res, "PuOr_r", -vlim, vlim, "(D) Mean Residual Diff: MLP-MSE − XGBoost (>0: Stronger MLP Underest.)", "Mean Residual Difference (Cases/Wk)", isl_mask)

    fig.savefig(G / "fig3_lisa_persistence_map.png")
    plt.close(fig)


def fig4_temporal_acf():
    summ = pd.read_csv(R / "temporal_acf_summary.csv")
    drift = pd.read_csv(R / "temporal_seasonal_drift.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), layout="constrained")
    lags = [1, 2, 4, 8, 13, 26, 52]
    x = np.arange(len(lags))

    # (A) Per-CBG Median & Mean ACF across 603 independent series
    ax = axes[0]
    t1 = summ[summ["level"] == "cbg"]
    items = [("actual_count", "count"), ("poisson", "raw"), ("xgboost", "raw"), ("mse_corrected", "raw"), ("poisson_corrected", "raw")]
    for s, rt in items:
        sub = t1[(t1["series"] == s) & (t1["residual_type"] == rt)].set_index("lag").loc[lags]
        ax.plot(x, sub["mean_acf"], marker="o", ms=4.5, lw=1.4, color=PALETTE[s], label=MODEL_LABELS[s])
    ax.axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.axhline(1.96 / np.sqrt(157), color="#888888", ls=":", lw=0.9, label="±1.96/√157")
    ax.axhline(-1.96 / np.sqrt(157), color="#888888", ls=":", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in lags])
    ax.set_xlabel("Lag (Weeks)")
    ax.set_ylabel("Mean Per-CBG ACF (Independent Series)")
    ax.set_title("(A) Tier 1: Per-CBG ACF (603 Series)")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.grid(alpha=0.25)

    # (B) Citywide Weekly Aggregate Residual ACF
    ax2 = axes[1]
    t2 = summ[summ["level"] == "citywide"]
    width = 0.16
    offsets = np.linspace(-2 * width, 2 * width, len(items))
    for off, (s, rt) in zip(offsets, items):
        sub = t2[(t2["series"] == s) & (t2["residual_type"] == rt)].set_index("lag").loc[lags]
        ax2.bar(x + off, sub["mean_acf"], width=width, color=PALETTE[s], alpha=0.85, label=MODEL_LABELS[s])
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.axhline(1.96 / np.sqrt(157), color="#888888", ls=":", lw=0.9)
    ax2.axhline(-1.96 / np.sqrt(157), color="#888888", ls=":", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(k) for k in lags])
    ax2.set_xlabel("Lag (Weeks)")
    ax2.set_ylabel("Citywide Aggregate ACF")
    ax2.set_title("(B) Tier 2: Citywide Weekly Aggregate ACF")
    ax2.grid(axis="y", alpha=0.25)

    # (C) Monthly Seasonal Residual Drift (mean raw residual per CBG = Actual - Pred)
    ax3 = axes[2]
    dm = drift[(drift["dim"] == "month") & (drift["residual_type"] == "raw")]
    months = [str(m) for m in range(1, 13)]
    for s in ["poisson", "xgboost", "mse_corrected", "poisson_corrected"]:
        sub = dm[dm["series"] == s].set_index("period").loc[months]
        ax3.plot(range(1, 13), sub["mean_per_cbg"], marker="o", ms=4.5, lw=1.4, color=PALETTE[s], label=MODEL_LABELS[s])
    ax3.axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.6)
    ax3.set_xticks(range(1, 13))
    ax3.set_xlabel("Calendar Month")
    ax3.set_ylabel("Mean Raw Residual (Actual − Pred)")
    ax3.set_title("(C) Monthly Residual Drift (2017–2019)")
    ax3.legend(loc="upper right", fontsize=7.5)
    ax3.grid(alpha=0.25)

    fig.savefig(G / "fig4_temporal_acf_diagnostics.png")
    plt.close(fig)


def fig5_hotspot_static_vs_dynamic():
    stab = pd.read_csv(R / "hotspot_stability.csv")
    pts = pd.read_csv(R / "hotspot_static_vs_dynamic_points.csv").set_index("model")
    boot = pd.read_csv(R / "hotspot_static_vs_dynamic.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), layout="constrained")

    # (A) Pairwise Top-10% Jaccard Heatmap across models + static
    ax = axes[0]
    m_order = ["static_expanding", "poisson", "xgboost", "mse_corrected", "poisson_corrected", "rolling_4w_average"]
    n_m = len(m_order)
    mat = np.eye(n_m)
    sub_j = stab[(stab["analysis"] == "pairwise_jaccard") & (stab["k_pct"] == 10)]
    for _, row in sub_j.iterrows():
        if row["model_a"] in m_order and row["model_b"] in m_order:
            i, j = m_order.index(row["model_a"]), m_order.index(row["model_b"])
            mat[i, j] = mat[j, i] = row["mean"]
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.45, vmax=1.0)
    short_lbls = ["Static\nHist.", "Poisson", "XGBoost", "MLP-MSE", "MLP-Pois", "4w Roll"]
    ax.set_xticks(range(n_m))
    ax.set_xticklabels(short_lbls, fontsize=8, rotation=20)
    ax.set_yticks(range(n_m))
    ax.set_yticklabels(short_lbls, fontsize=8)
    for i in range(n_m):
        for j in range(n_m):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7.8, color="white" if mat[i, j] > 0.78 else "black")
    ax.set_title("(A) Mean Weekly Top-10% Jaccard Similarity")
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)

    # (B) Weekly Turnover Comparison (Top-10%)
    ax2 = axes[1]
    t_order = ["actual_count", "rolling_4w_average", "xgboost", "poisson_corrected", "mse_corrected", "poisson", "static_expanding"]
    t_sub = stab[(stab["analysis"] == "weekly_turnover") & (stab["k_pct"] == 10)].set_index("model_a").loc[t_order]
    y_pos = np.arange(len(t_order))
    colors = [PALETTE.get(m, "#777777") for m in t_order]
    ax2.barh(y_pos, t_sub["mean"] * 100.0, xerr=t_sub["sd"] * 100.0, color=colors, alpha=0.85, capsize=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([MODEL_LABELS.get(m, m) for m in t_order], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Weekly Top-10% Turnover (%) [Mean ± SD]")
    ax2.set_title("(B) Week-to-Week Hotspot Turnover (Top-10%)")
    ax2.grid(axis="x", alpha=0.25)

    # (C) Dynamic Incremental Gain over Static Expanding Mean (Hit Rate @ 5/10/20%, 13w Bootstrap 95% CI)
    ax3 = axes[2]
    b13 = boot[(boot["block"] == 13) & (boot["reference"] == "static_expanding")]
    dyn_order = ["poisson", "xgboost", "mse_corrected", "poisson_corrected"]
    ks = ["hit5", "hit10", "hit20"]
    k_labels = ["Hit@5%", "Hit@10%", "Hit@20%"]
    x_k = np.arange(len(ks))
    w = 0.18
    offs = np.linspace(-1.5 * w, 1.5 * w, len(dyn_order))
    for off, m in zip(offs, dyn_order):
        sub = b13[(b13["model"] == m) & (b13["metric"].isin(ks))].set_index("metric").loc[ks]
        d_pp = sub["delta"].to_numpy() * 100.0
        lo_err = (sub["delta"] - sub["lower"]).to_numpy() * 100.0
        hi_err = (sub["upper"] - sub["delta"]).to_numpy() * 100.0
        ax3.bar(x_k + off, d_pp, width=w, color=PALETTE[m], alpha=0.88, label=MODEL_LABELS[m])
        ax3.errorbar(x_k + off, d_pp, yerr=[lo_err, hi_err], fmt="none", ecolor="black", capsize=2.5, lw=1.0)
    ax3.axhline(0.0, color="black", lw=0.9)
    ax3.set_xticks(x_k)
    ax3.set_xticklabels(k_labels)
    ax3.set_ylim(0.0, 3.35)
    ax3.set_ylabel("Hit Rate Gain vs. Static Expanding Mean (pp)")
    ax3.set_title("(C) Dynamic Hit Gain vs. Static (13w CI)")
    ax3.legend(loc="upper right", fontsize=7.6)
    ax3.grid(axis="y", alpha=0.25)

    fig.savefig(G / "fig5_hotspot_static_vs_dynamic.png")
    plt.close(fig)


def main():
    fig1_spatial_network()
    fig2_global_moran()
    fig3_lisa_persistence()
    fig4_temporal_acf()
    fig5_hotspot_static_vs_dynamic()
    print("Generated all 5 publication figures in", G)


if __name__ == "__main__":
    main()
