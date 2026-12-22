"""Phase 12 Publication-Grade Figures (5 x 300 DPI) for Adaptive ST-GNN Analysis.

Generates into research_extension/phase12/figures/:
  1. fig1_stgnn_ablation_metrics.png       : G0-G6, G4-Unc, G4-Resid, G4-Plus, G4-B5 vs XGB baselines (NLL/RPS/RMSE & 13w CI)
  2. fig2_gate_and_attention_interpretability.png : Adaptive Gate retention g_bar by crime intensity + 12q (beta, gamma, lambda)
  3. fig3_spatial_graph_vs_rewired.png     : Real graph (G4) vs Rewired (G5) quarterly delta-NLL + Top-80 excess-attention geographic edges
  4. fig4_uncertainty_attention_audit.png  : G4-Unc u_{j,t} distribution, intensity decoupling, and net attention shift
  5. fig5_quarterly_drift_and_acl.png      : 12-quarter Mean NLL & Mean Bias highlighting 2018Q4 drift and 2019Q3/Q4 ACL
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.update(PYTHONDONTWRITEBYTECODE="1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

O = Path(__file__).resolve().parent
R = O.parent
FIG_DIR = O / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def plot_fig1_ablation_metrics() -> Path:
    sc = pd.read_csv(O / "probabilistic_metrics_p12.csv")
    bt = pd.read_csv(O / "bootstrap_results_p12.csv")
    bt13 = bt[bt["block"] == 13].copy()

    order = [
        "G0", "G1", "G2", "G3", "G4", "G5", "G6",
        "G4-Unc", "G4-Resid", "G4-Plus", "G4-B5",
        "XGB-Global NB", "XGB-Linear NB", "XGB-Dynamic NB E3", "XGB F4+B5",
    ]
    sub = sc[sc["model"].isin(order)].copy()
    sub["ord"] = sub["model"].map({m: i for i, m in enumerate(order)})
    sub = sub.sort_values("ord")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 6.0), gridspec_kw={"width_ratios": [1.18, 1.08, 1.15]})
    colors = [
        "#2563EB" if m == "G4" else
        "#DC2626" if m == "G5" else
        "#7C3AED" if m in ("G4-Unc", "G4-Resid", "G4-Plus", "G4-B5") else
        "#059669" if m.startswith("XGB") else
        "#64748B"
        for m in sub["model"]
    ]
    y_pos = np.arange(len(sub))

    # Panel A: Mean NLL
    ax = axes[0]
    ax.barh(y_pos, sub["mean_nll"], color=colors, alpha=0.88, height=0.72)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["model"])
    ax.invert_yaxis()
    lo_x = float(sub["mean_nll"].min()) - 0.0018
    hi_x = float(sub["mean_nll"].max()) + 0.0032
    ax.set_xlim(lo_x, hi_x)
    ax.set_xlabel("Mean NB2 NLL (lower is better)")
    ax.set_title("A. Full-Sample Mean NLL (n = 94,671)")
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    for i, val in enumerate(sub["mean_nll"]):
        ax.text(val + 0.00018, i, f"{val:.5f}", va="center", fontsize=7.6)

    # Panel B: Discrete RPS vs RMSE scatter with clean non-overlapping leader lines
    ax = axes[1]
    for _, r in sub.iterrows():
        m = r["model"]
        c = "#2563EB" if m == "G4" else "#DC2626" if m == "G5" else "#059669" if m.startswith("XGB") else "#7C3AED" if m.startswith("G4-") else "#475569"
        mk = "*" if m == "G4" else "D" if m.startswith("XGB") else "o"
        sz = 140 if m == "G4" else 52
        ax.scatter(r["discrete_rps"], r["rmse"], c=c, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.6)

    # Carefully placed non-overlapping annotations with thin leader arrows
    label_offsets = {
        "G0": (-4, -18, "center"),
        "G5": (2, -22, "center"),
        "G6": (6, -32, "left"),
        "G3": (-36, -24, "right"),
        "G4": (-44, -6, "right"),
        "G4-Plus": (-38, 12, "right"),
        "XGB F4+B5": (10, 4, "left"),
        "XGB-Global NB": (8, 10, "left"),
        "XGB-Linear NB": (-2, 18, "center"),
        "XGB-Dynamic NB E3": (-2, 44, "left"),
        "G4-Resid": (26, 16, "left"),
    }
    sub_idx = sub.set_index("model")
    for m, (dx, dy, ha) in label_offsets.items():
        if m not in sub_idx.index:
            continue
        x0, y0 = float(sub_idx.loc[m, "discrete_rps"]), float(sub_idx.loc[m, "rmse"])
        ax.annotate(
            m,
            (x0, y0),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.6,
            fontweight="bold" if m in ("G4", "G4-Resid", "XGB-Dynamic NB E3") else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=1, shrinkB=3),
        )
    ax.set_xlim(0.5142, 0.5191)
    ax.set_ylim(1.388, 1.473)
    ax.set_xlabel("Discrete RPS (lower is better)")
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_title("B. Probabilistic RPS vs Point RMSE Tradeoff")
    ax.grid(alpha=0.3, linestyle="--")

    # Panel C: Paired 13-week Block Bootstrap ΔNLL Forest Plot
    ax = axes[2]
    key_comps = [
        "G4 vs G0", "G4 vs G1", "G4 vs G2", "G4 vs G3", "G4 vs G5", "G4 vs G6",
        "G4-Unc vs G4", "G4-Resid vs G4", "G4-Plus vs G4",
        "G4 vs XGB-Global NB", "G4-Resid vs XGB-Dynamic NB E3", "G4-Resid vs XGB F4+B5",
    ]
    bsub = bt13[(bt13["metric"] == "nll") & (bt13["comparison"].isin(key_comps))].copy()
    bsub["ord"] = bsub["comparison"].map({k: i for i, k in enumerate(key_comps)})
    bsub = bsub.sort_values("ord")
    yp = np.arange(len(bsub))
    ax.axvline(0.0, color="black", linewidth=1.0, linestyle="--")
    for i, (_, r) in enumerate(bsub.iterrows()):
        sig = bool(r["excludes_zero"])
        col = "#059669" if (sig and r["delta"] < 0) else "#DC2626" if (sig and r["delta"] > 0) else "#64748B"
        ax.errorbar(
            r["delta"], i,
            xerr=[[r["delta"] - r["ci_lower"]], [r["ci_upper"] - r["delta"]]],
            fmt="o", color=col, capsize=3, markersize=5, linewidth=1.5,
        )
    ax.set_yticks(yp)
    ax.set_yticklabels(bsub["comparison"], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("ΔNLL (Candidate − Reference, 13w Block 95% CI)")
    ax.set_title("C. Paired 13-Week Block Bootstrap ΔNLL")
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    fig.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig1_stgnn_ablation_metrics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_gate_and_attention() -> Path:
    diag = pd.read_csv(O / "spatial_attention_diagnostics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))

    # Panel A: Gate retention g_bar by CBG crime intensity bucket (zoomed y-axis + clean top-left legend)
    ax = axes[0]
    g_df = diag[(diag["section"] == "gate_by_intensity") & (diag["model"].isin(["G4", "G5", "G4-Unc", "G4-Resid"]))].copy()
    groups_ord = ["B0:[0,0.25)", "B1:[0.25,0.5)", "B2:[0.5,1.0)", "B3:[1.0,2.0)", "B4:[2.0,+inf)", "isolated_deg0"]
    g_df = g_df[g_df["group"].isin(groups_ord)]
    x = np.arange(len(groups_ord))
    models_p = [m for m in ["G4", "G4-Unc", "G4-Resid", "G5"] if m in g_df["model"].unique()]
    w = 0.8 / max(len(models_p), 1)
    palette = {"G4": "#2563EB", "G4-Unc": "#7C3AED", "G4-Resid": "#059669", "G5": "#DC2626"}
    for idx_m, m in enumerate(models_p):
        sub = g_df[g_df["model"] == m].set_index("group").reindex(groups_ord)
        vals = sub["gate_mean"].to_numpy()
        xpos = x + (idx_m - (len(models_p) - 1) / 2) * w
        ax.bar(xpos, vals, width=w * 0.90, label=m, color=palette.get(m, "#64748B"), alpha=0.88)
        if m == "G4":
            for xi, vi in zip(xpos, vals):
                ax.text(xi, vi + 0.008, f"{vi:.3f}", ha="center", va="bottom", fontsize=7.2, color="#1D4ED8", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["[0, 0.25)", "[0.25, 0.5)", "[0.5, 1.0)", "[1.0, 2.0)", "[2.0, +∞)", "Isolated\n(deg=0)"], fontsize=8.5)
    ax.set_ylabel("Mean Self-Retention Gate $\\bar{g}_{i,t}$")
    ax.set_ylim(0.60, 1.09)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.9)
    ax.set_title("A. Adaptive Gate Self-Retention by CBG Crime Intensity")
    ax.legend(frameon=False, loc="upper left", ncol=4, fontsize=8.6)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Panel B: 12-quarter trajectories of learned beta, gamma, lambda (clean headroom for legend)
    ax = axes[1]
    qp = diag[diag["section"] == "quarterly_params"].copy()
    q_ord = sorted(qp["quarter"].unique())
    xq = np.arange(len(q_ord))

    def plot_param(model_name, col, label, color, ls="-", marker="o"):
        sub = qp[qp["model"] == model_name].groupby("quarter")[col].agg(["mean", "std"]).reindex(q_ord)
        if sub["mean"].notna().any():
            m = sub["mean"].to_numpy()
            s = np.nan_to_num(sub["std"].to_numpy(), nan=0.0)
            ax.plot(xq, m, label=label, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=1.8)
            ax.fill_between(xq, m - s, m + s, color=color, alpha=0.14)

    plot_param("G4", "beta", r"G4 Distance Decay $\hat{\beta}_q$ ($\geq 0$)", "#2563EB", "-", "o")
    plot_param("G4", "gamma", r"G4 Similarity $\hat{\gamma}_q$", "#059669", "-", "s")
    plot_param("G4-Unc", "lam", r"G4-Unc Penalty $\hat{\lambda}_q$ ($\geq 0$)", "#7C3AED", "--", "^")
    plot_param("G5", "beta", r"G5 Rewired $\hat{\beta}_q$", "#DC2626", ":", "x")

    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylim(-0.08, 1.09)
    ax.set_xticks(xq)
    ax.set_xticklabels(q_ord, rotation=35, ha="right")
    ax.set_ylabel("Learned Spatial Parameter Value (3-seed mean ± 1 SD)")
    ax.set_title("B. Quarterly Stability of Learned Spatial Attention Parameters")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.4)
    ax.grid(alpha=0.3, linestyle="--")

    fig.tight_layout(w_pad=2.4)
    out = FIG_DIR / "fig2_gate_and_attention_interpretability.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_real_vs_rewired() -> Path:
    reg = pd.read_csv(O / "regime_sensitivity_p12.csv")
    edge_path = O / "edge_attention_audit_p12.csv"
    geo = pd.read_csv(R / "phase8c" / "results" / "cbg_geometry_audit.csv")
    geo["geoid"] = geo["geoid"].astype(str)
    geo = geo.set_index("geoid")

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))

    # Panel A: Quarterly ΔNLL (G4 - G5)
    ax = axes[0]
    q_reg = reg[reg["slice_type"] == "quarter"].copy()
    g4_q = q_reg[q_reg["model"] == "G4"].set_index("slice_name")["mean_nll"]
    g5_q = q_reg[q_reg["model"] == "G5"].set_index("slice_name")["mean_nll"]
    qs = sorted(g4_q.index)
    diff = (g4_q.loc[qs] - g5_q.loc[qs]).to_numpy()
    cols = ["#059669" if d < 0 else "#DC2626" for d in diff]
    ax.bar(np.arange(len(qs)), diff, color=cols, alpha=0.88)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_ylim(float(diff.min()) * 1.18, float(diff.max()) * 1.20)
    ax.set_xticks(np.arange(len(qs)))
    ax.set_xticklabels(qs, rotation=35, ha="right")
    ax.set_ylabel("ΔNLL = NLL(G4 Real) − NLL(G5 Rewired)")
    ax.set_title("A. Real Geographic Graph vs Rewired Control by Quarter")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for i, v in enumerate(diff):
        va = "top" if v < 0 else "bottom"
        pad = -0.00012 if v < 0 else 0.00012
        ax.text(i, v + pad, f"{v:+.4f}", ha="center", va=va, fontsize=7.4)

    # Panel B: Top-80 Excess Spatial Attention Edges (attn_g4 - 1/deg) showing genuine attention focus
    ax = axes[1]
    ax.scatter(geo["rep_lon"], geo["rep_lat"], s=7, c="#CBD5E1", alpha=0.75, zorder=1, label="Austin CBGs (n=603)")
    if edge_path.exists():
        edf = pd.read_csv(edge_path)
        edf["src_geoid"] = edf["src_geoid"].astype(str)
        edf["dst_geoid"] = edf["dst_geoid"].astype(str)
        deg_map = edf.groupby("src_geoid").size()
        edf["uniform_w"] = 1.0 / edf["src_geoid"].map(deg_map)
        edf["excess_attn"] = edf["attn_g4"] - edf["uniform_w"]
        top_e = edf.nlargest(80, "excess_attn")
        for _, r in top_e.iterrows():
            x0, y0 = geo.loc[r["src_geoid"], "rep_lon"], geo.loc[r["src_geoid"], "rep_lat"]
            x1, y1 = geo.loc[r["dst_geoid"], "rep_lon"], geo.loc[r["dst_geoid"], "rep_lat"]
            lw = 0.9 + 5.0 * max(float(r["excess_attn"]), 0.0)
            ax.plot([x0, x1], [y0, y1], color="#2563EB", alpha=0.62, linewidth=lw, zorder=2)
        hub_geoids = top_e["dst_geoid"].value_counts().head(8).index.tolist()
        ax.scatter(
            geo.loc[hub_geoids, "rep_lon"],
            geo.loc[hub_geoids, "rep_lat"],
            s=48, c="#DC2626", edgecolors="white", linewidths=0.7, zorder=4, label="Top Up-Weighted Neighbor Hubs",
        )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("B. Top-80 Up-Weighted G4 Attention Edges (Attn − 1/deg)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig3_spatial_graph_vs_rewired.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig4_uncertainty_audit() -> Path:
    edf = pd.read_csv(O / "edge_attention_audit_p12.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))

    # Panel A: u_rel vs raw SD(U) correlation with crime intensity
    ax = axes[0]
    rho_rel = float(spearmanr(edf["dst_u_rel"], edf["dst_roll52"]).statistic)
    rho_raw = float(spearmanr(edf["dst_u_sd_raw"], edf["dst_roll52"]).statistic)
    ax.scatter(edf["dst_roll52"], edf["dst_u_rel"], s=8, alpha=0.35, color="#2563EB", label=f"CBG-Mean Relative $u_{{j,t}}$ (ρ={rho_rel:+.3f})")
    ax.set_xlabel("Neighbor 52-Week Mean Crime Intensity")
    ax.set_ylabel(r"Relative Uncertainty $u_{j,t} = \mathrm{SD}(U)/(\hat{y}_{\mathrm{EB}}+1)$")
    ax.set_title(f"A. Frequency Decoupling (Raw SD ρ={rho_raw:+.3f})")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.3, linestyle="--")

    # Panel B: Attention shift (G4-Unc - G4) by neighbor u_rel quartile
    ax = axes[1]
    edf["u_q"] = pd.qcut(edf["dst_u_rel"], 4, labels=["Q1 (Lowest u)", "Q2", "Q3", "Q4 (Highest u)"])
    grp_u = edf.groupby("u_q", observed=False)["attn_diff_unc_minus_g4"].agg(["mean", "sem"])
    colors = ["#059669" if v >= 0 else "#DC2626" for v in grp_u["mean"]]
    ax.bar(np.arange(4), grp_u["mean"], yerr=1.96 * grp_u["sem"], color=colors, alpha=0.88, capsize=4)
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_ylim(-0.0010, 0.00112)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(grp_u.index, fontsize=8.6)
    ax.set_ylabel("Mean Attention Shift (G4-Unc − G4)")
    ax.set_title("B. Net Attention Re-weighting by Relative Uncertainty")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Panel C: Attention shift by neighbor crime intensity quartile
    ax = axes[2]
    edf["int_q"] = pd.qcut(edf["dst_roll52"], 4, labels=["Q1 (Low Crime)", "Q2", "Q3", "Q4 (Hotspot)"])
    grp_i = edf.groupby("int_q", observed=False)["attn_diff_unc_minus_g4"].agg(["mean", "sem"])
    sp_shift = float(spearmanr(edf["attn_diff_unc_minus_g4"], edf["dst_roll52"]).statistic)
    colors_i = ["#2563EB" if v >= 0 else "#F59E0B" for v in grp_i["mean"]]
    ax.bar(np.arange(4), grp_i["mean"], yerr=1.96 * grp_i["sem"], color=colors_i, alpha=0.88, capsize=4)
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_ylim(-0.00062, 0.00108)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(grp_i.index, fontsize=8.6)
    ax.set_ylabel("Mean Attention Shift (G4-Unc − G4)")
    ax.set_title(f"C. Hotspot Audit: Shift vs Intensity (ρ={sp_shift:+.3f})")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.tight_layout(w_pad=2.0)
    out = FIG_DIR / "fig4_uncertainty_attention_audit.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig5_quarterly_drift() -> Path:
    reg = pd.read_csv(O / "regime_sensitivity_p12.csv")
    q_reg = reg[reg["slice_type"] == "quarter"].copy()
    qs = sorted(q_reg["slice_name"].unique())
    xq = np.arange(len(qs))

    models_show = [
        ("G0", "#94A3B8", "--", "o"),
        ("G4", "#2563EB", "-", "o"),
        ("G4-Resid", "#7C3AED", "-", "s"),
        ("XGB-Global NB", "#F59E0B", ":", "^"),
        ("XGB-Dynamic NB E3", "#059669", "-", "D"),
        ("XGB F4+B5", "#DC2626", "-.", "v"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(13.8, 8.4), sharex=True)

    idx_18q4 = qs.index("2018Q4")
    idx_19q3 = qs.index("2019Q3")
    for ax in axes:
        ax.axvspan(idx_18q4 - 0.35, idx_18q4 + 0.35, color="#FEF3C7", alpha=0.75, zorder=0, label="2018Q4 Macro Drift" if ax is axes[0] else None)
        ax.axvspan(idx_19q3 - 0.35, idx_19q3 + 0.35, color="#FEE2E2", alpha=0.75, zorder=0, label="2019Q3 ACL Outlier" if ax is axes[0] else None)

    for m, col, ls, mk in models_show:
        sub = q_reg[q_reg["model"] == m].set_index("slice_name").reindex(qs)
        if sub["mean_nll"].isna().all():
            continue
        axes[0].plot(xq, sub["mean_nll"], label=m, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.8)
        axes[1].plot(xq, sub["mean_bias"], label=m, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.8)

    axes[0].set_ylim(1.10, 1.272)
    axes[0].set_ylabel("Quarterly Mean NB2 NLL ↓")
    axes[0].set_title("A. 12-Quarter Mean NB2 NLL Trajectory (Highlighting 2018Q4 Drift & 2019Q3 ACL)")
    axes[0].legend(frameon=False, ncol=4, loc="upper left", fontsize=8.6)
    axes[0].grid(alpha=0.3, linestyle="--")

    axes[1].axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    axes[1].set_ylabel("Quarterly Mean Bias (μ − y)")
    axes[1].set_title("B. 12-Quarter Mean Bias Trajectory")
    axes[1].set_xticks(xq)
    axes[1].set_xticklabels(qs, rotation=30, ha="right")
    axes[1].grid(alpha=0.3, linestyle="--")

    fig.tight_layout(h_pad=1.6)
    out = FIG_DIR / "fig5_quarterly_drift_and_acl.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    paths = [
        plot_fig1_ablation_metrics(),
        plot_fig2_gate_and_attention(),
        plot_fig3_real_vs_rewired(),
        plot_fig4_uncertainty_audit(),
        plot_fig5_quarterly_drift(),
    ]
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
