"""Phase 9: Publication-quality figures for Spatial Feature Engineering & Citywide Macro Momentum."""
import os
import sys
from pathlib import Path

os.environ.update(PYTHONDONTWRITEBYTECODE="1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
RE = O.parent
sys.path.insert(0, str(O))
sys.path.insert(0, str(RE / "phase8a"))

import score as p8a_score

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

COLORS = {
    "xgb_s0": "#333333",
    "xgb_s1_queen": "#0072B2",
    "xgb_s1_knn6": "#56B4E9",
    "xgb_s1_dist": "#009E73",
    "xgb_s1_shuffled": "#999999",
    "xgb_m1": "#E69F00",
    "xgb_s1_m1": "#D55E00",
    "poisson_s0": "#888888",
    "poisson_s1_m1": "#AA4499",
    "mlp_pois_arm_e": "#77AADD",
    "mlp_pois_s0_ep20": "#4477AA",
    "mlp_pois_s1_m1_ep20": "#CC6677",
    "mlp_pois_s1_m1_2stage": "#228833",
}


def compute_single_cis_13w(ws: pd.DataFrame):
    idx13 = np.load(RE / "phase8a" / "indices.npz")["13"].astype(np.int64)
    out = {}
    for m, g in ws.groupby("model"):
        g = g.sort_values("week_start").reset_index(drop=True)
        pt = p8a_score.metrics(g)
        bt = p8a_score.metrics(g, idx=idx13)
        out[m] = {}
        for k in ["rmse", "deviance", "bias", "hit10", "mae"]:
            lo, hi = np.quantile(bt[k], [0.025, 0.975])
            out[m][k] = (float(pt[k]), float(lo), float(hi))
    return out


def plot_fig1_ablation():
    """Fig 1: Paired Delta vs XGB(S0) for Deviance & RMSE, plus absolute Mean Bias and Hit@10% with 13w 95% CIs."""
    mm = pd.read_csv(O / "model_metrics.csv").set_index("model")
    ws = pd.read_csv(O / "weekly_statistics.csv")
    boot = pd.read_csv(O / "bootstrap_comparisons.csv")
    cis = compute_single_cis_13w(ws)

    # Models for paired delta vs xgb_s0
    idx13 = np.load(RE / "phase8a" / "indices.npz")["13"].astype(np.int64)
    by_m = {m: g.sort_values("week_start").reset_index(drop=True) for m, g in ws.groupby("model")}
    pt_s0 = p8a_score.metrics(by_m["xgb_s0"])
    bt_s0 = p8a_score.metrics(by_m["xgb_s0"], idx=idx13)

    ablation_models = [
        ("xgb_s1_queen", "XGB + S1 (Queen+1NN)"),
        ("xgb_s1_knn6", "XGB + S1 (KNN-6)"),
        ("xgb_s1_dist", "XGB + S1 (Dist Decay)"),
        ("xgb_s1_shuffled", "XGB + S1 (Shuffled NegCtrl)"),
        ("xgb_m1", "XGB + M1 (City Momentum)"),
        ("xgb_s1_m1", "XGB + S1(Dist) + M1"),
        ("mlp_pois_s0_ep20", "MLP-Pois (S0, ep20)"),
        ("mlp_pois_s1_m1_ep20", "MLP-Pois (S1+M1, 1-Stage)"),
        ("mlp_pois_s1_m1_2stage", "MLP-Pois (S1+M1, 2-Stage)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))

    # (a) Paired Delta Poisson Deviance vs XGB (S0)
    # (b) Paired Delta RMSE vs XGB (S0)
    for ax, metric, title, xlabel, fmt_d, fmt_a in [
        (axes[0, 0], "deviance", "(a) Paired Δ Poisson Deviance vs. XGBoost (S0)", "Δ Mean Poisson Deviance (< 0 improves)", "{:+.4f}", "{:.4f}"),
        (axes[0, 1], "rmse", "(b) Paired Δ RMSE vs. XGBoost (S0)", "Δ Validation RMSE (< 0 improves)", "{:+.4f}", "{:.4f}"),
    ]:
        y_pos = np.arange(len(ablation_models))[::-1]
        deltas, lo_e, hi_e, abs_vals, cols = [], [], [], [], []
        for m, _ in ablation_models:
            pt_m = p8a_score.metrics(by_m[m])[metric]
            bt_m = p8a_score.metrics(by_m[m], idx=idx13)[metric]
            d_pt = float(pt_m - pt_s0[metric])
            lo, hi = np.quantile(bt_m - bt_s0[metric], [0.025, 0.975])
            deltas.append(d_pt)
            lo_e.append(d_pt - float(lo))
            hi_e.append(float(hi) - d_pt)
            abs_vals.append(float(pt_m))
            cols.append(COLORS[m])

        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.4, label=f"XGBoost S0 = {fmt_a.format(pt_s0[metric])}")
        for yp, d, le, he, c, av in zip(y_pos, deltas, lo_e, hi_e, cols, abs_vals):
            ax.errorbar(d, yp, xerr=[[le], [he]], fmt="o", color=c, ecolor=c, elinewidth=2.0, capsize=4, markersize=7)
            sig = "*" if (d - le > 0 or d + he < 0) else ""
            ax.text(d + he + 0.0008 * (1 if metric == "deviance" else 3.5), yp, f"{fmt_d.format(d)}{sig} ({fmt_a.format(av)})", va="center", ha="left", fontsize=8.3, color="#222222")

        ax.set_yticks(y_pos)
        ax.set_yticklabels([lbl for _, lbl in ablation_models], fontsize=8.8)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        xmin = min(d - le for d, le in zip(deltas, lo_e))
        xmax = max(d + he for d, he in zip(deltas, hi_e))
        span = max(xmax - xmin, 0.005)
        ax.set_xlim(xmin - 0.10 * span, xmax + 0.42 * span)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    # (c) Mean Bias (with XGB S0 & MLP Arm E included)
    bias_models = [
        ("xgb_s0", "XGB\n(S0)"),
        ("xgb_s1_queen", "XGB+S1\n(Queen)"),
        ("xgb_s1_dist", "XGB+S1\n(Dist)"),
        ("xgb_s1_shuffled", "XGB+S1\n(Shuf)"),
        ("xgb_m1", "XGB\n+M1"),
        ("xgb_s1_m1", "XGB\n+S1+M1"),
        ("mlp_pois_arm_e", "MLP\n(Arm E)"),
        ("mlp_pois_s0_ep20", "MLP\n(S0 ep20)"),
        ("mlp_pois_s1_m1_ep20", "MLP\n(1-Stg)"),
        ("mlp_pois_s1_m1_2stage", "MLP\n(2-Stg)"),
    ]
    x = np.arange(len(bias_models))
    for ax, metric, title, ylabel, fmt, ref_zero, ylim in [
        (axes[1, 0], "bias", "(c) Mean Bias (Predicted - Actual, 13-Week 95% CI)", "Mean Bias", "{:+.4f}", True, (-0.095, 0.035)),
        (axes[1, 1], "hit10", "(d) Macro Hit Rate @ 10% Coverage (13-Week 95% CI)", "Hit Rate @ 10%", "{:.4f}", False, (0.365, 0.388)),
    ]:
        pts = [cis[m][metric][0] for m, _ in bias_models]
        lo_e = [cis[m][metric][0] - cis[m][metric][1] for m, _ in bias_models]
        hi_e = [cis[m][metric][2] - cis[m][metric][0] for m, _ in bias_models]
        bar_c = [COLORS[m] for m, _ in bias_models]
        ax.bar(x, pts, color=bar_c, alpha=0.86, width=0.64, edgecolor="#222222", linewidth=0.7)
        ax.errorbar(x, pts, yerr=[lo_e, hi_e], fmt="none", ecolor="#111111", elinewidth=1.3, capsize=3)
        if ref_zero:
            ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.3)
        else:
            ax.axhline(cis["xgb_s0"][metric][0], color="#333333", linestyle="--", linewidth=1.4, label=f"XGB S0 ({cis['xgb_s0'][metric][0]:.4f})")
            ax.legend(loc="lower right", frameon=True)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in bias_models], fontsize=8.0)
        ax.set_ylim(*ylim)
        span = ylim[1] - ylim[0]
        for i, v in enumerate(pts):
            if v >= 0:
                yt = min(v + hi_e[i] + 0.02 * span, ylim[1] - 0.04 * span)
                va = "bottom"
            else:
                yt = max(v - lo_e[i] - 0.02 * span, ylim[0] + 0.04 * span)
                va = "top"
            ax.text(i, yt, fmt.format(v), ha="center", va=va, fontsize=7.5, fontweight="bold")

    fig.suptitle(
        "Phase 9 Controlled Feature Engineering & Two-Stage Refit Ablation (2017–2019, 13-Week Block 95% CIs)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(O / "fig1_ablation_metrics_ci.png")
    plt.close(fig)


def plot_fig2_residual_moran_acf():
    """Fig 2: Closed-loop Phase 8C retest — Residual Global Moran's I & Citywide Residual ACF (Lags 1-52)."""
    rdf = pd.read_csv(O / "residual_diagnostics_comparison.csv").set_index("model")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # (a) Global Moran's I (Raw & Pearson residuals on Phase 8C Queen matrix)
    ax0 = axes[0]
    m_list = [
        ("xgb_s0", "XGB (S0)"),
        ("xgb_s1_queen", "XGB+S1 (Queen)"),
        ("xgb_s1_dist", "XGB+S1 (Dist)"),
        ("xgb_s1_shuffled", "XGB+S1 (Shuf)"),
        ("xgb_m1", "XGB+M1"),
        ("xgb_s1_m1", "XGB+S1+M1"),
        ("poisson_s0", "Poisson (S0)"),
        ("poisson_s1_m1", "Poisson+S1+M1"),
        ("mlp_pois_arm_e", "MLP (Arm E)"),
        ("mlp_pois_s1_m1_2stage", "MLP (2-Stage)"),
    ]
    x = np.arange(len(m_list))
    w = 0.36
    raw_v = [rdf.loc[m, "moran_raw_mean"] for m, _ in m_list]
    raw_lo = [rdf.loc[m, "moran_raw_mean"] - rdf.loc[m, "moran_raw_lower"] for m, _ in m_list]
    raw_hi = [rdf.loc[m, "moran_raw_upper"] - rdf.loc[m, "moran_raw_mean"] for m, _ in m_list]
    pea_v = [rdf.loc[m, "moran_pearson_mean"] for m, _ in m_list]
    pea_lo = [rdf.loc[m, "moran_pearson_mean"] - rdf.loc[m, "moran_pearson_lower"] for m, _ in m_list]
    pea_hi = [rdf.loc[m, "moran_pearson_upper"] - rdf.loc[m, "moran_pearson_mean"] for m, _ in m_list]

    ax0.bar(x - w / 2, raw_v, width=w, color="#0072B2", alpha=0.86, edgecolor="#222222", linewidth=0.6, label="Raw Residual (y - μ̂)")
    ax0.errorbar(x - w / 2, raw_v, yerr=[raw_lo, raw_hi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.5)
    ax0.bar(x + w / 2, pea_v, width=w, color="#E69F00", alpha=0.86, edgecolor="#222222", linewidth=0.6, label="Pearson Residual")
    ax0.errorbar(x + w / 2, pea_v, yerr=[pea_lo, pea_hi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.5)
    ax0.axhline(0.0, color="#222222", linestyle="-", linewidth=1.0)
    ax0.axhline(rdf.loc["xgb_s0", "moran_raw_mean"], color="#0072B2", linestyle="--", linewidth=1.2, alpha=0.65, label=f"Phase 8C XGB S0 Raw ({rdf.loc['xgb_s0', 'moran_raw_mean']:.4f})")
    ax0.set_title("(a) Residual Global Moran's I (Phase 8C Queen, 157-Week Mean)")
    ax0.set_ylabel("Global Moran's I (13-Week 95% CI)")
    ax0.set_ylim(0.0, 0.045)
    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl for _, lbl in m_list], rotation=32, ha="right", fontsize=8.4)
    ax0.legend(loc="upper left", frameon=True, fontsize=8.2, framealpha=0.92)

    # (b) Citywide Weekly Aggregate Residual ACF across lags 1, 2, 4, 8, 13, 26, 52
    ax1 = axes[1]
    lags = [1, 2, 4, 8, 13, 26, 52]
    lx = np.arange(len(lags))
    band = 1.96 / np.sqrt(157.0)
    ax1.axhspan(-band, band, color="#CCCCCC", alpha=0.38, label=f"White-Noise 95% Band (±{band:.3f})")
    ax1.axhline(0.0, color="#222222", linestyle="-", linewidth=0.9)

    acf_specs = [
        ("xgb_s0", "XGB (S0, Phase 8C)", "#333333", "o", "--"),
        ("xgb_s1_dist", "XGB + S1 (Dist)", "#009E73", "^", ":"),
        ("xgb_m1", "XGB + M1 (City Mom.)", "#E69F00", "s", "-"),
        ("xgb_s1_m1", "XGB + S1 + M1", "#D55E00", "D", "-"),
        ("poisson_s0", "Poisson (S0)", "#888888", "v", ":"),
        ("poisson_s1_m1", "Poisson + S1 + M1", "#AA4499", "P", "--"),
        ("mlp_pois_s1_m1_2stage", "MLP-Pois (S1+M1, 2-Stage)", "#228833", "*", "-"),
    ]
    for m, lbl, col, mk, ls in acf_specs:
        vals = [rdf.loc[m, f"city_acf_lag{k}"] for k in lags]
        ax1.plot(lx, vals, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.5, label=lbl)

    ax1.set_title("(b) Citywide Weekly Aggregate Residual ACF (Lags 1–52)")
    ax1.set_ylabel("Sample Autocorrelation (ACF)")
    ax1.set_xlabel("Lag (Weeks)")
    ax1.set_xticks(lx)
    ax1.set_xticklabels([str(k) for k in lags])
    ax1.legend(loc="upper right", frameon=True, fontsize=8.0, ncol=1)

    fig.suptitle(
        "Closed-Loop Spatiotemporal Residual Diagnostics Before and After S1 + M1 Feature Engineering",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(O / "fig2_residual_moran_acf_reduction.png")
    plt.close(fig)


def plot_fig3_two_stage_and_importance():
    """Fig 3: Quarterly Bias Trajectory (MLP Two-Stage Refit vs 1-Stage & XGB) + XGBoost Top-20 Feature Gain."""
    qm = pd.read_csv(O / "quarterly_metrics.csv")
    imp = pd.read_csv(O / "xgb_feature_importance.csv")

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.2))

    # (a) Quarterly Mean Bias Trajectory
    ax0 = axes[0]
    quarters = sorted(qm.quarter.unique())
    qx = np.arange(len(quarters))
    # Highlight 2018Q3 - 2019Q4 surge period
    surge_start = quarters.index("2018Q3")
    ax0.axvspan(surge_start - 0.35, len(quarters) - 0.5, color="#FDEBD0", alpha=0.45, label="2018Q3–2019Q4 Crime Surge (+18%)")
    ax0.axhline(0.0, color="#222222", linestyle="--", linewidth=1.2)

    q_specs = [
        ("mlp_pois_arm_e", "MLP-Pois (Arm E, S0 ep8)", "#77AADD", "o", ":"),
        ("mlp_pois_s0_ep20", "MLP-Pois (S0, ep20, 1-Stg)", "#4477AA", "^", "--"),
        ("mlp_pois_s1_m1_ep20", "MLP-Pois (S1+M1, 1-Stg)", "#CC6677", "s", "-"),
        ("mlp_pois_s1_m1_2stage", "MLP-Pois (S1+M1, 2-Stage Refit)", "#228833", "D", "-"),
        ("xgb_s0", "XGBoost (S0, Phase 8A)", "#333333", "x", "--"),
        ("xgb_s1_m1", "XGB + S1 + M1", "#D55E00", "P", "-"),
    ]
    for m, lbl, col, mk, ls in q_specs:
        sub = qm[qm.model == m].set_index("quarter").loc[quarters, "bias"].to_numpy()
        ax0.plot(qx, sub, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6, label=lbl)

    ax0.set_title("(a) Quarterly Mean Bias Across 2018Q3–2019Q4 Surge (S1+M1 & 2-Stage Refit)")
    ax0.set_ylabel("Quarterly Mean Bias (Predicted - Actual)")
    ax0.set_xlabel("Validation Quarter (2017Q1–2019Q4)")
    ax0.set_xticks(qx)
    ax0.set_xticklabels(quarters, rotation=32, ha="right", fontsize=8.5)
    ax0.legend(loc="lower left", frameon=True, fontsize=8.0)

    # (b) XGBoost (XGB + S1 + M1) Top-20 Features by 12-Quarter Mean Total Gain
    ax1 = axes[1]
    top20 = imp.head(20).iloc[::-1]
    grp_colors = {
        "S0 (Original)": "#5B84B1",
        "S1 (Spatial Lag)": "#009E73",
        "M1 (City Momentum)": "#D55E00",
    }
    colors_bar = [grp_colors[g] for g in top20["feature_group"]]
    y_pos = np.arange(len(top20))
    shares = top20["total_gain_share"].to_numpy() * 100.0
    ax1.barh(y_pos, shares, color=colors_bar, alpha=0.88, edgecolor="#222222", linewidth=0.6)
    for yp, sh in zip(y_pos, shares):
        ax1.text(sh + 0.35, yp, f"{sh:.2f}%", va="center", ha="left", fontsize=7.8)

    # Legend patches for feature groups
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, edgecolor="#222222", label=k) for k, c in grp_colors.items()]
    ax1.legend(handles=handles, loc="lower right", frameon=True, fontsize=8.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top20["feature"].tolist(), fontsize=8.3)
    ax1.set_title("(b) XGBoost (S1+M1) Top-20 Features by 12-Quarter Total Gain Share")
    ax1.set_xlabel("Share of Total Tree Split Gain (%)")
    ax1.set_xlim(0, max(shares) * 1.18)

    fig.suptitle(
        "MLP Two-Stage Refit Bias Recovery & XGBoost Spatial/Macro Feature Importance Audit",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(O / "fig3_two_stage_bias_and_importance.png")
    plt.close(fig)


def main():
    plot_fig1_ablation()
    plot_fig2_residual_moran_acf()
    plot_fig3_two_stage_and_importance()
    print("Saved fig1_ablation_metrics_ci.png, fig2_residual_moran_acf_reduction.png, fig3_two_stage_bias_and_importance.png", flush=True)


if __name__ == "__main__":
    main()
