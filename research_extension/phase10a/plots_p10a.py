"""Phase 10A Publication-Grade Figures (English titles & axes, unified academic styling, 300 DPI).

Generates:
  1. fig1_nb_solver_convergence.png
     - Panel A: Observed Newton vs Fisher Scoring convergence trajectories (log-likelihood gap vs iterations,
                fixed-alpha & joint Profile MLE on real 2017Q1 Austin crime data)
     - Panel B: Precision & iteration benchmark vs statsmodels.NegativeBinomial across synthetic & real quarters
  2. fig2_prob_metrics_and_oof_alpha.png
     - Panel A: Validation Mean NLL & Discrete RPS comparison across 6 core models
     - Panel B: Out-of-sample Zero-Count Calibration by As-of Historical Intensity Stratum
     - Panel C: 12-Quarter Dispersion alpha_q Evolution (OOF 52w vs OOF Full vs In-sample 52w/Full vs NB2-GLM)
  3. fig3_pit_and_coverage_p10a.png
     - Top Row (4 panels): 20-bin Randomized PIT density histograms (Poisson+S1+M1, NB2-GLM, XGB-Poisson, XGB-Global NB OOF)
     - Bottom Left: Empirical vs Nominal Prediction Interval Coverage (50%, 80%, 90%, 95%)
     - Bottom Right: 90% Interval Coverage vs Sharpness (Mean Width) Trade-off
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

O = Path(__file__).resolve().parent

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 12.0,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
    }
)

# Colorblind-safe Okabe-Ito / Tol palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#6C757D"
C_DARK = "#222222"


def make_fig1():
    traces = pd.read_csv(O / "solver_convergence_traces.csv")
    bench = pd.read_csv(O / "solver_benchmark.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: Convergence trajectory on real_2017Q1_20feat
    ax = axes[0]
    sub = traces[traces["dataset"] == "real_2017Q1_20feat"]
    styles = [
        ("fixed_alpha", "Observed Newton", C_BLUE, "-", "o", "Observed Newton (fixed $\\alpha$)"),
        ("fixed_alpha", "Fisher Scoring", C_ORANGE, "-", "s", "Fisher Scoring / IRLS (fixed $\\alpha$)"),
        ("joint_profile", "Observed Newton", C_SKY, "--", "^", "Observed Newton (joint Profile MLE)"),
        ("joint_profile", "Fisher Scoring", C_YELLOW, "--", "d", "Fisher Scoring (joint Profile MLE)"),
    ]
    for mode, kern, col, ls, mk, lbl in styles:
        s = sub[(sub["mode"] == mode) & (sub["kernel"] == kern)].sort_values("cum_iter")
        if len(s) == 0:
            continue
        ax.semilogy(
            s["cum_iter"],
            np.maximum(s["ll_gap"], 1e-14),
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=4.5,
            linewidth=1.8,
            label=f"{lbl} ({len(s)} iters)",
        )
    ax.set_xlabel("Cumulative Inner Iteration ($k$)")
    ax.set_ylabel("Log-Likelihood Gap $\\ell^* - \\ell^{(k)}$ (log scale)")
    ax.set_title("A. Convergence Trajectory on Real 2017Q1 Data ($\\lambda=0$)")
    ax.set_ylim(1e-14, None)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Precision vs statsmodels & Fixed-alpha iterations across 3 datasets
    ax2 = axes[1]
    ds_order = ["synthetic_nb2_n10k", "real_2017Q1_20feat", "real_2019Q1_20feat"]
    ds_labels = ["Synthetic NB2\n(N=10k, p=6)", "Real 2017Q1\n(N=393k, p=21)", "Real 2019Q1\n(N=456k, p=21)"]
    x = np.arange(len(ds_order))
    w = 0.24

    sub_n = bench[bench["solver"] == "Observed Newton"].set_index("dataset").loc[ds_order]
    sub_f = bench[bench["solver"] == "Fisher Scoring"].set_index("dataset").loc[ds_order]

    # Plot max |beta - beta_sm| and |alpha - alpha_sm| on log scale
    b1 = ax2.bar(x - w, np.maximum(sub_n["max_beta_err_vs_sm"], 1e-14), width=w, color=C_BLUE, label="Newton: $\\max|\\Delta\\beta|$ vs SM")
    b2 = ax2.bar(x, np.maximum(sub_f["max_beta_err_vs_sm"], 1e-14), width=w, color=C_ORANGE, label="Fisher: $\\max|\\Delta\\beta|$ vs SM")
    b3 = ax2.bar(x + w, np.maximum(sub_n["alpha_err_vs_sm"], 1e-14), width=w, color=C_GREEN, label="Newton: $|\\Delta\\alpha|$ vs SM")

    ax2.set_yscale("log")
    ax2.axhline(1e-8, color=C_DARK, linestyle=":", linewidth=1.2, label="Strict $10^{-8}$ tolerance")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_labels)
    ax2.set_ylabel("Absolute Error vs. statsmodels.NegativeBinomial")
    ax2.set_title("B. Precision Alignment vs. statsmodels & Iteration Counts")
    ax2.set_ylim(1e-15, 8e-4)

    # Annotate iteration counts (Newton vs Fisher fixed-alpha / joint)
    for i, ds in enumerate(ds_order):
        ni_fix = int(sub_n.loc[ds, "fixed_alpha_iters"])
        fi_fix = int(sub_f.loc[ds, "fixed_alpha_iters"])
        ni_j = int(sub_n.loc[ds, "inner_iterations"])
        fi_j = int(sub_f.loc[ds, "inner_iterations"])
        ax2.text(
            i,
            1.6e-6,
            f"Fixed-$\\alpha$: N={ni_fix}, F={fi_fix}\nJoint: N={ni_j}, F={fi_j}",
            ha="center",
            va="top",
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
        )
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    fig.suptitle("NB2 Custom MLE Solver: Observed Newton-Raphson vs. Fisher Scoring (IRLS)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(O / "fig1_nb_solver_convergence.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    pm_df = pd.read_csv(O / "probabilistic_metrics.csv").set_index("model")
    zs_df = pd.read_csv(O / "zero_calibration_by_intensity.csv")
    adf = pd.read_csv(O / "xgb_alpha_oof_vs_insample.csv")
    qdf = pd.read_csv(O / "nb_glm_quarters.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    # Panel A: Mean NLL & Discrete RPS across 6 core models
    ax = axes[0]
    models_a = [
        ("poisson_s1_m1", "Poisson\nGLM"),
        ("nb2_glm_s1_m1", "NB2\nGLM"),
        ("mlp_pois_s1_m1_2stage", "MLP-Pois\n(2-Stage)"),
        ("xgb_poisson", "XGB-\nPoisson"),
        ("xgb_global_nb_insample", "XGB-NB\n(In-sample)"),
        ("xgb_global_nb_oof", "XGB-NB\n(OOF 52w)"),
    ]
    keys = [m[0] for m in models_a]
    lbls = [m[1] for m in models_a]
    nlls = [pm_df.loc[k, "mean_nll"] for k in keys]
    rpss = [pm_df.loc[k, "discrete_rps"] for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)

    bars1 = ax.bar(x - w / 2, nlls, width=w, color=C_BLUE, alpha=0.9, label="Mean NLL (left)")
    bars2 = ax_r.bar(x + w / 2, rpss, width=w, color=C_ORANGE, alpha=0.88, label="Discrete RPS (right)")

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("Mean Negative Log-Likelihood (lower is better)", color=C_BLUE)
    ax_r.set_ylabel("Discrete RPS / CRPS (lower is better)", color=C_ORANGE)
    ax.set_ylim(min(nlls) - 0.015, max(nlls) + 0.018)
    ax_r.set_ylim(min(rpss) - 0.008, max(rpss) + 0.012)
    ax.set_title("A. Validation Mean NLL & Discrete RPS")

    for b, v in zip(bars1, nlls):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.4f}", ha="center", va="bottom", fontsize=6.9, color=C_BLUE, rotation=90)
    for b, v in zip(bars2, rpss):
        ax_r.text(b.get_x() + b.get_width() / 2, v + 0.0006, f"{v:.4f}", ha="center", va="bottom", fontsize=6.9, color=C_ORANGE, rotation=90)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: Zero-count calibration by historical intensity stratum
    ax2 = axes[1]
    bins_order = ["[0, 0.25)", "[0.25, 0.5)", "[0.5, 1.0)", "[1.0, 2.0)", "[2.0, +inf)"]
    xb = np.arange(len(bins_order))
    obs_z = zs_df[zs_df["model"] == "xgb_poisson"].set_index("intensity_bin").loc[bins_order, "actual_zero_rate"].values

    plot_z = [
        ("poisson_s1_m1", "Poisson GLM", C_GRAY, ":", "v"),
        ("nb2_glm_s1_m1", "NB2-GLM", C_SKY, "--", "^"),
        ("xgb_poisson", "XGB-Poisson", C_ORANGE, "-.", "s"),
        ("xgb_global_nb_oof", "XGB-Global NB (OOF)", C_GREEN, "-", "o"),
    ]
    ax2.plot(xb, obs_z * 100, color=C_DARK, linewidth=2.4, marker="D", markersize=6.0, label="Observed Zero Rate", zorder=5)
    for mk, ml, col, ls, mkr in plot_z:
        pz = zs_df[zs_df["model"] == mk].set_index("intensity_bin").loc[bins_order, "pred_zero_rate"].values
        ax2.plot(xb, pz * 100, color=col, linestyle=ls, marker=mkr, linewidth=1.7, markersize=5.0, label=ml)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bins_order, rotation=18, ha="right", fontsize=8.0)
    ax2.set_xlabel("Historical 52-Week Mean Intensity Stratum")
    ax2.set_ylabel("Zero-Count Probability (%)")
    ax2.set_title("B. Zero Calibration by Historical Intensity")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel C: 12-Quarter alpha_q Evolution (OOF vs In-sample vs NB2-GLM)
    ax3 = axes[2]
    xq = np.arange(len(adf))
    ax3.plot(xq, adf["alpha_oof_52w"], color=C_GREEN, marker="o", linewidth=2.1, label="XGB OOF (52w primary)")
    ax3.plot(xq, adf["alpha_oof_full"], color=C_BLUE, marker="^", linestyle="--", linewidth=1.6, label="XGB OOF (full mature)")
    ax3.plot(xq, adf["alpha_insample_52w"], color=C_ORANGE, marker="s", linestyle="-.", linewidth=1.7, label="XGB In-sample (matched 52w)")
    ax3.plot(xq, adf["alpha_insample_full"], color=C_PURPLE, marker="d", linestyle=":", linewidth=1.7, label="XGB In-sample (full train)")
    ax3.plot(xq, qdf["alpha_newton"], color=C_GRAY, marker="x", linestyle="--", linewidth=1.4, label="NB2-GLM (S1+M1)")

    ax3.fill_between(
        xq,
        adf["alpha_insample_52w"],
        adf["alpha_oof_52w"],
        color=C_ORANGE,
        alpha=0.14,
        label="In-sample overfitting gap",
    )
    ax3.set_xticks(xq)
    ax3.set_xticklabels(adf["quarter"], rotation=45, ha="right", fontsize=7.6)
    ax3.set_ylabel("Estimated Dispersion Parameter $\\hat{\\alpha}_q$")
    ax3.set_title("C. Quarterly $\\hat{\\alpha}_q$: OOF vs. In-Sample Underestimation")
    ax3.legend(loc="best", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.suptitle("Probabilistic Forecast Accuracy, Zero Calibration, and OOF Dispersion Estimation (2017–2019)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(O / "fig2_prob_metrics_and_oof_alpha.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    pit_df = pd.read_csv(O / "pit_histograms.csv")
    pm_df = pd.read_csv(O / "probabilistic_metrics.csv").set_index("model")

    fig = plt.figure(figsize=(14.5, 8.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.28)

    # Top row: 4 PIT histograms
    pit_models = [
        ("poisson_s1_m1", "Poisson + S1 + M1", C_GRAY),
        ("nb2_glm_s1_m1", "NB2-GLM (S1+M1)", C_SKY),
        ("xgb_poisson", "XGB-Poisson (S1+M1)", C_ORANGE),
        ("xgb_global_nb_oof", "XGB-Global NB (OOF 52w)", C_GREEN),
    ]
    ymax_pit = max(1.55, float(pit_df[pit_df["model"].isin([m[0] for m in pit_models])]["density"].max()) * 1.15)
    for i, (mkey, mtitle, col) in enumerate(pit_models):
        ax = fig.add_subplot(gs[0, i])
        sub = pit_df[pit_df["model"] == mkey].sort_values("bin_index")
        centers = 0.5 * (sub["bin_left"].values + sub["bin_right"].values)
        ax.bar(centers, sub["density"].values, width=0.046, color=col, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.axhline(1.0, color=C_DARK, linestyle="--", linewidth=1.3, label="Ideal Uniform(0,1)")
        ks = float(sub["ks_stat"].iloc[0])
        pmean = float(sub["pit_mean"].iloc[0])
        pvar = float(sub["pit_var"].iloc[0])
        ax.text(
            0.50,
            ymax_pit * 0.96,
            f"KS = {ks:.4f}\nMean = {pmean:.4f}\nVar = {pvar:.4f} (ideal 0.0833)",
            ha="center",
            va="top",
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, ymax_pit)
        ax.set_xlabel("Randomized PIT ($U_i$)")
        if i == 0:
            ax.set_ylabel("Density (20 bins)")
        ax.set_title(mtitle)

    # Bottom left: Empirical vs Nominal Coverage (50%, 80%, 90%, 95%)
    ax_cov = fig.add_subplot(gs[1, 0:2])
    nominals = np.array([50, 80, 90, 95], dtype=float)
    cov_models = [
        ("poisson_s1_m1", "Poisson + S1 + M1", C_GRAY, ":", "v"),
        ("nb2_glm_s1_m1", "NB2-GLM (S1+M1)", C_SKY, "--", "^"),
        ("xgb_poisson", "XGB-Poisson (S1+M1)", C_ORANGE, "-.", "s"),
        ("xgb_global_nb_insample", "XGB-Global NB (In-sample)", C_PURPLE, "--", "d"),
        ("xgb_global_nb_oof", "XGB-Global NB (OOF 52w)", C_GREEN, "-", "o"),
    ]
    ax_cov.plot([48, 97], [48, 97], color=C_DARK, linestyle="--", linewidth=1.2, label="Nominal = Empirical")
    for mk, ml, col, ls, mkr in cov_models:
        vals = np.array([pm_df.loc[mk, f"cov{int(n)}"] * 100.0 for n in nominals])
        ax_cov.plot(nominals, vals, color=col, linestyle=ls, marker=mkr, linewidth=1.9, markersize=6.0, label=ml)
    ax_cov.set_xticks(nominals)
    ax_cov.set_xticklabels([f"{int(n)}%" for n in nominals])
    ax_cov.set_xlabel("Nominal Central Prediction Interval Level")
    ax_cov.set_ylabel("Empirical Coverage (%)")
    ax_cov.set_title("Empirical vs. Nominal Coverage (50%–95%)")
    ax_cov.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    # Bottom right: 90% Coverage vs Mean Width (Sharpness)
    ax_sh = fig.add_subplot(gs[1, 2:4])
    sh_models = [
        ("poisson_s1_m1", "Poisson GLM", C_GRAY, "v", (2.695, 95.15), "left"),
        ("nb2_glm_s1_m1", "NB2-GLM", C_SKY, "^", (2.955, 95.55), "center"),
        ("mlp_pois_s1_m1_2stage", "MLP-Pois (2-Stage)", C_YELLOW, "P", (2.515, 94.30), "left"),
        ("xgb_poisson", "XGB-Poisson", C_ORANGE, "s", (2.590, 97.10), "center"),
        ("xgb_global_nb_insample", "XGB-NB (In-sample)", C_PURPLE, "d", (2.865, 97.15), "right"),
        ("xgb_global_nb_oof", "XGB-NB (OOF 52w)", C_GREEN, "o", (3.045, 97.95), "right"),
    ]
    for mk, ml, col, mkr, (tx, ty), ha in sh_models:
        w90 = float(pm_df.loc[mk, "width90"])
        c90 = float(pm_df.loc[mk, "cov90"]) * 100.0
        ax_sh.scatter(w90, c90, color=col, marker=mkr, s=100, edgecolor=C_DARK, linewidth=0.7, zorder=4, label=ml)
        ax_sh.annotate(
            ml,
            (w90, c90),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=7.9,
            color=C_DARK,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8, shrinkA=2, shrinkB=5),
        )
    ax_sh.axhline(90.0, color=C_DARK, linestyle="--", linewidth=1.2, label="90% Nominal Target")
    ax_sh.set_xlabel("90% Interval Mean Width (Counts, sharper $\\leftarrow$)")
    ax_sh.set_ylabel("90% Empirical Coverage (%)")
    ax_sh.set_title("Calibration–Sharpness Trade-off (90% Interval)")
    ax_sh.set_xlim(2.50, 3.06)
    ax_sh.set_ylim(89.3, 98.7)
    ax_sh.legend(loc="lower center", bbox_to_anchor=(0.5, 0.11), frameon=True, framealpha=0.94, fontsize=7.5, ncol=2)

    fig.suptitle("Randomized PIT Calibration & Central Prediction Interval Coverage (N = 94,671)", y=0.99)
    fig.savefig(O / "fig3_pit_and_coverage_p10a.png", bbox_inches="tight")
    plt.close(fig)


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated fig1_nb_solver_convergence.png, fig2_prob_metrics_and_oof_alpha.png, fig3_pit_and_coverage_p10a.png.", flush=True)


if __name__ == "__main__":
    main()
