"""Phase 11B Publication-Grade Figures (300 DPI, 5 figures).

Generates:
  - figures/fig1_quadrature_convergence.png
  - figures/fig2_effective_alpha_and_b0_b6.png
  - figures/fig3_quarterly_regime_and_outliers.png
  - figures/fig4_synthetic_phase_diagram.png
  - figures/fig5_eb_median_and_f4_check.png
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from common_p11b import CACHE_DIR, FIG_DIR, O
from quadrature_p11b import alpha_eff_moment_matching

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
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)


def fig1_quadrature_convergence():
    df = pd.read_csv(O / "quadrature_benchmark.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)

    styles = {
        "gauss_jacobi_scipy": ("Gauss-Jacobi (SciPy)", "#1f77b4", "o", "-"),
        "gauss_jacobi_gw": ("Gauss-Jacobi (Golub-Welsch)", "#2ca02c", "s", "--"),
        "gauss_legendre_global": ("Gauss-Legendre (Global [0,1])", "#d62728", "^", "-"),
        "gauss_legendre_local_6s": ("Gauss-Legendre (Local +/-6s)", "#ff7f0e", "D", "-."),
    }

    for key, (label, color, marker, ls) in styles.items():
        sub = df[df["method"] == key].sort_values("order")
        ax1.plot(sub["order"], sub["max_abs_ll_err"], label=label, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=6)

    mm = df[df["method"] == "moment_matching_b5"].iloc[0]
    ax1.axhline(mm["max_abs_ll_err"], color="#9467bd", linestyle=":", linewidth=1.5, label=f"Moment Matching max ({mm['max_abs_ll_err']:.2f})")
    ax1.axhline(mm["median_abs_ll_err"], color="#8c564b", linestyle=":", linewidth=1.3, label=f"Moment Matching med ({mm['median_abs_ll_err']:.1e})")

    ax1.set_yscale("log")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([16, 32, 64, 128])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_ylim(1e-14, 30.0)
    ax1.set_xlabel("Quadrature Order (n)")
    ax1.set_ylabel("Max Absolute Log-Likelihood Error (nats)")
    ax1.set_title("(A) Quadrature Error Convergence (144 Regimes)")
    ax1.legend(loc="center right", frameon=True, framealpha=0.92)

    # Panel B: Error vs 10k-sample Runtime Pareto Frontier
    for key, (label, color, marker, ls) in styles.items():
        sub = df[df["method"] == key].sort_values("order")
        ax2.plot(sub["batch_10k_ms"], sub["max_abs_ll_err"], label=label, color=color, marker=marker, linestyle=ls, linewidth=1.6, markersize=6)
        for _, r in sub.iterrows():
            if int(r["order"]) in (16, 32, 128) and key in ("gauss_jacobi_scipy", "gauss_legendre_global"):
                if key == "gauss_jacobi_scipy":
                    ofs = (5, 3) if int(r["order"]) == 16 else ((6, -10) if int(r["order"]) == 128 else (0, 0))
                    if int(r["order"]) == 32:
                        continue  # Covered by highlighted B6 callout below
                else:
                    ofs = (-26, -4) if int(r["order"]) == 16 else (4, -11)
                ax2.annotate(f"n={int(r['order'])}", (r["batch_10k_ms"], r["max_abs_ll_err"]),
                             xytext=ofs, textcoords="offset points", fontsize=7.5, color=color)

    # Highlight selected B6 operating point (Gauss-Jacobi n=32)
    sel = df[(df["method"] == "gauss_jacobi_scipy") & (df["order"] == 32)].iloc[0]
    ax2.scatter([sel["batch_10k_ms"]], [sel["max_abs_ll_err"]], s=160, facecolors="none", edgecolors="#1f77b4", linewidths=2.0, zorder=6)
    ax2.annotate("Selected B6 (n=32)\n32 ms, err=5.2e-13", (sel["batch_10k_ms"], sel["max_abs_ll_err"]),
                 xytext=(24, 34), textcoords="offset points", fontsize=8.0, fontweight="bold", color="#1f77b4",
                 arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.1))

    ax2.scatter([mm["batch_10k_ms"]], [mm["max_abs_ll_err"]], color="#9467bd", marker="*", s=110, zorder=6, label="Moment Matching (B5)")
    adapt = df[df["method"] == "adaptive_quad_ref"].iloc[0]
    ax2.axvline(adapt["batch_10k_ms"], color="#555555", linestyle="--", linewidth=1.2, label=f"Adaptive Quad ref (~{adapt['batch_10k_ms']/1000:.0f}s)")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1.2, 2.2e5)
    ax2.set_ylim(1e-14, 30.0)
    ax2.set_xlabel("Runtime per 10,000 Evaluations (ms, log scale)")
    ax2.set_ylabel("Max Absolute Log-Likelihood Error (nats)")
    ax2.set_title("(B) Accuracy vs. Compute Trade-off")
    ax2.legend(loc="center right", bbox_to_anchor=(0.94, 0.45), frameon=True, framealpha=0.94, fontsize=7.6)

    fig.savefig(FIG_DIR / "fig1_quadrature_convergence.png", dpi=300)
    plt.close(fig)


def fig2_effective_alpha_and_b0_b6():
    sc = pd.read_csv(O / "probabilistic_metrics_p11b.csv").set_index("model")
    rho_tab = json.loads((CACHE_DIR / "rho_selected_quarters.json").read_text(encoding="utf-8"))
    mean_rho = float(np.mean([v["rho_mle_lag1"] for v in rho_tab.values()]))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)

    # Panel A: Effective alpha_eff(p, rho)
    ax = axes[0]
    p_grid = np.linspace(0.15, 1.0, 200)
    a0 = 0.190
    for rho, lbl, col, ls in [
        (0.005, r"$\rho = 0.005$ (day$\times$city)", "#2ca02c", "--"),
        (0.020, r"$\rho = 0.020$", "#ff7f0e", "-."),
        (mean_rho, rf"$\hat{{\rho}}_q = {mean_rho:.3f}$ (Austin CBG-wk)", "#1f77b4", "-"),
        (0.150, r"$\rho = 0.150$ (strong batch)", "#d62728", ":"),
    ]:
        ax.plot(p_grid, alpha_eff_moment_matching(a0, p_grid, rho), label=lbl, color=col, linestyle=ls, linewidth=2.0)
    ax.axhline(a0, color="black", linestyle="-", linewidth=0.9, alpha=0.6, label=rf"Base $\alpha_0 = {a0:.3f}$")
    ax.axvline(0.80, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(0.815, 0.45, "Lag 1\n(p~0.80)", fontsize=7.8, color="#333333", transform=ax.get_xaxis_transform())
    ax.set_xlabel("Reporting Completeness p")
    ax.set_ylabel(r"Effective Dispersion $\alpha_{\mathrm{eff}}(p, \rho)$")
    ax.set_title(r"(A) Moment-Matching Penalty $\alpha_{\mathrm{eff}}(p, \rho)$")
    ax.set_ylim(0.1, 1.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel B & C: B0-B6 progression (NLL, RPS, Mean Bias)
    order = ["B0_Global", "B0_NB2", "B1", "B2", "B3", "B4", "B5", "B6"]
    labels = ["B0\n(P10B)", "B0\n(NB2)", "B1\n(p=1)", "B2\n(y/p)", "B3\n(Pois)", "B4\n(NB2)", "B5\n(MM)", "B6\n(Quad)"]
    colors = ["#4c72b0", "#64b5cd", "#c44e52", "#dd8452", "#8172b3", "#55a868", "#2b8cbe", "#08519c"]
    x = np.arange(len(order))

    # Panel B: Mean NLL & Discrete RPS (dual axis or focused NLL)
    ax = axes[1]
    nll_vals = [sc.loc[m, "mean_nll"] for m in order]
    bars = ax.bar(x, nll_vals, color=colors, edgecolor="black", linewidth=0.5, width=0.68)
    ax.axhline(sc.loc["B0_Global", "mean_nll"], color="#4c72b0", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.axhline(sc.loc["B0_NB2", "mean_nll"], color="#64b5cd", linestyle=":", linewidth=1.1, alpha=0.8)
    y_min = min(nll_vals) - 0.0025
    y_max = max(nll_vals) + 0.0040
    ax.set_ylim(y_min, y_max)
    for bar, v in zip(bars, nll_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0004, f"{v:.4f}", ha="center", va="bottom", fontsize=7.2, rotation=45)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Mean NLL (lower is better)")
    ax.set_title("(B) XGBoost B0-B6: Mean NLL")

    # Panel C: Mean Bias (shows y=0 reference line clearly)
    ax = axes[2]
    bias_vals = [sc.loc[m, "mean_bias"] for m in order]
    bars = ax.bar(x, bias_vals, color=colors, edgecolor="black", linewidth=0.5, width=0.68)
    ax.axhline(0.0, color="black", linewidth=1.0)
    for bar, v in zip(bars, bias_vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.0005 if v >= 0 else -0.0005
        ax.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.4f}", ha="center", va=va, fontsize=7.1, rotation=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Mean Bias (Pred - Actual)")
    ax.set_title("(C) XGBoost B0-B6: Mean Bias")
    ax.set_ylim(min(min(bias_vals) - 0.0028, -0.0185), max(max(bias_vals) + 0.0020, 0.0020))

    fig.savefig(FIG_DIR / "fig2_effective_alpha_and_b0_b6.png", dpi=300)
    plt.close(fig)


def fig3_quarterly_regime_and_outliers():
    sens = pd.read_csv(O / "regime_and_outlier_sensitivity.csv")
    qdf = sens[sens["slice_type"] == "quarter"].copy()
    quarters = sorted(qdf["slice_name"].unique())
    qx = np.arange(len(quarters))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

    series_cfg = [
        ("B0_Global", "B0_Global (Mature Pois)", "#4c72b0", "o", "--"),
        ("B0_NB2", "B0_NB2 (Mature NB2)", "#64b5cd", "s", ":"),
        ("B1", "B1 (Immature p=1)", "#c44e52", "^", "-."),
        ("B4", "B4 (NB2 Thinning)", "#55a868", "D", "-"),
        ("B5", "B5 (Beta-Binomial MM)", "#2b8cbe", "v", "-"),
        ("B6", "B6 (Beta-NB2 Quad)", "#08519c", "*", "-"),
    ]

    # Shade 2018Q4-2019Q4 regime shift
    shift_start = quarters.index("2018Q4") - 0.4
    for ax in (ax1, ax2):
        ax.axvspan(shift_start, len(quarters) - 0.6, color="#ffd92f", alpha=0.14, label="2018Q4-2019Q4 shift")

    # Panel A: Quarterly Mean Bias
    for m, lbl, col, mk, ls in series_cfg:
        sub = qdf[qdf["model"] == m].set_index("slice_name").loc[quarters]
        ax1.plot(qx, sub["mean_bias"], label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=5)
    ax1.axhline(0.0, color="black", linewidth=0.9)
    ax1.set_xticks(qx)
    ax1.set_xticklabels(quarters, rotation=40, ha="right", fontsize=8.0)
    ax1.set_ylabel("Quarterly Mean Bias (Pred - Actual)")
    ax1.set_title("(A) 12-Quarter Mean Bias Trajectory")

    # Panel B: Quarterly Delta NLL vs B0_Global
    ref_nll = qdf[qdf["model"] == "B0_Global"].set_index("slice_name").loc[quarters, "mean_nll"].values
    for m, lbl, col, mk, ls in series_cfg[1:]:
        sub = qdf[qdf["model"] == m].set_index("slice_name").loc[quarters]
        ax2.plot(qx, sub["mean_nll"].values - ref_nll, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=5)
    ax2.axhline(0.0, color="black", linewidth=0.9)
    ax2.set_xticks(qx)
    ax2.set_xticklabels(quarters, rotation=40, ha="right", fontsize=8.0)
    ax2.set_ylabel(r"$\Delta$Mean NLL vs. B0_Global (< 0 improves)")
    ax2.set_title(r"(B) 12-Quarter $\Delta$NLL Relative to B0_Global")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=True, framealpha=0.95, fontsize=8.2)

    fig.savefig(FIG_DIR / "fig3_quarterly_regime_and_outliers.png", dpi=300)
    plt.close(fig)


def fig4_synthetic_phase_diagram():
    df = pd.read_csv(O / "synthetic_regime_sweep.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)

    def _heatmap(ax, piv, title, xlabel, ylabel, vlim=None):
        data = piv.values
        if vlim is None:
            vlim = max(abs(np.nanmin(data)), abs(np.nanmax(data)), 1e-4)
        norm = TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
        im = ax.imshow(data, cmap="RdBu_r", norm=norm, aspect="auto", origin="lower")
        ax.set_xticks(np.arange(piv.shape[1]))
        ax.set_xticklabels([f"{c:g}" for c in piv.columns])
        ax.set_yticks(np.arange(piv.shape[0]))
        ax.set_yticklabels([f"{r:g}" for r in piv.index])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(False)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                txt_col = "white" if abs(val) > 0.55 * vlim else "black"
                ax.text(j, i, f"{val:+.4f}", ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel A: Unbiased p_hat (eps_p=0), rho=0.05 -> dNLL(B5 - B0) over (p, drift)
    sA = df[(df["p_hat_bias"] == 0.0) & (df["rho_true"] == 0.05)]
    pivA = sA.pivot(index="drift_delta", columns="p_true", values="dNLL_B5_minus_B0")
    _heatmap(axes[0], pivA, r"(A) $\Delta$NLL(B5 - B0): $\rho=0.05, \epsilon_p=0$", "Reporting Completeness p", r"Distribution Drift $\delta$", vlim=0.10)

    # Panel B: Biased p_hat (eps_p=+0.05), rho=0.05 -> dNLL(B5 - B0) over (p, drift)
    sB = df[(df["p_hat_bias"] == 0.05) & (df["rho_true"] == 0.05)]
    pivB = sB.pivot(index="drift_delta", columns="p_true", values="dNLL_B5_minus_B0")
    _heatmap(axes[1], pivB, r"(B) $\Delta$NLL(B5 - B0): $\rho=0.05, \epsilon_p=+0.05$", "Reporting Completeness p", r"Distribution Drift $\delta$", vlim=0.10)

    # Panel C: B5 vs B4 across (p, rho) at drift=0.0 (stationary variance protection) & averaged over drift
    sC = df[df["p_hat_bias"] == 0.0].groupby(["rho_true", "p_true"], as_index=False)["dNLL_B5_minus_B4"].mean()
    pivC = sC.pivot(index="rho_true", columns="p_true", values="dNLL_B5_minus_B4")
    _heatmap(axes[2], pivC, r"(C) Mean $\Delta$NLL(B5 - B4) across $\delta$", "Reporting Completeness p", r"Batch Correlation $\rho$")

    fig.savefig(FIG_DIR / "fig4_synthetic_phase_diagram.png", dpi=300)
    plt.close(fig)


def fig5_eb_median_and_f4_check():
    eb = pd.read_csv(O / "eb_median_supplement.csv")
    audit = json.loads((O / "phase11a_audit_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    # Panel A: RMSE vs MAE Decision-Theory Trade-off (all rows)
    eb_all = eb[eb["stratum"] == "all"].set_index("method")
    methods = ["N0", "N1", "N2", "N3", "N4", "N2_med", "N3_med", "N4_med"]
    colors = {
        "N0": "#7f7f7f",
        "N1": "#ff7f0e",
        "N2": "#1f77b4",
        "N3": "#08519c",
        "N4": "#6baed6",
        "N2_med": "#2ca02c",
        "N3_med": "#006d2c",
        "N4_med": "#74c476",
    }
    markers = {m: ("s" if m.endswith("_med") else ("o" if m in ("N2", "N3", "N4") else "^")) for m in methods}
    offsets = {
        "N0": (-24, 6),
        "N1": (6, -12),
        "N2": (-28, 7),
        "N3": (7, 6),
        "N4": (6, -4),
        "N2_med": (-34, -13),
        "N3_med": (7, -11),
        "N4_med": (6, 6),
    }

    for m in methods:
        r = eb_all.loc[m]
        ax1.scatter(r["rmse"], r["mae"], color=colors[m], marker=markers[m], s=85, edgecolor="black", linewidth=0.6, zorder=5)
        ax1.annotate(m, (r["rmse"], r["mae"]), xytext=offsets[m], textcoords="offset points", fontsize=8.2, fontweight="bold", color=colors[m])

    # Draw Pareto frontier connecting N3 -> N3_med
    ax1.plot([eb_all.loc["N3", "rmse"], eb_all.loc["N3_med", "rmse"]],
             [eb_all.loc["N3", "mae"], eb_all.loc["N3_med", "mae"]],
             color="#333333", linestyle="--", linewidth=1.2, alpha=0.7, label="Mean vs. Median Pareto Trade-off")
    ax1.set_xlabel("Lag-1 Recovery RMSE (Squared-Error Loss)")
    ax1.set_ylabel("Lag-1 Recovery MAE (Absolute-Error Loss)")
    ax1.set_title("(A) EB Posterior Mean vs. Median (Phase 11A Lag 1)")
    ax1.set_xlim(0.692, 0.808)
    ax1.set_ylim(0.195, 0.312)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Oracle vs F0/F4 RMSE Sensitivity to the Single ACL 2019-09-30 Extreme Week
    slices = audit["oracle_audit"]["rmse_slices"]
    mods = ["F0", "F1", "F2", "F3", "F4", "Oracle"]
    full_v = [slices["full_94671"][m] for m in mods]
    drop_v = [slices["drop_week_2019_09_30"][m] for m in mods]
    x = np.arange(len(mods))
    w = 0.36
    b1 = ax2.bar(x - w / 2, full_v, width=w, label="Full 157 Weeks (94,671 rows)", color="#4c72b0", edgecolor="black", linewidth=0.5)
    b2 = ax2.bar(x + w / 2, drop_v, width=w, label="Drop 2019-09-30 ACL Week (156 wks)", color="#55a868", edgecolor="black", linewidth=0.5)
    for bar, v in zip(b1, full_v):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    for bar, v in zip(b2, drop_v):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(mods)
    ax2.set_ylim(1.18, 1.48)
    ax2.set_ylabel("Next-Week Forecast RMSE")
    ax2.set_title("(B) Phase 11A Oracle Anomaly & F4 Check")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.0)

    fig.savefig(FIG_DIR / "fig5_eb_median_and_f4_check.png", dpi=300)
    plt.close(fig)


def main():
    fig1_quadrature_convergence()
    fig2_effective_alpha_and_b0_b6()
    fig3_quarterly_regime_and_outliers()
    fig4_synthetic_phase_diagram()
    fig5_eb_median_and_f4_check()
    print("All 5 figures generated in", FIG_DIR)


if __name__ == "__main__":
    main()
