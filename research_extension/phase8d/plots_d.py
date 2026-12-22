"""Phase 8D: Publication-quality figures for Loss vs Early Stopping mismatch analysis."""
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
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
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

ARM_ORDER = [
    "arm_a_mse_mae",
    "arm_b_mse_mse",
    "arm_c_mse_dev",
    "arm_d_pois_mae",
    "arm_e_pois_pois",
    "arm_f_l1_mae",
]
SHORT_LABELS = {
    "arm_a_mse_mae": "Arm A\n(MSE+MAE)",
    "arm_b_mse_mse": "Arm B\n(MSE+MSE)",
    "arm_c_mse_dev": "Arm C\n(MSE+Dev)",
    "arm_d_pois_mae": "Arm D\n(Pois+MAE)",
    "arm_e_pois_pois": "Arm E\n(Pois+Pois)",
    "arm_f_l1_mae": "Arm F\n(L1+MAE)",
    "xgboost": "XGBoost\n(Ref)",
}
INLINE_LABELS = {
    "arm_a_mse_mae": "Arm A (MSE+MAE)",
    "arm_b_mse_mse": "Arm B (MSE+MSE)",
    "arm_c_mse_dev": "Arm C (MSE+Dev)",
    "arm_d_pois_mae": "Arm D (Pois+MAE)",
    "arm_e_pois_pois": "Arm E (Pois+Pois)",
    "arm_f_l1_mae": "Arm F (L1+MAE)",
    "xgboost": "XGBoost (Ref)",
}
COLORS = {
    "arm_a_mse_mae": "#D55E00",    # vermilion (mismatched MSE baseline)
    "arm_b_mse_mse": "#0072B2",    # strong blue (aligned MSE)
    "arm_c_mse_dev": "#56B4E9",    # sky blue (MSE + Deviance)
    "arm_d_pois_mae": "#E69F00",   # amber (mismatched Poisson)
    "arm_e_pois_pois": "#009E73",  # bluish green (aligned Poisson)
    "arm_f_l1_mae": "#CC79A7",     # reddish purple (L1 median ref)
    "xgboost": "#333333",          # charcoal reference
}


def compute_model_cis_13w(ws: pd.DataFrame):
    """Compute per-model 13-week moving-block Bootstrap 95% CIs reusing Phase 8A indices.npz."""
    idx13 = np.load(RE / "phase8a" / "indices.npz")["13"].astype(np.int64)
    out = {}
    for m, g in ws.groupby("model"):
        g = g.sort_values("week_start").reset_index(drop=True)
        pt = p8a_score.metrics(g)
        bt = p8a_score.metrics(g, idx=idx13)
        pt["calibration_ratio"] = float(g["total"].sum() / g["sum_pred"].sum())
        bt["calibration_ratio"] = g["total"].to_numpy()[idx13].sum(-1) / g["sum_pred"].to_numpy()[idx13].sum(-1)
        out[m] = {}
        for k in ["mae", "rmse", "deviance", "bias", "calibration_ratio", "hit10"]:
            lo, hi = np.quantile(bt[k], [0.025, 0.975])
            out[m][k] = (float(pt[k]), float(lo), float(hi))
    return out


def plot_fig1_epoch_tradeoff():
    """Fig 1: Epoch-by-epoch evolution of Val MAE, MSE, Poisson Deviance, and Mean Bias across 12 quarters."""
    traj = pd.read_csv(O / "epoch_trajectories.csv")
    manifest = pd.read_csv(O / "training_manifest.csv")

    # Three distinct training trajectories: MSE (Arm B), Poisson NLL (Arm E), L1 (Arm F)
    loss_reps = [
        ("arm_b_mse_mse", "MSE Training (Arms A/B/C)", "#0072B2", "o", "-"),
        ("arm_e_pois_pois", "Poisson NLL Training (Arms D/E)", "#009E73", "s", "-"),
        ("arm_f_l1_mae", "L1 (MAE) Training (Arm F)", "#CC79A7", "^", "--"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), sharex=True)
    panels = [
        (axes[0, 0], "val_mae", "(a) Internal Validation MAE", "Validation MAE"),
        (axes[0, 1], "val_mse", "(b) Internal Validation MSE", "Validation MSE"),
        (axes[1, 0], "val_poisson_deviance", "(c) Internal Validation Poisson Deviance", "Validation Poisson Deviance"),
        (axes[1, 1], "val_mean_bias", "(d) Internal Validation Mean Bias (Pred - Actual)", "Mean Bias (Pred - Actual)"),
    ]

    epochs = np.arange(1, 9)
    for ax, col, title, ylabel in panels:
        for rep_model, label, color, marker, ls in loss_reps:
            sub = traj[traj.model == rep_model]
            grp = sub.groupby("epoch")[col]
            mean_v = grp.mean().reindex(epochs).to_numpy()
            q25 = grp.quantile(0.25).reindex(epochs).to_numpy()
            q75 = grp.quantile(0.75).reindex(epochs).to_numpy()
            ax.plot(epochs, mean_v, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=6, label=label)
            ax.fill_between(epochs, q25, q75, color=color, alpha=0.14)

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(epochs)

    # Mark mean selected best_epoch for MSE arms (Arm A vs Arm B) and Poisson arms (Arm D vs Arm E)
    be_a = manifest[manifest.model == "arm_a_mse_mae"].best_epoch.mean()
    be_b = manifest[manifest.model == "arm_b_mse_mse"].best_epoch.mean()
    be_d = manifest[manifest.model == "arm_d_pois_mae"].best_epoch.mean()
    be_e = manifest[manifest.model == "arm_e_pois_pois"].best_epoch.mean()

    for ax in [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]:
        ax.axvline(be_a, color=COLORS["arm_a_mse_mae"], linestyle=":", linewidth=1.8, alpha=0.9)
        ax.axvline(be_b, color=COLORS["arm_b_mse_mse"], linestyle="-.", linewidth=1.6, alpha=0.85)

    # Specific annotations
    axes[0, 0].annotate(
        f"Arm A (MSE+MAE)\navg best ep = {be_a:.2f}",
        xy=(be_a, traj[(traj.model == "arm_b_mse_mse") & (traj.epoch == 1)]["val_mae"].mean()),
        xytext=(be_a + 0.9, traj[(traj.model == "arm_b_mse_mse") & (traj.epoch == 1)]["val_mae"].mean() - 0.025),
        fontsize=8.8,
        color=COLORS["arm_a_mse_mae"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["arm_a_mse_mae"], lw=1.2),
    )
    axes[0, 1].annotate(
        f"Arm B (MSE+MSE)\navg best ep = {be_b:.2f}",
        xy=(be_b, traj[(traj.model == "arm_b_mse_mse") & (traj.epoch == round(be_b))]["val_mse"].mean()),
        xytext=(be_b - 3.0, traj[(traj.model == "arm_b_mse_mse") & (traj.epoch == 1)]["val_mse"].mean() + 0.005),
        fontsize=8.8,
        color=COLORS["arm_b_mse_mse"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["arm_b_mse_mse"], lw=1.2),
    )
    axes[1, 1].axhline(0.0, color="#222222", linestyle="--", linewidth=1.3, alpha=0.8, label="Unbiased (Bias = 0)")
    axes[1, 1].annotate(
        f"MAE ES traps MSE\nat early underprediction\n(avg ep {be_a:.2f})",
        xy=(be_a, traj[(traj.model == "arm_b_mse_mse") & (traj.epoch == 1)]["val_mean_bias"].mean()),
        xytext=(be_a + 1.0, -0.25),
        fontsize=8.8,
        color=COLORS["arm_a_mse_mae"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["arm_a_mse_mae"], lw=1.2),
    )
    axes[1, 1].annotate(
        f"Pois ES avg ep:\nArm D={be_d:.2f}, Arm E={be_e:.2f}",
        xy=(be_e, traj[(traj.model == "arm_e_pois_pois") & (traj.epoch == round(be_e))]["val_mean_bias"].mean()),
        xytext=(3.6, -0.155),
        fontsize=8.5,
        color=COLORS["arm_e_pois_pois"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["arm_e_pois_pois"], lw=1.1),
    )

    axes[1, 0].set_xlabel("Training Epoch (12-Quarter Mean & IQR Shading)")
    axes[1, 1].set_xlabel("Training Epoch (12-Quarter Mean & IQR Shading)")

    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        "Epoch-by-Epoch Trade-Off Between Validation MAE, Proper Scoring Losses, and Mean Bias",
        fontsize=13,
        fontweight="bold",
        y=1.035,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(O / "fig1_epoch_bias_tradeoff.png")
    plt.close(fig)


def plot_fig2_factorial_metrics():
    """Fig 2: 6-Arm Factorial Comparison of Bias, Calibration (a, b), MAE, RMSE, Deviance, and Hit@10% with 95% CIs."""
    mm = pd.read_csv(O / "model_metrics.csv").set_index("model")
    cal = pd.read_csv(O / "calibration_metrics.csv").set_index("model")
    ws = pd.read_csv(O / "weekly_statistics.csv")
    cis = compute_model_cis_13w(ws)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    x = np.arange(len(ARM_ORDER))
    bar_colors = [COLORS[m] for m in ARM_ORDER]
    xlabels = [SHORT_LABELS[m] for m in ARM_ORDER]

    def draw_metric_panel(ax, key, title, ylabel, ref_zero=False, fmt="{:.4f}", y_pad=0.18, leg_loc="best", ylim=None):
        pts = [cis[m][key][0] for m in ARM_ORDER]
        err_lo = [cis[m][key][0] - cis[m][key][1] for m in ARM_ORDER]
        err_hi = [cis[m][key][2] - cis[m][key][0] for m in ARM_ORDER]
        ax.bar(x, pts, color=bar_colors, alpha=0.88, width=0.62, edgecolor="#222222", linewidth=0.7)
        ax.errorbar(x, pts, yerr=[err_lo, err_hi], fmt="none", ecolor="#111111", elinewidth=1.35, capsize=3.5)
        xgb_val = cis["xgboost"][key][0]
        ax.axhline(xgb_val, color=COLORS["xgboost"], linestyle="--", linewidth=1.6, label=f"XGBoost ({fmt.format(xgb_val)})")
        if ref_zero:
            ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.2)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.4)
        ax.legend(loc=leg_loc, fontsize=8.3, frameon=True, framealpha=0.92)

        if ylim is not None:
            ymin, ymax = ylim
        else:
            vmin = min(pts[i] - err_lo[i] for i in range(len(pts)))
            vmax = max(pts[i] + err_hi[i] for i in range(len(pts)))
            vmin = min(vmin, xgb_val, 0.0 if ref_zero else vmin)
            vmax = max(vmax, xgb_val, 0.0 if ref_zero else vmax)
            span = max(vmax - vmin, 1e-4)
            ymin, ymax = vmin - y_pad * span, vmax + (y_pad + 0.12) * span
        ax.set_ylim(ymin, ymax)
        span = ymax - ymin
        for i, v in enumerate(pts):
            if v >= 0:
                y_txt = min(v + err_hi[i] + 0.025 * span, ymax - 0.04 * span)
                va = "bottom"
            else:
                y_txt = max(v - err_lo[i] - 0.025 * span, ymin + 0.04 * span)
                va = "top"
            ax.text(i, y_txt, fmt.format(v), ha="center", va=va, fontsize=8.0, fontweight="bold")

    # (a) Mean Bias
    draw_metric_panel(axes[0, 0], "bias", "(a) Mean Bias (Predicted - Actual)", "Mean Bias", ref_zero=True, fmt="{:+.4f}", leg_loc="lower left", ylim=(-0.47, 0.07))

    # (b) Calibration Regression (a, b) with 95% CIs
    ax_cal = axes[0, 1]
    w = 0.34
    a_pts = [cal.loc[m, "intercept"] for m in ARM_ORDER]
    a_lo = [cal.loc[m, "intercept"] - cal.loc[m, "intercept_lower"] for m in ARM_ORDER]
    a_hi = [cal.loc[m, "intercept_upper"] - cal.loc[m, "intercept"] for m in ARM_ORDER]
    b_pts = [cal.loc[m, "slope"] for m in ARM_ORDER]
    b_lo = [cal.loc[m, "slope"] - cal.loc[m, "slope_lower"] for m in ARM_ORDER]
    b_hi = [cal.loc[m, "slope_upper"] - cal.loc[m, "slope"] for m in ARM_ORDER]

    ax_cal.errorbar(x - w / 2, a_pts, yerr=[a_lo, a_hi], fmt="o", color="#D55E00", capsize=3.5, markersize=6, label="Intercept a (ideal = 0)")
    ax_cal.errorbar(x + w / 2, b_pts, yerr=[b_lo, b_hi], fmt="s", color="#0072B2", capsize=3.5, markersize=6, label="Slope b (ideal = 1)")
    ax_cal.axhline(0.0, color="#D55E00", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_cal.axhline(1.0, color="#0072B2", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_cal.axhline(cal.loc["xgboost", "intercept"], color="#D55E00", linestyle="--", linewidth=1.0, alpha=0.45)
    ax_cal.axhline(cal.loc["xgboost", "slope"], color="#0072B2", linestyle="--", linewidth=1.0, alpha=0.45)
    ax_cal.set_title("(b) Poisson Calibration Regression (a, b)")
    ax_cal.set_ylabel("IRLS Estimate (13-Week 95% CI)")
    ax_cal.set_xticks(x)
    ax_cal.set_xticklabels(xlabels, fontsize=8.4)
    ax_cal.set_ylim(-0.08, 1.16)
    ax_cal.legend(loc="center", bbox_to_anchor=(0.45, 0.50), fontsize=8.2, frameon=True, framealpha=0.92)

    # (c) MAE
    draw_metric_panel(axes[0, 2], "mae", "(c) Validation MAE", "MAE", fmt="{:.4f}", leg_loc="lower left", ylim=(0.69, 0.875))

    # (d) RMSE (auto-scaled to cover full 13-week block CI)
    draw_metric_panel(axes[1, 0], "rmse", "(d) Validation RMSE", "RMSE", fmt="{:.4f}", leg_loc="lower left", ylim=(1.12, 1.92))

    # (e) Mean Poisson Deviance
    draw_metric_panel(axes[1, 1], "deviance", "(e) Mean Poisson Deviance", "Mean Poisson Deviance", fmt="{:.4f}", leg_loc="upper left", ylim=(1.05, 2.60))

    # (f) Hit Rate @ 10%
    draw_metric_panel(axes[1, 2], "hit10", "(f) Macro Hit Rate @ 10% Coverage", "Hit Rate @ 10%", fmt="{:.4f}", leg_loc="lower right", ylim=(0.352, 0.392))

    fig.suptitle(
        "Controlled 6-Arm Factorial Comparison: Validation Metrics & Calibration (2017–2019, 13-Week Block 95% CIs)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(O / "fig2_factorial_metrics_bias.png")
    plt.close(fig)


def plot_fig3_decomposition():
    """Fig 3: Zero vs Non-Zero MAE/Bias decomposition and Mean Bias across Historical 52-Week Intensity Bins."""
    dec = pd.read_csv(O / "error_decomposition.csv")
    models_plot = ARM_ORDER + ["xgboost"]
    x = np.arange(len(models_plot))
    xlabels = [SHORT_LABELS[m] for m in models_plot]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # Panel A: Zero vs Non-Zero MAE contribution (stacked bar)
    ax0 = axes[0]
    bin_df = dec[dec.dim == "binary"].set_index(["model", "group"])
    mae_z = [bin_df.loc[(m, "Y=0"), "mae_part"] for m in models_plot]
    mae_nz = [bin_df.loc[(m, "Y>0"), "mae_part"] for m in models_plot]
    ax0.bar(x, mae_z, width=0.58, color="#56B4E9", edgecolor="#222222", linewidth=0.7, label="Y = 0 (52.1% of rows)")
    ax0.bar(x, mae_nz, bottom=mae_z, width=0.58, color="#E69F00", edgecolor="#222222", linewidth=0.7, label="Y > 0 (47.9% of rows)")
    for i in range(len(models_plot)):
        tot = mae_z[i] + mae_nz[i]
        ax0.text(i, tot + 0.012, f"{tot:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax0.text(i, mae_z[i] / 2, f"{mae_z[i]:.3f}", ha="center", va="center", fontsize=7.5, color="#111111")
        ax0.text(i, mae_z[i] + mae_nz[i] / 2, f"{mae_nz[i]:.3f}", ha="center", va="center", fontsize=7.5, color="#111111")
    ax0.set_title("(a) Additive MAE Contribution (Y=0 vs Y>0)")
    ax0.set_ylabel("Contribution to Overall MAE")
    ax0.set_xticks(x)
    ax0.set_xticklabels(xlabels, fontsize=8.3)
    ax0.set_ylim(0, 0.94)
    ax0.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Panel B: Zero vs Non-Zero Bias contribution + Net Bias marker
    ax1 = axes[1]
    b_z = [bin_df.loc[(m, "Y=0"), "bias_part"] for m in models_plot]
    b_nz = [bin_df.loc[(m, "Y>0"), "bias_part"] for m in models_plot]
    net_b = [b_z[i] + b_nz[i] for i in range(len(models_plot))]
    ax1.bar(x, b_z, width=0.55, color="#009E73", alpha=0.82, edgecolor="#222222", linewidth=0.7, label="Y = 0 Bias Contribution (+)")
    ax1.bar(x, b_nz, width=0.55, color="#D55E00", alpha=0.82, edgecolor="#222222", linewidth=0.7, label="Y > 0 Bias Contribution (-)")
    ax1.plot(x, net_b, color="#111111", marker="D", markersize=6.5, linewidth=1.8, linestyle="-", label="Net Mean Bias (Sum)")
    ax1.axhline(0.0, color="#333333", linestyle="--", linewidth=1.2)
    for i, nb in enumerate(net_b):
        dy = 0.025 if nb >= -0.02 else -0.045
        ax1.text(i, nb + dy, f"{nb:+.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75))
    ax1.set_title("(b) Additive Bias Cancellation (Y=0 vs Y>0)")
    ax1.set_ylabel("Contribution to Overall Mean Bias")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.3)
    ax1.set_ylim(-0.62, 0.42)
    ax1.legend(loc="lower left", frameon=True, fontsize=8.2)

    # Panel C: Mean Bias by Historical 52-Week Intensity Bin
    ax2 = axes[2]
    int_order = ["[0, 0.25)", "[0.25, 0.5)", "[0.5, 1)", "[1, 2)", "[2, 4)", "[4, 8)", "[8, inf)"]
    int_df = dec[dec.dim == "intensity"].set_index(["model", "group"])
    ix = np.arange(len(int_order))
    line_specs = [
        ("arm_a_mse_mae", "o", "-"),
        ("arm_b_mse_mse", "s", "-"),
        ("arm_d_pois_mae", "^", "--"),
        ("arm_e_pois_pois", "D", "-"),
        ("arm_f_l1_mae", "v", ":"),
        ("xgboost", "P", "--"),
    ]
    for m, mk, ls in line_specs:
        vals = [int_df.loc[(m, g), "bias"] for g in int_order]
        ax2.plot(ix, vals, color=COLORS[m], marker=mk, linestyle=ls, linewidth=1.9, markersize=5.5, label=INLINE_LABELS[m])
    ax2.axhline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    ax2.set_title("(c) Group Mean Bias by Historical 52-Week Intensity")
    ax2.set_ylabel("Group Mean Bias (Predicted - Actual)")
    ax2.set_xlabel("As-Of 52-Week Rolling Mean Crime Count")
    ax2.set_xticks(ix)
    ax2.set_xticklabels(int_order, rotation=28, ha="right", fontsize=8.3)
    ax2.legend(loc="lower left", frameon=True, fontsize=7.8, ncol=1)

    fig.suptitle(
        "Zero vs. Non-Zero Error Decomposition & Bias Across Historical Crime Intensity Strata",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(O / "fig3_zero_nonzero_decomposition.png")
    plt.close(fig)


def main():
    plot_fig1_epoch_tradeoff()
    plot_fig2_factorial_metrics()
    plot_fig3_decomposition()
    print("Saved fig1_epoch_bias_tradeoff.png, fig2_factorial_metrics_bias.png, fig3_zero_nonzero_decomposition.png", flush=True)


if __name__ == "__main__":
    main()
