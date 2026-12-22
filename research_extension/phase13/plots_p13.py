"""Phase 13 Publication-Grade Figures (3 x 300 DPI) — run AFTER --unseal.

Generates into research_extension/phase13/figures/:
  1. fig1_cross_era_scorecard.png        : 2017-2019 Validation vs 2024+ Blind Test (R0-R6 NLL / RPS / 13w CI)
  2. fig2_blind_drift_and_calibration.png: Blind quarterly NLL & Mean Bias + PIT / Zero Bias / Interval Coverage
  3. fig3_project_evolution_p75_to_p13.png: End-to-end milestone evolution across Phase 7.5 - Phase 13
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.update(PYTHONDONTWRITEBYTECODE="1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
RE = O.parent
FIG_DIR = O / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]
MODEL_SHORT = {
    "R0": "R0\nGlobNB",
    "R1": "R1\nLinNB",
    "R2": "R2\nDynE3",
    "R3": "R3\nF4+B0",
    "R4": "R4\nF4+B5",
    "R5": "R5\nST-GNN",
    "R6": "R6\nR2+R5",
}
PALETTE = {
    "R0": "#64748B",
    "R1": "#0EA5E9",
    "R2": "#059669",
    "R3": "#D97706",
    "R4": "#DC2626",
    "R5": "#2563EB",
    "R6": "#7C3AED",
    "FourWeekMean": "#94A3B8",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def plot_fig1_cross_era_scorecard() -> Path:
    cross = pd.read_csv(O / "cross_era_comparison_p13.csv")
    bt_val = pd.read_csv(O / "historical_bootstrap_p13.csv")
    bt_bld = pd.read_csv(O / "bootstrap_results_p13_blind.csv")

    val_df = cross[(cross["era"] == "validation_2017_2019") & (cross["model"].isin(MODEL_ORDER))].set_index("model").loc[MODEL_ORDER]
    bld_df = cross[(cross["era"] == "blind_2024_2026") & (cross["model"].isin(MODEL_ORDER))].set_index("model").loc[MODEL_ORDER]

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.8), gridspec_kw={"width_ratios": [1.05, 1.05, 1.25]})
    x = np.arange(len(MODEL_ORDER))
    w = 0.36

    # Panel A: Mean NLL (Validation vs Blind)
    ax = axes[0]
    b1 = ax.bar(x - w / 2, val_df["mean_nll"], width=w, color="#94A3B8", edgecolor="white", label="2017–2019 Val (n=94,671)")
    b2 = ax.bar(x + w / 2, bld_df["mean_nll"], width=w, color="#2563EB", edgecolor="white", label="2024+ Blind (n=60,300)")
    ymin = min(val_df["mean_nll"].min(), bld_df["mean_nll"].min()) - 0.008
    ymax = max(val_df["mean_nll"].max(), bld_df["mean_nll"].max()) + 0.028
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=8.0)
    ax.set_ylabel("Mean NB2 / Mixture NLL (lower is better)")
    ax.set_title("A. Cross-Era Mean NLL (R0–R6)")
    ax.legend(frameon=False, loc="upper center", ncol=1, fontsize=8.2)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for bars, col in [(b1, "#475569"), (b2, "#1D4ED8")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0012, f"{h:.4f}", ha="center", va="bottom", fontsize=6.8, rotation=90, color=col)

    # Panel B: Discrete RPS (Validation vs Blind)
    ax = axes[1]
    r1 = ax.bar(x - w / 2, val_df["discrete_rps"], width=w, color="#CBD5E1", edgecolor="white", label="2017–2019 Val (n=94,671)")
    r2 = ax.bar(x + w / 2, bld_df["discrete_rps"], width=w, color="#059669", edgecolor="white", label="2024+ Blind (n=60,300)")
    ymin_r = min(val_df["discrete_rps"].min(), bld_df["discrete_rps"].min()) - 0.005
    ymax_r = max(val_df["discrete_rps"].max(), bld_df["discrete_rps"].max()) + 0.017
    ax.set_ylim(ymin_r, ymax_r)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=8.0)
    ax.set_ylabel("Exact Discrete RPS (lower is better)")
    ax.set_title("B. Cross-Era Discrete RPS (R0–R6)")
    ax.legend(frameon=False, loc="upper center", ncol=1, fontsize=8.2)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for bars, col in [(r1, "#475569"), (r2, "#047857")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0008, f"{h:.4f}", ha="center", va="bottom", fontsize=6.8, rotation=90, color=col)

    # Panel C: Paired 13-week Block Bootstrap ΔNLL Forest Plot (Primary Tests, Val vs Blind)
    ax = axes[2]
    comps = ["R2_vs_R0", "R2_vs_R1", "R4_vs_R3", "R5_vs_R0", "R6_vs_R2", "R6_vs_R5"]
    comp_labels = ["R2 vs R0 (Dyn E3)", "R2 vs R1 (vs LinNB)", "R4 vs R3 (B5 vs B0)", "R5 vs R0 (ST-GNN)", "R6 vs R2 (Mix vs E3)", "R6 vs R5 (Mix vs G4)"]
    bv = bt_val[(bt_val["block"] == 13) & (bt_val["metric"] == "nll") & (bt_val["comparison"].isin(comps))].set_index("comparison").loc[comps]
    bb = bt_bld[(bt_bld["block"] == 13) & (bt_bld["metric"] == "nll") & (bt_bld["comparison"].isin(comps))].set_index("comparison").loc[comps]

    yp = np.arange(len(comps))
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    for i, c in enumerate(comps):
        rv, rb = bv.loc[c], bb.loc[c]
        ax.errorbar(
            rv["delta"], i - 0.16,
            xerr=[[rv["delta"] - rv["ci_lower"]], [rv["ci_upper"] - rv["delta"]]],
            fmt="s", color="#64748B", capsize=3, markersize=4.8, linewidth=1.3,
            label="2017–2019 Val (13w CI)" if i == 0 else None,
        )
        col_b = "#059669" if (rb["excludes_zero"] and rb["delta"] < 0) else "#DC2626" if (rb["excludes_zero"] and rb["delta"] > 0) else "#2563EB"
        ax.errorbar(
            rb["delta"], i + 0.16,
            xerr=[[rb["delta"] - rb["ci_lower"]], [rb["ci_upper"] - rb["delta"]]],
            fmt="o", color=col_b, capsize=3, markersize=5.4, linewidth=1.7,
            label="2024+ Blind (13w CI)" if i == 0 else None,
        )
    ax.set_yticks(yp)
    ax.set_yticklabels(comp_labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("ΔNLL (Candidate − Reference, 13w Block 95% CI)")
    ax.set_title("C. Pre-Registered Primary Tests (ΔNLL, 5,000 Draws)")
    ax.legend(frameon=False, loc="lower left", fontsize=8.0)
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    fig.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig1_cross_era_scorecard.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_blind_drift_and_calibration() -> Path:
    diag = pd.read_csv(O / "quarterly_diagnostics_p13_blind.csv")
    bld = pd.read_csv(O / "probabilistic_metrics_p13_blind.csv")
    prereg = json.loads((O / "preregistration_p13.json").read_text(encoding="utf-8"))
    qs = [q["quarter"] for q in prereg["blind_schedule"]["quarters"]]
    partial_qs = [q["quarter"] for q in prereg["blind_schedule"]["quarters"] if not q["complete_quarter"]]
    xq = np.arange(len(qs))

    q_df = diag[diag["section"] == "quarter"].copy()
    pit_df = diag[diag["section"] == "pit_hist"].copy()

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))

    # Panel A: Quarterly Mean NLL dynamics
    ax = axes[0, 0]
    for pq in partial_qs:
        idx_p = qs.index(pq)
        ax.axvspan(idx_p - 0.35, idx_p + 0.35, color="#FEF3C7", alpha=0.75, zorder=0, label="Partial Quarter (8w)")
    for m, ls, mk in [("R0", ":", "^"), ("R1", "--", "v"), ("R2", "-", "D"), ("R4", "-.", "s"), ("R5", "-", "o"), ("R6", "-", "*")]:
        sub = q_df[q_df["model"] == m].set_index("group").reindex(qs)
        ax.plot(xq, sub["mean_nll"], label=m, color=PALETTE[m], linestyle=ls, marker=mk, markersize=5.2 if m != "R6" else 7.5, linewidth=1.8 if m != "R6" else 2.3)
    ax.set_xticks(xq)
    ax.set_xticklabels(qs, rotation=25, ha="right")
    ax.set_ylabel("Quarterly Mean NLL ↓")
    ax.set_title("A. Blind-Test Quarterly Mean NLL Dynamics")
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=8.2)
    ax.grid(alpha=0.3, linestyle="--")

    # Panel B: Quarterly Mean Bias dynamics
    ax = axes[0, 1]
    for pq in partial_qs:
        idx_p = qs.index(pq)
        ax.axvspan(idx_p - 0.35, idx_p + 0.35, color="#FEF3C7", alpha=0.75, zorder=0)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    for m, ls, mk in [("R0", ":", "^"), ("R2", "-", "D"), ("R4", "-.", "s"), ("R5", "-", "o"), ("R6", "-", "*"), ("FourWeekMean", "--", "x")]:
        sub = q_df[q_df["model"] == m].set_index("group").reindex(qs)
        ax.plot(xq, sub["mean_bias"], label=m, color=PALETTE[m], linestyle=ls, marker=mk, markersize=4.8 if m != "R6" else 7.2, linewidth=1.7)
    ax.set_xticks(xq)
    ax.set_xticklabels(qs, rotation=25, ha="right")
    ax.set_ylabel("Quarterly Mean Bias (μ − y)")
    ax.set_title("B. Blind-Test Quarterly Mean Bias (Drift Audit)")
    ax.legend(frameon=False, ncol=3, loc="best", fontsize=8.0)
    ax.grid(alpha=0.3, linestyle="--")

    # Panel C: Randomized PIT 20-bin calibration curves
    ax = axes[1, 0]
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="Uniform Ideal (1.0)")
    for m, ls in [("R0", ":"), ("R2", "-"), ("R4", "-."), ("R5", "--"), ("R6", "-")]:
        sub = pit_df[pit_df["model"] == m].sort_values("group")
        mids = 0.5 * (sub["mean_y"].to_numpy() + sub["mean_mu"].to_numpy())
        dens = sub["mean_nll"].to_numpy()
        ks_val = float(bld.loc[bld["model"] == m, "pit_ks"].iloc[0])
        ax.plot(mids, dens, label=f"{m} (KS={ks_val:.4f})", color=PALETTE[m], linestyle=ls, linewidth=1.8 if m != "R6" else 2.3)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.865, 1.078)
    ax.set_xlabel("Randomized PIT U")
    ax.set_ylabel("Empirical Density (20 bins)")
    ax.set_title("C. Blind-Test Randomized PIT Calibration")
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=8.0)
    ax.grid(alpha=0.3, linestyle="--")

    # Panel D: Zero Bias & Prediction Interval Coverage (50/80/90/95%)
    ax = axes[1, 1]
    sub_b = bld[bld["model"].isin(MODEL_ORDER)].set_index("model").loc[MODEL_ORDER]
    xm = np.arange(len(MODEL_ORDER))
    bw = 0.19
    for idx_lv, (lv, nom, col) in enumerate([("50", 0.50, "#93C5FD"), ("80", 0.80, "#60A5FA"), ("90", 0.90, "#2563EB"), ("95", 0.95, "#1E3A8A")]):
        ax.bar(xm + (idx_lv - 1.5) * bw, sub_b[f"cov{lv}"], width=bw * 0.92, color=col, label=f"Cov{lv}% (nom≥{int(nom*100)}%)")
        ax.axhline(nom, color=col, linestyle=":", linewidth=0.9, alpha=0.8)
    ax.set_xticks(xm)
    ax.set_xticklabels(MODEL_ORDER)
    ax.set_ylim(0.45, 1.18)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Empirical Interval Coverage")
    ax.set_title("D. Discrete Prediction Interval Coverage & Zero Bias")
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=8.0)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for i, m in enumerate(MODEL_ORDER):
        zb = float(sub_b.loc[m, "zero_bias"])
        ax.text(i, 1.005, f"ZB\n{zb:+.3f}", ha="center", va="bottom", fontsize=7.0, color="#334155")

    fig.tight_layout(h_pad=2.0, w_pad=2.2)
    out = FIG_DIR / "fig2_blind_drift_and_calibration.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_project_evolution() -> Path:
    cross = pd.read_csv(O / "cross_era_comparison_p13.csv")
    p10a = pd.read_csv(RE / "phase10a" / "probabilistic_metrics.csv").set_index("model")

    val = cross[cross["era"] == "validation_2017_2019"].set_index("model")
    bld = cross[cross["era"] == "blind_2024_2026"].set_index("model")

    # End-to-end 2017-2019 probabilistic milestone ladder (Phase 9/10A -> Phase 13)
    milestones = [
        ("P9/10A\nPois GLM\n(S1+M1)", float(p10a.loc["poisson_s1_m1", "mean_nll"]), float(p10a.loc["poisson_s1_m1", "discrete_rps"]), "#94A3B8"),
        ("P9/10A\nXGB-Pois\n(S1+M1)", float(p10a.loc["xgb_poisson", "mean_nll"]), float(p10a.loc["xgb_poisson", "discrete_rps"]), "#64748B"),
        ("P10A\nR0: XGB\n+GlobNB", float(val.loc["R0", "mean_nll"]), float(val.loc["R0", "discrete_rps"]), "#0EA5E9"),
        ("P11B\nR4: XGB\nF4+B5", float(val.loc["R4", "mean_nll"]), float(val.loc["R4", "discrete_rps"]), "#DC2626"),
        ("P12\nR5: ST-GNN\nG4 (3s)", float(val.loc["R5", "mean_nll"]), float(val.loc["R5", "discrete_rps"]), "#2563EB"),
        ("P10B\nR2: XGB\nDyn E3", float(val.loc["R2", "mean_nll"]), float(val.loc["R2", "discrete_rps"]), "#059669"),
        ("P13\nR6: R2+R5\nExact Mix", float(val.loc["R6", "mean_nll"]), float(val.loc["R6", "discrete_rps"]), "#7C3AED"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Milestone trajectory on 2017-2019 Validation (dual-axis NLL & RPS)
    ax = axes[0]
    xm = np.arange(len(milestones))
    nlls = [m[1] for m in milestones]
    rpss = [m[2] for m in milestones]
    cols = [m[3] for m in milestones]

    ax.plot(xm, nlls, color="#1E293B", linewidth=1.8, linestyle="-", zorder=2)
    for i, (lbl, nv, rv, c) in enumerate(milestones):
        ax.scatter(i, nv, s=95 if i < len(milestones) - 1 else 150, color=c, marker="o" if i < len(milestones) - 1 else "*", zorder=4, edgecolors="white", linewidths=0.8)
        y_off = 0.0026 if i == 2 else 0.0022
        ax.text(
            i, nv + y_off, f"{nv:.4f}", ha="center", va="bottom", fontsize=7.8,
            fontweight="bold" if i >= 5 else "normal", color=c,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75),
            zorder=5,
        )
    ax.set_xticks(xm)
    ax.set_xticklabels([m[0] for m in milestones], fontsize=7.8)
    ax.set_ylabel("2017–2019 Validation Mean NLL ↓", color="#1E293B")
    ax.set_ylim(min(nlls) - 0.006, max(nlls) + 0.011)
    ax.set_title("A. End-to-End Probabilistic Evolution (Phase 7.5–13, Val n=94,671)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xm, rpss, color="#0F766E", linewidth=1.5, linestyle="--", marker="D", markersize=4.5, alpha=0.85, label="Discrete RPS (right axis)")
    ax2.set_ylabel("Discrete RPS ↓", color="#0F766E")
    ax2.tick_params(axis="y", labelcolor="#0F766E")
    ax2.set_ylim(min(rpss) - 0.0020, max(rpss) + 0.0030)
    ax2.legend(frameon=False, loc="upper right")

    # Panel B: Out-of-time generalization scatter (Validation NLL vs Blind Test NLL)
    ax = axes[1]
    vx = val.loc[MODEL_ORDER, "mean_nll"].to_numpy()
    by = bld.loc[MODEL_ORDER, "mean_nll"].to_numpy()
    for i, m in enumerate(MODEL_ORDER):
        ax.scatter(vx[i], by[i], s=140 if m == "R6" else 85, color=PALETTE[m], marker="*" if m == "R6" else "o", edgecolors="white", linewidths=0.8, zorder=4)
        ax.annotate(
            m,
            (vx[i], by[i]),
            xytext=(6, 4 if i % 2 == 0 else -10),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if m in ("R2", "R5", "R6") else "normal",
            color=PALETTE[m],
        )
    # Rank correlation annotation
    from scipy.stats import spearmanr
    sp_r = float(spearmanr(vx, by).statistic)
    ax.set_xlabel("2017–2019 Validation Mean NLL ↓")
    ax.set_ylabel("2024+ Out-of-Time Blind Mean NLL ↓")
    ax.set_title(f"B. Out-of-Time Ranking Transfer (Spearman ρ = {sp_r:+.2f})")
    ax.grid(alpha=0.3, linestyle="--")

    fig.tight_layout(w_pad=2.4)
    out = FIG_DIR / "fig3_project_evolution_p75_to_p13.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    required = [
        O / "probabilistic_metrics_p13_blind.csv",
        O / "bootstrap_results_p13_blind.csv",
        O / "cross_era_comparison_p13.csv",
        O / "quarterly_diagnostics_p13_blind.csv",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Blind-test outputs missing ({missing}). Run `run_p13.py --unseal --resume` after approval first."
        )
    paths = [
        plot_fig1_cross_era_scorecard(),
        plot_fig2_blind_drift_and_calibration(),
        plot_fig3_project_evolution(),
    ]
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
