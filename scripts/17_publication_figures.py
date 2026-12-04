"""Render eight static publication figures from the saved Austin experiments."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRICS = RESULTS / "metrics"
FIGURES = RESULTS / "figures"
LABELS = {
    "xgboost": "XGBoost", "mlp_mse": "MLP · MSE", "mlp_poisson_nll": "MLP · Poisson NLL",
    "cnn_mse": "1D CNN · MSE", "cnn_poisson_nll": "1D CNN · Poisson NLL",
    "random_forest": "Random forest", "poisson": "Poisson regression",
    "rolling_4w_average": "Four-week mean", "last_week_naive": "Last week",
    "seasonal_naive": "Seasonal naive", "zero_prediction": "Zero prediction",
}
METRIC_LABELS = {"mae": "MAE", "rmse": "RMSE", "poisson_deviance": "Poisson deviance"}
BLUE, TEAL, ORANGE, GREY = "#235789", "#138477", "#AD501D", "#778399"
INK = "#162432"


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def axes_style(axis, grid_axis="y"):
    axis.grid(axis=grid_axis, color="#d9e1e8", alpha=.85, linewidth=.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def pipeline():
    fig, ax = plt.subplots(figsize=(12, 3.25), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 3.25))
    ax.axis("off")
    ax.text(.09, 2.84, "From incident reports to a paired forecast evaluation", fontsize=18, weight="bold")
    nodes = [
        ("Source audit", "APD report dates\nand offense labels"),
        ("Spatial panel", "2020 Census CBGs\nMonday–Sunday weeks"),
        ("As-of features", "Report Date before\nMonday forecast origin"),
        ("Mature labels", "180-day primary gate\nQuarterly expanding fits"),
        ("Evaluation", "Shared test keys\nPaired block bootstrap"),
    ]
    for i, (title, detail) in enumerate(nodes):
        x = .12 + 2.39 * i
        ax.add_patch(FancyBboxPatch((x, .7), 2.1, 1.5, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor="#eef5fa", edgecolor=BLUE, linewidth=1.25))
        ax.text(x + 1.05, 1.75, title, ha="center", fontsize=12, weight="bold", color=BLUE)
        ax.text(x + 1.05, 1.22, detail, ha="center", va="center", fontsize=10)
        if i < len(nodes) - 1:
            ax.annotate("", xy=(x + 2.34, 1.45), xytext=(x + 2.15, 1.45),
                        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.3})
    ax.text(.15, .22, "Study window 2003–June 2024   ·   Primary test 603 CBGs × 208 weeks", color="#46596b")
    save(fig, "figure_01_research_pipeline.png")


def annual_crime():
    data = pd.read_csv(RESULTS / "eda" / "annual_counts.csv").dropna(subset=["Study period"])
    categories = ("Theft", "Burglary", "Auto Theft", "Robbery")
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    left = np.zeros(len(data))
    for category, color in zip(categories, [BLUE, TEAL, ORANGE, GREY], strict=True):
        values = data[category].to_numpy()
        ax.bar(data["Occurrence year"], values, bottom=left, label=category, width=.78, color=color)
        left += values
    ax.set(title="Reported target incidents by occurrence year", xlabel="Occurrence year", ylabel="Incident rows",
           xticks=data["Occurrence year"].iloc[::3])
    ax.axvspan(2023.6, 2024.4, facecolor="#1a2937", alpha=.12)
    ax.text(2023.92, max(left) * .86, "2024 ends\nJune 30", ha="right", color=INK)
    ax.legend(ncols=4, loc="upper right", frameon=False)
    axes_style(ax)
    save(fig, "figure_02_annual_crime_distribution.png")


def model_comparison():
    data = pd.read_csv(METRICS / "final_model_comparison.csv").sort_values("mae", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True, layout="constrained")
    colors = [BLUE if name == "xgboost" else TEAL if name.startswith(("mlp_", "cnn_")) else GREY
              for name in data["model"]]
    for ax, (metric, label) in zip(axes, METRIC_LABELS.items(), strict=True):
        y = np.arange(len(data))
        if metric == "poisson_deviance":
            ax.scatter(data[metric], y, c=colors, s=40, zorder=3)
            ax.set_xscale("log")
        else:
            ax.barh(y, data[metric], color=colors, height=.68)
        ax.set(title=label, xlabel=f"{label} ({'log scale' if metric == 'poisson_deviance' else 'lower is better'})")
        axes_style(ax, "x")
    axes[0].set_yticks(np.arange(len(data)), [LABELS[name] for name in data["model"]])
    fig.suptitle("Model performance on the common primary test", fontsize=16, weight="bold")
    save(fig, "figure_03_model_comparison.png")


def annual_test():
    data = pd.read_csv(METRICS / "yearly_comparison.csv")
    chosen = ["rolling_4w_average", "xgboost", "mlp_mse", "mlp_poisson_nll", "cnn_poisson_nll"]
    colors = [GREY, BLUE, TEAL, ORANGE, "#7356A2"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharex=True, layout="constrained")
    for ax, (metric, label) in zip(axes, METRIC_LABELS.items(), strict=True):
        for model, color in zip(chosen, colors, strict=True):
            series = data.loc[data["model"].eq(model)].sort_values("year")
            ax.plot(series["year"], series[metric], marker="o", ms=4,
                    color=color, label=LABELS[model], lw=1.45)
        ax.set(title=label, xlabel="Forecast origin year", xticks=sorted(data["year"].unique()))
        axes_style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(chosen), frameon=False)
    fig.suptitle("Annual primary test performance · 2020 and 2024 are partial years", fontsize=15, weight="bold")
    save(fig, "figure_04_annual_test_performance.png")


def shap_importance():
    data = pd.read_csv(RESULTS / "shap" / "xgboost_shap_summary.csv").nlargest(10, "mean_abs_shap").iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.barh(data["feature"].str.replace("_", " "), data["mean_abs_shap"],
            color=np.where(data["group"].str.startswith("long"), BLUE, TEAL))
    ax.set(title="XGBoost final-quarter TreeSHAP importance",
           xlabel="Mean absolute contribution to the raw prediction margin")
    ax.text(.99, .02, "1,024 held-out rows · April–June 2024", transform=ax.transAxes, ha="right", color=GREY)
    axes_style(ax, "x")
    save(fig, "figure_05_xgboost_shap.png")


def ablation():
    data = pd.read_csv(METRICS / "final_feature_ablation.csv")
    caption = ["History", "+ Calendar", "+ Spatial", "+ Both"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9), layout="constrained")
    for ax, (metric, label) in zip(axes, METRIC_LABELS.items(), strict=True):
        delta = data[metric] - data[metric].iloc[0]
        ax.bar(np.arange(4), delta, color=[GREY, TEAL, ORANGE, BLUE], width=.62)
        ax.axhline(0, color=INK, lw=.8)
        ax.set(title=label, xticks=np.arange(4), xticklabels=caption)
        ax.tick_params(axis="x", rotation=20)
        ax.ticklabel_format(style="sci", axis="y", scilimits=(-3, 3))
        axes_style(ax)
    axes[0].set_ylabel("Difference from history only")
    fig.suptitle("Fixed-setting XGBoost feature ablation", fontsize=15, weight="bold")
    save(fig, "figure_06_feature_ablation.png")


def bootstrap_intervals():
    data = pd.read_csv(METRICS / "bootstrap_significance.csv")
    data = data.loc[data["block_weeks"].eq(13)]
    models = ["mlp_mse", "mlp_poisson_nll", "cnn_poisson_nll"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True, layout="constrained")
    for axis, metric in zip(axes, ["mae", "rmse"], strict=True):
        for method, color, offset, label in [
            ("week_blocks", BLUE, -.12, "Week blocks"),
            ("week_and_geographic_blocks", ORANGE, .12, "Week and geographic blocks"),
        ]:
            group = data.loc[data["metric"].eq(metric) & data["method"].eq(method)].set_index("model").loc[models]
            center = group["observed_difference"]
            y = np.arange(3) + offset
            axis.hlines(y, group["ci95_lower"], group["ci95_upper"], color=color, lw=1.7)
            axis.scatter(center, y, label=label, color=color, s=24, zorder=3)
        axis.axvline(0, color=INK, linestyle="--", lw=.9)
        axis.set(title=metric.upper(), xlabel=f"Difference in {metric.upper()} (model minus XGBoost)")
        axes_style(axis, "x")
    axes[0].set_yticks(np.arange(3), [LABELS[name] for name in models])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Paired 13-week bootstrap · nominal 95% intervals", fontsize=15, weight="bold")
    save(fig, "figure_07_bootstrap_intervals.png")


def prediction_distribution():
    folder = RESULTS / "predictions"
    sources = {"XGBoost": "xgboost_main_A_180", "MLP · MSE": "dl_mlp_mse"}
    predictions, reference = {}, None
    for name, stem in sources.items():
        path = folder / f"{stem}.parquet"
        if not path.is_file():
            raise FileNotFoundError("Figure 8 needs the local saved XGBoost and MLP predictions. See reproduction.md.")
        frame = pd.read_parquet(path).set_index(["geoid", "week_start"]).sort_index()
        assert frame.index.is_unique
        if reference is None:
            reference = frame["target"]
        else:
            pd.testing.assert_series_equal(reference, frame["target"])
        predictions[name] = frame["prediction"].to_numpy()
    values = {"Observed": reference.to_numpy(), **predictions}
    edges = np.r_[np.arange(-.5, 10.5, 1), np.inf]
    labels = [str(n) for n in range(10)] + ["10+"]
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for i, ((name, sample), color) in enumerate(zip(values.items(), [GREY, BLUE, TEAL], strict=True)):
        counts = np.histogram(sample, bins=edges)[0]
        assert counts.sum() == len(reference)
        ax.bar(np.arange(len(counts)) + (i - 1) * .24, counts / len(reference) * 100,
               width=.23, color=color, label=name)
    ax.set(title="Observed counts and forecast means on the shared test", ylabel="CBG-weeks (%)",
           xlabel="Count bin (predicted means grouped in unit-width bins)", xticks=np.arange(len(labels)),
           xticklabels=labels)
    ax.legend(frameon=False)
    axes_style(ax)
    save(fig, "figure_08_prediction_distribution.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "axes.titlecolor": INK})
    for render in (pipeline, annual_crime, model_comparison, annual_test, shap_importance, ablation,
                   bootstrap_intervals, prediction_distribution):
        render()


if __name__ == "__main__":
    main()
