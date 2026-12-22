"""Phase 8D: Evaluation, paired moving-block Bootstrap, GPU IRLS calibration, and error decomposition."""
import os
import sys
import time
from pathlib import Path

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="4",
    PYTHONDONTWRITEBYTECODE="1",
)

O = Path(__file__).resolve().parent
RE = O.parent
sys.path.insert(0, str(RE))
sys.path.insert(0, str(RE / "phase8a"))
sys.path.insert(0, str(RE / "phase8b"))
sys.path.insert(0, str(O))

from config import P, np, pd, spec
from scipy.special import xlogy
import torch
from threadpoolctl import threadpool_limits

import score as p8a_score
import solvers as p8b_solvers
from train_d import ARMS, ARM_MAP

K = [5, 10, 20]
REF_MODELS = [
    dict(name="xgboost", label="XGBoost (Phase 8A)", loss="poisson_tree", es_metric="fixed"),
    dict(name="poisson", label="Poisson GLM (Phase 8A)", loss="poisson_l2", es_metric="lbfgsb"),
]
ALL_META = {a["name"]: a for a in ARMS + REF_MODELS}


def load_all_predictions():
    """Load 6 Phase 8D arms + Phase 8A reference models (XGBoost, Poisson GLM) with strict key alignment."""
    base = pd.read_parquet(RE / "validation_baselines.parquet").sort_values(["week_start", "geoid"], ignore_index=True)
    p8d = pd.read_parquet(O / "validation_predictions.parquet")
    p8a = pd.read_parquet(RE / "phase8a" / "validation_predictions.parquet")

    # Verify all 6 arms exist
    expected_arms = [a["name"] for a in ARMS]
    assert set(p8d.model.unique()) == set(expected_arms), f"Unexpected Phase 8D models: {p8d.model.unique()}"

    p8a_ref = p8a[p8a.model.isin(["xgboost", "poisson"])].copy()

    frames = {}
    for name in expected_arms:
        g = p8d[p8d.model == name].sort_values(["week_start", "geoid"], ignore_index=True)
        _verify_alignment(g, base, name)
        frames[name] = g

    for name in ["xgboost", "poisson"]:
        g = p8a_ref[p8a_ref.model == name].sort_values(["week_start", "geoid"], ignore_index=True)
        _verify_alignment(g, base, name)
        frames[name] = g

    return base, frames


def _verify_alignment(g: pd.DataFrame, base: pd.DataFrame, name: str):
    assert len(g) == 94671, f"{name}: expected 94671 rows, got {len(g)}"
    for k, j in [
        ("geoid", "geoid"),
        ("week_start", "week_start"),
        ("actual_count", "target"),
        ("forecast_origin", "forecast_origin"),
        ("usable_from_local", "usable_from_local"),
    ]:
        np.testing.assert_array_equal(g[k].values, base[j].values)
    assert np.isfinite(g.predicted_count.values).all(), f"{name}: non-finite predictions"
    assert (g.predicted_count.values >= 0).all(), f"{name}: negative predictions"
    assert not g.duplicated(spec.KEY).any(), f"{name}: duplicate keys"
    assert g.training_cutoff.le(g.forecast_origin).all(), f"{name}: training_cutoff > forecast_origin"


def weekly_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute weekly pre-aggregated metrics matching Phase 8A score.py exactly + sum_pred for calibration ratio."""
    w = p8a_score.weekly(df, col="predicted_count")
    x = df.sort_values(["week_start", "geoid"])
    p = x.predicted_count.to_numpy(float).reshape(len(w), 603)
    w["sum_pred"] = p.sum(1)
    return w


def agg_metrics(w: pd.DataFrame, idx=None) -> dict:
    r = p8a_score.metrics(w, idx=idx)
    def arr(k):
        a = w[k].to_numpy()
        return a if idx is None else a[idx]
    tot_y = arr("total").sum(-1)
    tot_p = arr("sum_pred").sum(-1)
    r["calibration_ratio"] = tot_y / tot_p
    return r


def compute_model_metrics(frames: dict):
    manifest = pd.read_csv(O / "training_manifest.csv")
    ws_list = []
    model_rows = []
    annual_rows = []
    quarterly_rows = []

    for name, df in frames.items():
        w = weekly_stats(df).assign(model=name)
        w["year"] = w.week_start.dt.year
        w["quarter"] = w.week_start.dt.to_period("Q").astype(str)
        ws_list.append(w)

        meta = ALL_META[name]
        m_all = agg_metrics(w)
        row = dict(
            model=name,
            arm_label=meta["label"],
            training_loss=meta["loss"],
            es_metric=meta["es_metric"],
            n=int(w.n.sum()),
            **m_all,
        )
        if name in ARM_MAP:
            mf = manifest[manifest.model == name]
            row["avg_best_epoch"] = float(mf.best_epoch.mean())
            row["avg_stop_epoch"] = float(mf.stop_epoch.mean())
            row["patience_stop_quarters"] = int((mf.reason == "patience").sum())
            row["budget_stop_quarters"] = int((mf.reason == "budget").sum())
            row["total_seconds"] = float(mf.seconds.sum())
            row["active_train_seconds"] = float(mf.active_train_seconds.sum())
            row["peak_gpu_mb"] = float(mf.gpu_peak_mb.max())
        else:
            row["avg_best_epoch"] = np.nan
            row["avg_stop_epoch"] = np.nan
            row["patience_stop_quarters"] = np.nan
            row["budget_stop_quarters"] = np.nan
            row["total_seconds"] = np.nan
            row["active_train_seconds"] = np.nan
            row["peak_gpu_mb"] = np.nan
        model_rows.append(row)

        for yr, g in w.groupby("year"):
            annual_rows.append(dict(model=name, arm_label=meta["label"], year=int(yr), n=int(g.n.sum()), **agg_metrics(g)))
        for qr, g in w.groupby("quarter"):
            quarterly_rows.append(dict(model=name, arm_label=meta["label"], quarter=str(qr), n=int(g.n.sum()), **agg_metrics(g)))

    ws = pd.concat(ws_list, ignore_index=True)
    ws.to_csv(O / "weekly_statistics.csv", index=False)
    mm = pd.DataFrame(model_rows)
    mm.to_csv(O / "model_metrics.csv", index=False)
    pd.DataFrame(annual_rows).to_csv(O / "annual_metrics.csv", index=False)
    pd.DataFrame(quarterly_rows).to_csv(O / "quarterly_metrics.csv", index=False)
    return ws, mm


def compute_paired_bootstrap(ws: pd.DataFrame):
    """Paired moving-block bootstrap reusing exact Phase 8A indices.npz (blocks 13, 4, 26; 5,000 draws)."""
    indices_npz = np.load(RE / "phase8a" / "indices.npz")
    comparisons = [
        ("ArmB_vs_ArmA", "arm_b_mse_mse", "arm_a_mse_mae"),
        ("ArmC_vs_ArmA", "arm_c_mse_dev", "arm_a_mse_mae"),
        ("ArmC_vs_ArmB", "arm_c_mse_dev", "arm_b_mse_mse"),
        ("ArmD_vs_ArmE", "arm_d_pois_mae", "arm_e_pois_pois"),
        ("ArmB_vs_ArmE", "arm_b_mse_mse", "arm_e_pois_pois"),
        ("ArmA_vs_ArmD", "arm_a_mse_mae", "arm_d_pois_mae"),
        ("ArmA_vs_ArmF", "arm_a_mse_mae", "arm_f_l1_mae"),
        ("ArmB_vs_ArmF", "arm_b_mse_mse", "arm_f_l1_mae"),
        ("ArmA_vs_XGB", "arm_a_mse_mae", "xgboost"),
        ("ArmB_vs_XGB", "arm_b_mse_mse", "xgboost"),
        ("ArmC_vs_XGB", "arm_c_mse_dev", "xgboost"),
        ("ArmD_vs_XGB", "arm_d_pois_mae", "xgboost"),
        ("ArmE_vs_XGB", "arm_e_pois_pois", "xgboost"),
        ("ArmF_vs_XGB", "arm_f_l1_mae", "xgboost"),
    ]
    target_metrics = ["mae", "rmse", "deviance", "bias", "calibration_ratio", "hit5", "hit10", "hit20", "lift10"]

    by_model = {m: g.sort_values("week_start").reset_index(drop=True) for m, g in ws.groupby("model")}
    rows = []
    for block in [13, 4, 26]:
        idx = indices_npz[str(block)].astype(np.int64)
        assert idx.shape == (5000, 157)
        t0 = time.perf_counter()
        boot_cache = {m: agg_metrics(g, idx=idx) for m, g in by_model.items()}
        point_cache = {m: agg_metrics(g) for m, g in by_model.items()}
        sec = time.perf_counter() - t0
        for comp_name, ma, mb in comparisons:
            for k in target_metrics:
                delta_draws = boot_cache[ma][k] - boot_cache[mb][k]
                lo, hi = np.quantile(delta_draws, [0.025, 0.975])
                pt_a = float(point_cache[ma][k])
                pt_b = float(point_cache[mb][k])
                rows.append(
                    dict(
                        comparison=comp_name,
                        model_a=ma,
                        model_b=mb,
                        block=int(block),
                        metric=k,
                        draws=len(idx),
                        point_a=pt_a,
                        point_b=pt_b,
                        delta=pt_a - pt_b,
                        lower=float(lo),
                        upper=float(hi),
                        excludes_zero=bool(lo > 0.0 or hi < 0.0),
                        seconds=sec,
                    )
                )

    boot_df = pd.DataFrame(rows)
    boot_df.to_csv(O / "bootstrap_comparisons.csv", index=False)
    return boot_df


def compute_calibration_irls(frames: dict):
    """Poisson calibration regression log E[Y] = a + b log(mu) via Phase 8B GPU batch IRLS (13-week block, 5,000 draws)."""
    indices_npz = np.load(RE / "phase8a" / "indices.npz")
    idx13 = indices_npz["13"]
    w13 = np.stack([np.bincount(j, minlength=157) for j in idx13]).astype(float)
    assert w13.shape == (5000, 157) and (w13.sum(1) == 157).all()

    cal_dir = O / "calibration_fits"
    cal_dir.mkdir(exist_ok=True)

    # Evaluate all 6 Phase 8D arms + XGBoost reference
    model_names = [a["name"] for a in ARMS] + ["xgboost"]
    rows = []
    spot_checks = []
    rng = np.random.default_rng(42)

    with threadpool_limits(4):
        for name in model_names:
            df = frames[name]
            y = df.actual_count.to_numpy(float)
            p = df.predicted_count.to_numpy(float)
            X = np.column_stack([np.ones(len(p)), np.log(np.maximum(p, 1e-6))])

            # Point estimate via CPU IRLS
            fit = p8b_solvers.solve(X, y, method="irls")
            assert fit["converged"], f"IRLS did not converge for {name}: {fit}"

            # 13-week Bootstrap via GPU batch IRLS (cached for resumption)
            fit_path = cal_dir / f"fits_{name}_13.parquet"
            if fit_path.exists():
                bframe = pd.read_parquet(fit_path)
            else:
                t0 = time.perf_counter()
                xx = torch.as_tensor(X, dtype=torch.float64, device="cuda")
                yy = torch.as_tensor(y, dtype=torch.float64, device="cuda")
                aa = torch.as_tensor(w13, dtype=torch.float64, device="cuda")
                brows = []
                for chunk in aa.split(96):
                    for r in p8b_solvers.batch(xx, yy, chunk.repeat_interleave(603, dim=1)):
                        beta = r.pop("beta")
                        brows.append(dict(r, intercept=float(beta[0]), slope=float(beta[1])))
                p8b_solvers.sync("cuda")
                elapsed = time.perf_counter() - t0
                bframe = pd.DataFrame(brows)
                bframe["total_seconds"] = elapsed
                bframe.to_parquet(fit_path, index=False)
                print(
                    f"  IRLS 13w CUDA {name:16s}: converged={bframe.converged.mean():.4f} "
                    f"avg_iter={bframe.iterations.mean():.2f} sec={elapsed:.2f}",
                    flush=True,
                )

            assert len(bframe) == 5000 and bframe.converged.all(), f"Bootstrap IRLS convergence failure for {name}"

            # Spot-check 2 random draws against CPU IRLS for numerical verification
            for j in rng.choice(5000, 2, replace=False):
                ref = p8b_solvers.solve(X, y, w13[j].repeat(603), method="irls")
                brow = bframe.iloc[j]
                err = float(max(abs(ref["beta"][0] - brow.intercept), abs(ref["beta"][1] - brow.slope)))
                assert ref["converged"] and err < 1e-7, f"GPU/CPU IRLS mismatch for {name} draw {j}: {err}"
                spot_checks.append(dict(model=name, draw=int(j), max_beta_error=err, ll_error=abs(ref["ll"] - brow.ll)))

            # Ratio CI
            y_wk = y.reshape(157, 603).sum(1)
            p_wk = p.reshape(157, 603).sum(1)
            ratio_draws = (w13 @ y_wk) / (w13 @ p_wk)
            r_lo, r_hi = np.quantile(ratio_draws, [0.025, 0.975])
            a_lo, a_hi = np.quantile(bframe.intercept.values, [0.025, 0.975])
            b_lo, b_hi = np.quantile(bframe.slope.values, [0.025, 0.975])

            meta = ALL_META[name]
            rows.append(
                dict(
                    model=name,
                    arm_label=meta["label"],
                    training_loss=meta["loss"],
                    es_metric=meta["es_metric"],
                    intercept=float(fit["beta"][0]),
                    intercept_lower=float(a_lo),
                    intercept_upper=float(a_hi),
                    slope=float(fit["beta"][1]),
                    slope_lower=float(b_lo),
                    slope_upper=float(b_hi),
                    calibration_ratio=float(y.sum() / p.sum()),
                    ratio_lower=float(r_lo),
                    ratio_upper=float(r_hi),
                    zero_predictions=int((p == 0).sum()),
                    boot_block=13,
                    boot_draws=5000,
                    boot_converged=int(bframe.converged.sum()),
                    boot_avg_iter=float(bframe.iterations.mean()),
                    boot_max_grad=float(bframe.gradient.max()),
                    boot_seconds=float(bframe.total_seconds.iloc[0]),
                )
            )

    cal_df = pd.DataFrame(rows)
    cal_df.to_csv(O / "calibration_metrics.csv", index=False)
    pd.DataFrame(spot_checks).to_csv(O / "irls_spot_checks.csv", index=False)
    return cal_df


def compute_error_decomposition(base: pd.DataFrame, frames: dict):
    """Zero vs Non-zero, actual-count bins, and historical 52-week intensity decomposition matching Phase 8B."""
    feat = pd.read_parquet(
        P / spec.FILES[1],
        filters=[("week_start", ">=", pd.Timestamp("2017-01-02")), ("week_start", "<=", pd.Timestamp("2019-12-30"))],
        columns=spec.KEY + ["total_rolling_mean_52", "history_available_through_date"],
    )
    feat = feat.set_index(["week_start", "geoid"]).loc[pd.MultiIndex.from_frame(base[["week_start", "geoid"]])]
    assert feat.history_available_through_date.lt(feat.index.get_level_values(0)).all()

    y_all = base.target.to_numpy(float)
    n_total = len(y_all)
    binary = np.where(y_all == 0, "Y=0", "Y>0")
    actual_cat = pd.cut(y_all, [-1, 0, 1, 2, 4, 9, np.inf], labels=["0", "1", "2", "3-4", "5-9", "10+"]).astype(str)
    intensity = pd.cut(
        feat["total_rolling_mean_52"].to_numpy(float),
        [-1, 0.25, 0.5, 1, 2, 4, 8, np.inf],
        right=False,
        labels=["[0, 0.25)", "[0.25, 0.5)", "[0.5, 1)", "[1, 2)", "[2, 4)", "[4, 8)", "[8, inf)"],
    ).astype(str)

    dims = dict(binary=binary, actual=actual_cat, intensity=intensity)
    model_names = [a["name"] for a in ARMS] + ["xgboost"]

    rows = []
    for name in model_names:
        df = frames[name]
        p = df.predicted_count.to_numpy(float)
        y = df.actual_count.to_numpy(float)
        e = p - y
        u = np.maximum(p, 1e-6)
        dev_i = 2.0 * (xlogy(y, y / u) - y + u)
        meta = ALL_META[name]

        for dim_name, labels in dims.items():
            # Preserve logical group ordering
            if dim_name == "binary":
                order = ["Y=0", "Y>0"]
            elif dim_name == "actual":
                order = ["0", "1", "2", "3-4", "5-9", "10+"]
            else:
                order = ["[0, 0.25)", "[0.25, 0.5)", "[0.5, 1)", "[1, 2)", "[2, 4)", "[4, 8)", "[8, inf)"]
            for grp in order:
                mask = labels == grp
                idx = np.where(mask)[0]
                if len(idx) == 0:
                    continue
                err = e[idx]
                rows.append(
                    dict(
                        model=name,
                        arm_label=meta["label"],
                        dim=dim_name,
                        group=grp,
                        n=int(len(idx)),
                        proportion=float(len(idx) / n_total),
                        prediction=float(p[idx].mean()),
                        actual=float(y[idx].mean()),
                        bias=float(err.mean()),
                        mae=float(np.abs(err).mean()),
                        rmse=float(np.sqrt(np.mean(err ** 2))),
                        deviance=float(dev_i[idx].mean()),
                        sae=float(np.abs(err).sum()),
                        sse=float(np.sum(err ** 2)),
                        sum_bias=float(err.sum()),
                        sum_dev=float(dev_i[idx].sum()),
                        mae_part=float(np.abs(err).sum() / n_total),
                        mse_part=float(np.sum(err ** 2) / n_total),
                        bias_part=float(err.sum() / n_total),
                        dev_part=float(dev_i[idx].sum() / n_total),
                    )
                )

    dec_df = pd.DataFrame(rows)
    dec_df.to_csv(O / "error_decomposition.csv", index=False)
    return dec_df


def main():
    t0 = time.perf_counter()
    base, frames = load_all_predictions()
    ws, mm = compute_model_metrics(frames)
    print("\n=== Overall Validation Metrics (2017–2019, N=94,671) ===", flush=True)
    cols = ["model", "mae", "rmse", "deviance", "bias", "calibration_ratio", "hit5", "hit10", "hit20", "lift10", "avg_best_epoch", "avg_stop_epoch"]
    print(mm[cols].to_string(index=False), flush=True)

    boot_df = compute_paired_bootstrap(ws)
    print("\n=== Key Paired Bootstrap Comparisons (Block = 13 weeks, 5,000 draws) ===", flush=True)
    sub_b = boot_df[
        (boot_df.block == 13)
        & (boot_df.comparison.isin(["ArmB_vs_ArmA", "ArmC_vs_ArmA", "ArmD_vs_ArmE", "ArmB_vs_ArmE", "ArmB_vs_XGB", "ArmE_vs_XGB"]))
        & (boot_df.metric.isin(["bias", "mae", "rmse", "deviance", "calibration_ratio", "hit10"]))
    ]
    print(sub_b[["comparison", "metric", "delta", "lower", "upper", "excludes_zero"]].to_string(index=False), flush=True)

    print("\n=== GPU Batch IRLS Calibration Regression (13-week Bootstrap) ===", flush=True)
    cal_df = compute_calibration_irls(frames)
    print(
        cal_df[["model", "intercept", "intercept_lower", "intercept_upper", "slope", "slope_lower", "slope_upper", "calibration_ratio"]].to_string(index=False),
        flush=True,
    )

    dec_df = compute_error_decomposition(base, frames)
    print("\n=== Zero vs Non-Zero Error Decomposition ===", flush=True)
    print(
        dec_df[dec_df.dim == "binary"][["model", "group", "prediction", "actual", "bias", "mae", "mae_part", "mse_part", "bias_part"]].to_string(index=False),
        flush=True,
    )
    print(f"\nEvaluation completed in {time.perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
