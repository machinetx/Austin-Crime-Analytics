"""Phase 9 Task 4: Evaluation, paired block Bootstrap, GPU IRLS calibration, and Phase 8C Moran/ACF closed-loop retest."""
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
sys.path.insert(0, str(RE / "phase8c"))
sys.path.insert(0, str(O))

from config import np, pd, spec
from threadpoolctl import threadpool_limits
import torch

import score as p8a_score
import solvers as p8b_solvers
from spatial import load_weights_npz
from moran import global_moran_batch
from temporal import compute_series_acf_pacf_lb, LAGS

P9_MODELS = [
    "xgb_s1_queen",
    "xgb_s1_knn6",
    "xgb_s1_dist",
    "xgb_s1_shuffled",
    "xgb_m1",
    "xgb_s1_m1",
    "poisson_s1_queen",
    "poisson_m1",
    "poisson_s1_m1",
    "mlp_pois_s0_ep20",
    "mlp_pois_s1_m1_ep20",
    "mlp_pois_s1_m1_2stage",
]
REF_MODELS = ["xgb_s0", "poisson_s0", "mlp_pois_arm_e"]
ALL_MODELS = [
    "xgb_s0", "xgb_s1_queen", "xgb_s1_knn6", "xgb_s1_dist", "xgb_s1_shuffled", "xgb_m1", "xgb_s1_m1",
    "poisson_s0", "poisson_s1_queen", "poisson_m1", "poisson_s1_m1",
    "mlp_pois_arm_e", "mlp_pois_s0_ep20", "mlp_pois_s1_m1_ep20", "mlp_pois_s1_m1_2stage",
]
LABELS = {
    "xgb_s0": "XGBoost (S0, Phase 8A)",
    "xgb_s1_queen": "XGB + S1 (Queen+1NN)",
    "xgb_s1_knn6": "XGB + S1 (KNN-6)",
    "xgb_s1_dist": "XGB + S1 (Dist Decay)",
    "xgb_s1_shuffled": "XGB + S1 (Shuffled NegCtrl)",
    "xgb_m1": "XGB + M1 (City Momentum)",
    "xgb_s1_m1": "XGB + S1 + M1",
    "poisson_s0": "Poisson GLM (S0, Phase 8A)",
    "poisson_s1_queen": "Poisson + S1 (Queen+1NN)",
    "poisson_m1": "Poisson + M1 (City Momentum)",
    "poisson_s1_m1": "Poisson + S1 + M1",
    "mlp_pois_arm_e": "MLP-Pois (Arm E, S0 ep8)",
    "mlp_pois_s0_ep20": "MLP-Pois (S0, ep20)",
    "mlp_pois_s1_m1_ep20": "MLP-Pois (S1+M1, ep20)",
    "mlp_pois_s1_m1_2stage": "MLP-Pois (S1+M1, 2-Stage)",
}


def _verify_align(g: pd.DataFrame, base: pd.DataFrame, name: str):
    assert len(g) == 94671, f"{name}: len={len(g)}"
    for k, j in [("geoid", "geoid"), ("week_start", "week_start"), ("actual_count", "target")]:
        np.testing.assert_array_equal(g[k].values, base[j].values)
    assert np.isfinite(g.predicted_count.values).all() and (g.predicted_count.values >= 0).all()
    assert not g.duplicated(spec.KEY).any()


def load_all_frames():
    base = pd.read_parquet(RE / "validation_baselines.parquet").sort_values(["week_start", "geoid"], ignore_index=True)
    p9 = pd.read_parquet(O / "validation_predictions.parquet")
    p8a = pd.read_parquet(RE / "phase8a" / "validation_predictions.parquet")
    p8d = pd.read_parquet(RE / "phase8d" / "validation_predictions.parquet")

    frames = {}
    for name in P9_MODELS:
        g = p9[p9.model == name].sort_values(["week_start", "geoid"], ignore_index=True)
        _verify_align(g, base, name)
        frames[name] = g

    for alias, src_df, src_name in [
        ("xgb_s0", p8a, "xgboost"),
        ("poisson_s0", p8a, "poisson"),
        ("mlp_pois_arm_e", p8d, "arm_e_pois_pois"),
    ]:
        g = src_df[src_df.model == src_name].sort_values(["week_start", "geoid"], ignore_index=True).copy()
        g["model"] = alias
        _verify_align(g, base, alias)
        frames[alias] = g

    return base, frames


def weekly_stats(df: pd.DataFrame) -> pd.DataFrame:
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
    r["calibration_ratio"] = arr("total").sum(-1) / arr("sum_pred").sum(-1)
    return r


def compute_metrics(frames: dict):
    manifest = pd.read_csv(O / "training_manifest.csv")
    ws_parts, model_rows, q_rows, y_rows = [], [], [], []
    for name in ALL_MODELS:
        df = frames[name]
        w = weekly_stats(df).assign(model=name)
        w["year"] = w.week_start.dt.year
        w["quarter"] = w.week_start.dt.to_period("Q").astype(str)
        ws_parts.append(w)

        row = dict(model=name, label=LABELS[name], n=int(w.n.sum()), **agg_metrics(w))
        if name in P9_MODELS:
            mf = manifest[manifest.model == name]
            row["total_seconds"] = float(mf.seconds.sum())
            row["peak_gpu_mb"] = float(mf.gpu_peak_mb.max())
            row["avg_best_epoch"] = float(mf.best_epoch.mean()) if "best_epoch" in mf and mf.best_epoch.notna().any() else np.nan
            row["avg_iterations"] = float(mf.iterations.mean()) if "iterations" in mf and mf.iterations.notna().any() else np.nan
        else:
            row["total_seconds"] = np.nan
            row["peak_gpu_mb"] = np.nan
            row["avg_best_epoch"] = np.nan
            row["avg_iterations"] = np.nan
        model_rows.append(row)

        for qr, g in w.groupby("quarter"):
            q_rows.append(dict(model=name, label=LABELS[name], quarter=str(qr), n=int(g.n.sum()), **agg_metrics(g)))
        for yr, g in w.groupby("year"):
            y_rows.append(dict(model=name, label=LABELS[name], year=int(yr), n=int(g.n.sum()), **agg_metrics(g)))

    ws = pd.concat(ws_parts, ignore_index=True)
    ws.to_csv(O / "weekly_statistics.csv", index=False)
    mm = pd.DataFrame(model_rows)
    mm.to_csv(O / "model_metrics.csv", index=False)
    pd.DataFrame(q_rows).to_csv(O / "quarterly_metrics.csv", index=False)
    pd.DataFrame(y_rows).to_csv(O / "annual_metrics.csv", index=False)
    return ws, mm


def compute_bootstrap(ws: pd.DataFrame):
    indices_npz = np.load(RE / "phase8a" / "indices.npz")
    comparisons = [
        ("XGB_S1_Queen_vs_S0", "xgb_s1_queen", "xgb_s0"),
        ("XGB_S1_KNN6_vs_S0", "xgb_s1_knn6", "xgb_s0"),
        ("XGB_S1_Dist_vs_S0", "xgb_s1_dist", "xgb_s0"),
        ("XGB_S1_Shuffled_vs_S0", "xgb_s1_shuffled", "xgb_s0"),
        ("XGB_S1_Queen_vs_Shuffled", "xgb_s1_queen", "xgb_s1_shuffled"),
        ("XGB_S1_KNN6_vs_Shuffled", "xgb_s1_knn6", "xgb_s1_shuffled"),
        ("XGB_S1_Dist_vs_Shuffled", "xgb_s1_dist", "xgb_s1_shuffled"),
        ("XGB_M1_vs_S0", "xgb_m1", "xgb_s0"),
        ("XGB_S1M1_vs_S0", "xgb_s1_m1", "xgb_s0"),
        ("XGB_S1M1_vs_S1_Queen", "xgb_s1_m1", "xgb_s1_queen"),
        ("XGB_S1M1_vs_M1", "xgb_s1_m1", "xgb_m1"),
        ("Pois_S1_vs_S0", "poisson_s1_queen", "poisson_s0"),
        ("Pois_M1_vs_S0", "poisson_m1", "poisson_s0"),
        ("Pois_S1M1_vs_S0", "poisson_s1_m1", "poisson_s0"),
        ("MLP_S0ep20_vs_ArmE", "mlp_pois_s0_ep20", "mlp_pois_arm_e"),
        ("MLP_S1M1_1st_vs_S0ep20", "mlp_pois_s1_m1_ep20", "mlp_pois_s0_ep20"),
        ("MLP_2Stage_vs_1Stage", "mlp_pois_s1_m1_2stage", "mlp_pois_s1_m1_ep20"),
        ("MLP_2Stage_vs_S0ep20", "mlp_pois_s1_m1_2stage", "mlp_pois_s0_ep20"),
        ("MLP_2Stage_vs_XGB_S1M1", "mlp_pois_s1_m1_2stage", "xgb_s1_m1"),
        ("MLP_2Stage_vs_XGB_S0", "mlp_pois_s1_m1_2stage", "xgb_s0"),
    ]
    target_metrics = ["mae", "rmse", "deviance", "bias", "calibration_ratio", "hit5", "hit10", "hit20", "lift10"]
    by_model = {m: g.sort_values("week_start").reset_index(drop=True) for m, g in ws.groupby("model")}

    rows = []
    for block in [13, 4, 26]:
        idx = indices_npz[str(block)].astype(np.int64)
        boot_cache = {m: agg_metrics(g, idx=idx) for m, g in by_model.items()}
        pt_cache = {m: agg_metrics(g) for m, g in by_model.items()}
        for cname, ma, mb in comparisons:
            for k in target_metrics:
                d_draws = boot_cache[ma][k] - boot_cache[mb][k]
                lo, hi = np.quantile(d_draws, [0.025, 0.975])
                pa, pb = float(pt_cache[ma][k]), float(pt_cache[mb][k])
                rows.append(
                    dict(
                        comparison=cname,
                        model_a=ma,
                        model_b=mb,
                        block=int(block),
                        metric=k,
                        draws=len(idx),
                        point_a=pa,
                        point_b=pb,
                        delta=pa - pb,
                        lower=float(lo),
                        upper=float(hi),
                        excludes_zero=bool(lo > 0.0 or hi < 0.0),
                    )
                )
    bdf = pd.DataFrame(rows)
    bdf.to_csv(O / "bootstrap_comparisons.csv", index=False)
    return bdf


def compute_calibration_irls(frames: dict):
    indices_npz = np.load(RE / "phase8a" / "indices.npz")
    idx13 = indices_npz["13"]
    w13 = np.stack([np.bincount(j, minlength=157) for j in idx13]).astype(float)

    cal_dir = O / "calibration_fits"
    cal_dir.mkdir(exist_ok=True)
    cal_models = [
        "xgb_s0", "xgb_s1_queen", "xgb_s1_shuffled", "xgb_m1", "xgb_s1_m1",
        "poisson_s0", "poisson_s1_m1",
        "mlp_pois_arm_e", "mlp_pois_s0_ep20", "mlp_pois_s1_m1_ep20", "mlp_pois_s1_m1_2stage",
    ]
    rows, checks = [], []
    rng = np.random.default_rng(42)

    with threadpool_limits(4):
        for name in cal_models:
            df = frames[name]
            y = df.actual_count.to_numpy(float)
            p = df.predicted_count.to_numpy(float)
            X = np.column_stack([np.ones(len(p)), np.log(np.maximum(p, 1e-6))])
            fit = p8b_solvers.solve(X, y, method="irls")
            assert fit["converged"], f"IRLS point fit failed for {name}"

            fpath = cal_dir / f"fits_{name}_13.parquet"
            if fpath.exists():
                bframe = pd.read_parquet(fpath)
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
                bframe = pd.DataFrame(brows)
                bframe["total_seconds"] = time.perf_counter() - t0
                bframe.to_parquet(fpath, index=False)
                print(f"  IRLS 13w CUDA {name:24s}: conv={bframe.converged.mean():.4f} sec={bframe.total_seconds.iloc[0]:.2f}", flush=True)

            assert len(bframe) == 5000 and bframe.converged.all()
            for j in rng.choice(5000, 2, replace=False):
                ref = p8b_solvers.solve(X, y, w13[j].repeat(603), method="irls")
                brow = bframe.iloc[j]
                err = float(max(abs(ref["beta"][0] - brow.intercept), abs(ref["beta"][1] - brow.slope)))
                assert ref["converged"] and err < 1e-7
                checks.append(dict(model=name, draw=int(j), max_beta_error=err))

            y_wk = y.reshape(157, 603).sum(1)
            p_wk = p.reshape(157, 603).sum(1)
            r_lo, r_hi = np.quantile((w13 @ y_wk) / (w13 @ p_wk), [0.025, 0.975])
            a_lo, a_hi = np.quantile(bframe.intercept.values, [0.025, 0.975])
            b_lo, b_hi = np.quantile(bframe.slope.values, [0.025, 0.975])
            rows.append(
                dict(
                    model=name,
                    label=LABELS[name],
                    intercept=float(fit["beta"][0]),
                    intercept_lower=float(a_lo),
                    intercept_upper=float(a_hi),
                    slope=float(fit["beta"][1]),
                    slope_lower=float(b_lo),
                    slope_upper=float(b_hi),
                    calibration_ratio=float(y.sum() / p.sum()),
                    ratio_lower=float(r_lo),
                    ratio_upper=float(r_hi),
                    boot_converged=int(bframe.converged.sum()),
                    boot_seconds=float(bframe.total_seconds.iloc[0]),
                )
            )
    cdf = pd.DataFrame(rows)
    cdf.to_csv(O / "calibration_metrics.csv", index=False)
    pd.DataFrame(checks).to_csv(O / "irls_spot_checks.csv", index=False)
    return cdf


def compute_residual_diagnostics(frames: dict):
    """Closed-loop Phase 8C retest: 157-week Global Moran's I (Phase 8C Queen) & Citywide Residual ACF."""
    _, W_queen, w_geoids, _ = load_weights_npz(RE / "phase8c" / "results" / "spatial_weights_queen.npz")
    idx13 = np.load(RE / "phase8a" / "indices.npz")["13"].astype(np.int64)

    diag_models = [
        "xgb_s0", "xgb_s1_queen", "xgb_s1_knn6", "xgb_s1_dist", "xgb_s1_shuffled", "xgb_m1", "xgb_s1_m1",
        "poisson_s0", "poisson_s1_queen", "poisson_m1", "poisson_s1_m1",
        "mlp_pois_arm_e", "mlp_pois_s0_ep20", "mlp_pois_s1_m1_ep20", "mlp_pois_s1_m1_2stage",
    ]
    rows = []
    moran_weekly = {}

    for name in diag_models:
        df = frames[name]
        # Verify GEOID ordering matches Phase 8C Queen weights
        g_order = df["geoid"].iloc[:603].astype(str).to_numpy()
        assert np.array_equal(g_order, w_geoids.astype(str).to_numpy())

        y = df.actual_count.to_numpy(float).reshape(157, 603).T  # (603, 157)
        p = df.predicted_count.to_numpy(float).reshape(157, 603).T
        raw_res = y - p  # Phase 8C convention: Actual - Predicted
        u = np.maximum(p, 1e-6)
        pearson_res = (y - u) / np.sqrt(u)

        m_raw = global_moran_batch(W_queen, raw_res, n_perm=999, seed=42, device="cuda")
        m_pea = global_moran_batch(W_queen, pearson_res, n_perm=999, seed=42, device="cuda")
        moran_weekly[(name, "raw")] = m_raw["I"]
        moran_weekly[(name, "pearson")] = m_pea["I"]

        lo_r, hi_r = np.quantile(m_raw["I"][idx13].mean(axis=1), [0.025, 0.975])
        lo_p, hi_p = np.quantile(m_pea["I"][idx13].mean(axis=1), [0.025, 0.975])

        # Citywide weekly sum of raw residuals (Phase 8C Tier-2 exact convention)
        city_raw = raw_res.sum(axis=0)  # (157,)
        acf_res = compute_series_acf_pacf_lb(city_raw, LAGS)

        row = dict(
            model=name,
            label=LABELS[name],
            moran_raw_mean=float(np.mean(m_raw["I"])),
            moran_raw_lower=float(lo_r),
            moran_raw_upper=float(hi_r),
            moran_raw_pct_sig05=float(np.mean(m_raw["p_pos"] < 0.05)),
            moran_pearson_mean=float(np.mean(m_pea["I"])),
            moran_pearson_lower=float(lo_p),
            moran_pearson_upper=float(hi_p),
            moran_pearson_pct_sig05=float(np.mean(m_pea["p_pos"] < 0.05)),
            city_acf_lag1=float(acf_res["acf"][1]),
            city_acf_lag2=float(acf_res["acf"][2]),
            city_acf_lag4=float(acf_res["acf"][4]),
            city_acf_lag8=float(acf_res["acf"][8]),
            city_acf_lag13=float(acf_res["acf"][13]),
            city_acf_lag26=float(acf_res["acf"][26]),
            city_acf_lag52=float(acf_res["acf"][52]),
            city_acf_p_lag1=float(acf_res["acf_p"][1]),
            city_acf_p_lag2=float(acf_res["acf_p"][2]),
            city_acf_p_lag4=float(acf_res["acf_p"][4]),
            city_acf_p_lag13=float(acf_res["acf_p"][13]),
            city_lb_p_lag4=float(acf_res["lb_p"][4]),
            city_lb_p_lag13=float(acf_res["lb_p"][13]),
        )
        rows.append(row)

    rdf = pd.DataFrame(rows)
    rdf.to_csv(O / "residual_diagnostics_comparison.csv", index=False)

    # Also save paired 13-week Bootstrap delta Moran's I for key pairs
    mpairs = [
        ("xgb_s1_queen", "xgb_s0"),
        ("xgb_s1_queen", "xgb_s1_shuffled"),
        ("xgb_m1", "xgb_s0"),
        ("xgb_s1_m1", "xgb_s0"),
        ("poisson_s1_m1", "poisson_s0"),
        ("mlp_pois_s1_m1_2stage", "mlp_pois_arm_e"),
        ("mlp_pois_s1_m1_2stage", "mlp_pois_s0_ep20"),
    ]
    mboot = []
    for rt in ["raw", "pearson"]:
        for ma, mb in mpairs:
            diff = moran_weekly[(ma, rt)] - moran_weekly[(mb, rt)]
            draws = diff[idx13].mean(axis=1)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            mboot.append(
                dict(
                    residual_type=rt,
                    model_a=ma,
                    model_b=mb,
                    delta_I=float(diff.mean()),
                    lower=float(lo),
                    upper=float(hi),
                    excludes_zero=bool(lo > 0 or hi < 0),
                )
            )
    pd.DataFrame(mboot).to_csv(O / "moran_paired_bootstrap.csv", index=False)
    return rdf, pd.DataFrame(mboot)


def main():
    t0 = time.perf_counter()
    base, frames = load_all_frames()
    ws, mm = compute_metrics(frames)
    print("\n=== Phase 9 Overall Validation Metrics (2017–2019, N=94,671) ===", flush=True)
    cols = ["model", "mae", "rmse", "deviance", "bias", "calibration_ratio", "hit5", "hit10", "hit20", "lift10"]
    print(mm[cols].to_string(index=False), flush=True)

    bdf = compute_bootstrap(ws)
    print("\n=== Key 13-Week Paired Bootstrap Comparisons ===", flush=True)
    key_comps = [
        "XGB_S1_Queen_vs_S0", "XGB_S1_Queen_vs_Shuffled", "XGB_M1_vs_S0", "XGB_S1M1_vs_S0",
        "Pois_S1M1_vs_S0", "MLP_2Stage_vs_1Stage", "MLP_2Stage_vs_S0ep20", "MLP_2Stage_vs_XGB_S1M1",
    ]
    sub = bdf[(bdf.block == 13) & bdf.comparison.isin(key_comps) & bdf.metric.isin(["rmse", "deviance", "bias", "mae", "hit10"])]
    print(sub[["comparison", "metric", "delta", "lower", "upper", "excludes_zero"]].to_string(index=False), flush=True)

    print("\n=== GPU Batch IRLS Calibration Regression (13-Week Block) ===", flush=True)
    cdf = compute_calibration_irls(frames)
    print(cdf[["model", "intercept", "intercept_lower", "intercept_upper", "slope", "slope_lower", "slope_upper", "calibration_ratio"]].to_string(index=False), flush=True)

    print("\n=== Phase 8C Closed-Loop Residual Diagnostics (Global Moran's I & Citywide ACF) ===", flush=True)
    rdf, mboot = compute_residual_diagnostics(frames)
    print(rdf[["model", "moran_raw_mean", "moran_pearson_mean", "city_acf_lag1", "city_acf_lag2", "city_acf_lag4", "city_acf_lag13", "city_lb_p_lag13"]].to_string(index=False), flush=True)
    print("\n=== Paired 13-Week Bootstrap Delta Global Moran's I ===", flush=True)
    print(mboot.to_string(index=False), flush=True)
    print(f"\nPhase 9 evaluation completed in {time.perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
