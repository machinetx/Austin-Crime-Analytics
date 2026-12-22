"""Phase 10A Main Pipeline:
  - Task 1.3: NB2 Simulation Study & statsmodels Cross-Check (Observed Newton vs Fisher Scoring)
  - Task 3.1: 12-Quarter Rolling NB2-GLM (S1+M1) with both Observed Newton & Fisher Scoring
  - Task 3.2: Leak-Free Historical Expanding-Window OOF XGBoost (2015Q1-2019Q2 -> results/xgb_historical_oof.parquet)
  - Task 3.3: Fixed-mean XGB-Poisson, XGB-Global NB (OOF 52w / OOF Full / In-sample Full / In-sample 52w)
  - Task 3.4: Unified Discrete Probabilistic Evaluation + Paired Moving-Block Bootstrap (phase8a/indices.npz)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    OMP_NUM_THREADS="6",
    MKL_NUM_THREADS="6",
    OPENBLAS_NUM_THREADS="6",
    PYTHONDONTWRITEBYTECODE="1",
)

O = Path(__file__).resolve().parent
RE = O.parent
sys.path.insert(0, str(RE))
sys.path.insert(0, str(RE / "phase8a"))
sys.path.insert(0, str(RE / "phase9"))
sys.path.insert(0, str(O))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import xgboost

from config import SEED, spec
import train as p8a_train
from weights_p9 import load_p9_weights
from features_p9 import M1_COLS, S1_COLS, build_m1_features, build_s1_features
from train_p9 import CFG as P9_CFG, S0_TREE_COLS, assemble_matrix, glm_design

import nb_solver as nbs
import prob_metrics as pm

RESULTS_DIR = O / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PRIMARY_W = "W_dist_decay"
L2_MEAN_GLM = float(P9_CFG["alpha"])  # 0.1, identical to Phase 9 Poisson GLM


def _full_rank_subset(X_raw: np.ndarray, col_names: list[str], tol: float = 1e-8) -> tuple[np.ndarray, list[str]]:
    """Standardize continuous features and extract a strictly full-rank subset with leading intercept."""
    std = X_raw.std(axis=0)
    keep = std > 1e-10
    X_nz = (X_raw[:, keep] - X_raw[:, keep].mean(axis=0)) / std[keep]
    names_nz = [c for c, k in zip(col_names, keep) if k]

    # Greedy QR / Gram-Schmidt rank selection so [1, X_sub] is well-conditioned for unregularized statsmodels
    X_with_int = np.column_stack([np.ones(len(X_nz), dtype=np.float64), X_nz])
    Q, R = np.linalg.qr(X_with_int, mode="reduced")
    diag_r = np.abs(np.diag(R))
    valid = [0] + [i for i in range(1, X_with_int.shape[1]) if diag_r[i] > tol * diag_r[0]]
    X_sub = X_with_int[:, valid]
    kept_names = ["intercept"] + [names_nz[i - 1] for i in valid[1:]]
    assert np.linalg.matrix_rank(X_sub) == X_sub.shape[1]
    return X_sub, kept_names


def run_task1_simulation_and_benchmark(d: pd.DataFrame, s1_dist: pd.DataFrame, m1_df: pd.DataFrame):
    """Task 1.3: Simulation study (alpha_true=0.5, R=50) + statsmodels cross-check on synthetic & 2 real quarters."""
    print("\n=== Task 1.3A: NB2 Simulation Study (R=50, N=5000, p=6, alpha_true=0.5) ===", flush=True)
    n_rep = 50
    n_sim = 5000
    p_sim = 6
    alpha_true = 0.5
    _, _, beta_true, _ = nbs.simulate_nb2_dataset(n=100, p=p_sim, alpha_true=alpha_true, seed=42)

    betas_hat = np.zeros((n_rep, p_sim), dtype=np.float64)
    ses_beta = np.zeros((n_rep, p_sim), dtype=np.float64)
    alphas_hat = np.zeros(n_rep, dtype=np.float64)
    ses_alpha = np.zeros(n_rep, dtype=np.float64)
    cov_beta = np.zeros((n_rep, p_sim), dtype=bool)
    cov_alpha = np.zeros(n_rep, dtype=bool)

    for r in range(n_rep):
        X, y, bt, at = nbs.simulate_nb2_dataset(n=n_sim, p=p_sim, alpha_true=alpha_true, seed=1000 + r)
        fit = nbs.solve_nb2(X, y, kernel="newton", l2_mean=0.0)
        assert fit["converged"], f"Sim rep {r} did not converge"
        betas_hat[r] = fit["beta"]
        ses_beta[r] = fit["se_beta"]
        alphas_hat[r] = fit["alpha"]
        ses_alpha[r] = fit["se_alpha"]
        cov_beta[r] = np.abs(fit["beta"] - bt) <= 1.959963984540054 * fit["se_beta"]
        cov_alpha[r] = abs(fit["alpha"] - at) <= 1.959963984540054 * fit["se_alpha"]

    sim_rows = []
    for j in range(p_sim):
        est = betas_hat[:, j]
        sim_rows.append(
            dict(
                parameter=f"beta_{j}",
                true_value=float(beta_true[j]),
                mean_est=float(est.mean()),
                bias=float(est.mean() - beta_true[j]),
                rmse=float(np.sqrt(np.mean((est - beta_true[j]) ** 2))),
                empirical_sd=float(est.std(ddof=1)),
                mean_se=float(ses_beta[:, j].mean()),
                ci95_coverage=float(cov_beta[:, j].mean()),
                n_replications=n_rep,
                n_samples=n_sim,
            )
        )
    sim_rows.append(
        dict(
            parameter="alpha",
            true_value=float(alpha_true),
            mean_est=float(alphas_hat.mean()),
            bias=float(alphas_hat.mean() - alpha_true),
            rmse=float(np.sqrt(np.mean((alphas_hat - alpha_true) ** 2))),
            empirical_sd=float(alphas_hat.std(ddof=1)),
            mean_se=float(ses_alpha.mean()),
            ci95_coverage=float(cov_alpha.mean()),
            n_replications=n_rep,
            n_samples=n_sim,
        )
    )
    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(O / "simulation_glm_results.csv", index=False)
    print(sim_df[["parameter", "true_value", "mean_est", "bias", "rmse", "mean_se", "ci95_coverage"]].to_string(index=False), flush=True)

    # Also test Poisson boundary (alpha_true = 0) recovery
    X_p0, y_p0, _, _ = nbs.simulate_nb2_dataset(n=4000, p=6, alpha_true=0.0, seed=777)
    fit_p0 = nbs.solve_nb2(X_p0, y_p0, kernel="newton", l2_mean=0.0)
    print(f"  Poisson boundary check (alpha_true=0.0): alpha_hat={fit_p0['alpha']:.6e}, converged={fit_p0['converged']}", flush=True)

    print("\n=== Task 1.3B: Solver Benchmark (Observed Newton vs Fisher Scoring vs statsmodels, lambda=0) ===", flush=True)
    # Build datasets: (1) Synthetic N=10000 p=6 alpha=0.5, (2) Real 2017Q1 (unreg full-rank 20 core features), (3) Real 2019Q1
    # Use 20 representative non-collinear S0+S1+M1 features for fast & ultra-precise statsmodels reference on ~350k-440k rows
    bench_feats = [
        "total_lag_1", "total_lag_2", "total_lag_4", "total_rolling_mean_4",
        "total_rolling_mean_13", "total_rolling_mean_52", "total_rolling_std_13",
        "theft_lag_1", "burglary_lag_1", "auto_theft_lag_1", "robbery_lag_1",
        "s1_nbr_lag1", "s1_nbr_roll4", "s1_nbr_roll52", "s1_contrast_roll4", "s1_nbr_std13",
        "m1_city_lag1", "m1_city_roll4", "m1_city_ratio_4_52", "m1_scaled_roll52_by_4",
    ]

    datasets = []
    X_syn, y_syn, _, _ = nbs.simulate_nb2_dataset(n=10000, p=6, alpha_true=0.5, seed=42)
    datasets.append(("synthetic_nb2_n10k", X_syn, y_syn))

    for q_target in ["2017Q1", "2019Q1"]:
        for q, b, a, _, _ in p8a_train.splits(d):
            if q == q_target:
                ax = assemble_matrix(a, S0_TREE_COLS, s1_dist, m1_df)[bench_feats]
                X_q, kept = _full_rank_subset(glm_design(ax), bench_feats)
                y_q = a["target"].to_numpy(dtype=np.float64)
                datasets.append((f"real_{q_target}_20feat", X_q, y_q))
                break

    bench_rows = []
    trace_rows = []

    for dname, X_b, y_b in datasets:
        fit_n = nbs.solve_nb2(X_b, y_b, kernel="newton", l2_mean=0.0, record_trace=True)
        fit_f = nbs.solve_nb2(X_b, y_b, kernel="fisher", l2_mean=0.0, record_trace=True)
        fit_sm = nbs.fit_statsmodels_nb2(X_b, y_b)

        # Also record fixed-alpha pure kernel convergence trajectories from identical init (beta=log(mean(y)), alpha=alpha_hat)
        fit_n_fix = nbs.solve_nb2(X_b, y_b, kernel="newton", l2_mean=0.0, alpha_fixed=fit_n["alpha"], record_trace=True)
        fit_f_fix = nbs.solve_nb2(X_b, y_b, kernel="fisher", l2_mean=0.0, alpha_fixed=fit_n["alpha"], record_trace=True)

        for mode_label, k_name, tr_list, ll_star in [
            ("joint_profile", "Observed Newton", fit_n["trace"], fit_n["ll"]),
            ("joint_profile", "Fisher Scoring", fit_f["trace"], fit_n["ll"]),
            ("fixed_alpha", "Observed Newton", fit_n_fix["trace"], fit_n_fix["ll"]),
            ("fixed_alpha", "Fisher Scoring", fit_f_fix["trace"], fit_n_fix["ll"]),
        ]:
            for step_idx, rec in enumerate(tr_list, start=1):
                trace_rows.append(
                    dict(
                        dataset=dname,
                        mode=mode_label,
                        kernel=k_name,
                        cum_iter=step_idx,
                        outer_iter=rec["outer_iter"],
                        inner_iter=rec["inner_iter"],
                        alpha=rec["alpha"],
                        ll=rec["ll"],
                        ll_gap=max(ll_star - rec["ll"], 1e-16),
                        grad_inf=rec["grad_inf"],
                        step_inf=rec["step_inf"],
                        backtracks_step=rec["backtracks_step"],
                    )
                )

        for solver_name, fit in [
            ("Observed Newton", fit_n),
            ("Fisher Scoring", fit_f),
            ("statsmodels NB2", fit_sm),
        ]:
            max_beta_vs_sm = float(np.max(np.abs(fit["beta"] - fit_sm["beta"])))
            alpha_vs_sm = float(abs(fit["alpha"] - fit_sm["alpha"]))
            ll_vs_sm = float(abs(fit["ll"] - fit_sm["ll"]))
            max_beta_vs_newton = float(np.max(np.abs(fit["beta"] - fit_n["beta"])))
            alpha_vs_newton = float(abs(fit["alpha"] - fit_n["alpha"]))
            ll_vs_newton = float(abs(fit["ll"] - fit_n["ll"]))
            bench_rows.append(
                dict(
                    dataset=dname,
                    n_samples=int(X_b.shape[0]),
                    n_params=int(X_b.shape[1]),
                    solver=solver_name,
                    alpha_hat=float(fit["alpha"]),
                    loglik=float(fit["ll"]),
                    max_beta_err_vs_sm=max_beta_vs_sm,
                    alpha_err_vs_sm=alpha_vs_sm,
                    ll_err_vs_sm=ll_vs_sm,
                    max_beta_err_vs_newton=max_beta_vs_newton,
                    alpha_err_vs_newton=alpha_vs_newton,
                    ll_err_vs_newton=ll_vs_newton,
                    outer_iterations=int(fit.get("outer_iterations", -1)),
                    inner_iterations=int(fit.get("inner_iterations", fit.get("iterations", -1))),
                    fixed_alpha_iters=int(fit_n_fix["inner_iterations"] if solver_name == "Observed Newton" else (fit_f_fix["inner_iterations"] if solver_name == "Fisher Scoring" else -1)),
                    backtracks=int(fit.get("backtracks", -1)),
                    fixed_alpha_backtracks=int(fit_n_fix["backtracks"] if solver_name == "Observed Newton" else (fit_f_fix["backtracks"] if solver_name == "Fisher Scoring" else -1)),
                    seconds=float(fit["seconds"]),
                    converged=bool(fit["converged"]),
                )
            )

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(O / "solver_benchmark.csv", index=False)
    pd.DataFrame(trace_rows).to_csv(O / "solver_convergence_traces.csv", index=False)
    print(
        bench_df[
            ["dataset", "solver", "alpha_hat", "max_beta_err_vs_sm", "alpha_err_vs_sm", "ll_err_vs_sm", "inner_iterations", "fixed_alpha_iters", "backtracks", "seconds"]
        ].to_string(index=False),
        flush=True,
    )
    return sim_df, bench_df


def run_task3_nb2_glm(d: pd.DataFrame, s1_dist: pd.DataFrame, m1_df: pd.DataFrame, reuse_quarters: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3.1: 12-quarter rolling NB2-GLM (S1+M1) with both Observed Newton & Fisher Scoring."""
    nb_pred_cache = RESULTS_DIR / "nb_glm_predictions.parquet"
    q_csv = O / "nb_glm_quarters.csv"
    if reuse_quarters and nb_pred_cache.exists() and q_csv.exists():
        print("\n=== Task 3.1: Reusing cached NB2-GLM (S1+M1) quarters & predictions ===", flush=True)
        return pd.read_csv(q_csv), pd.read_parquet(nb_pred_cache)

    skip_fisher = bool(reuse_quarters and q_csv.exists())
    q_existing = pd.read_csv(q_csv).set_index("quarter") if skip_fisher else None
    print(f"\n=== Task 3.1: 12-Quarter Rolling NB2-GLM (S1+M1, 75 feats + 603 CBG + intercept, l2_mean={L2_MEAN_GLM}) ===", flush=True)
    q_rows = []
    pred_parts = []

    with threadpool_limits(6):
        for q, b, a, _, _ in p8a_train.splits(d):
            fit_t = b["forecast_origin_local"].min()
            ax = assemble_matrix(a, S0_TREE_COLS, s1_dist, m1_df)
            bx = assemble_matrix(b, S0_TREE_COLS, s1_dist, m1_df)

            sc = StandardScaler()
            X_tr = np.ascontiguousarray(sc.fit_transform(glm_design(ax)), dtype=np.float64)
            X_te = np.ascontiguousarray(sc.transform(glm_design(bx)), dtype=np.float64)
            ids = pd.Index(sorted(a["geoid"].unique()))
            g_tr = ids.get_indexer(a["geoid"]).astype(np.int64)
            g_te = ids.get_indexer(b["geoid"]).astype(np.int64)
            assert min(g_tr) >= 0 and min(g_te) >= 0 and len(ids) == 603
            y_tr = a["target"].to_numpy(dtype=np.float64)

            total_dim = X_tr.shape[1] + len(ids) + 1
            pen_mask = np.ones(total_dim, dtype=np.float64)
            pen_mask[-1] = 0.0  # unpenalized intercept, identical to Phase 9 fit_poisson_glm

            fit_n = nbs.solve_nb2(
                X_tr, y_tr, kernel="newton", l2_mean=L2_MEAN_GLM, pen_mask=pen_mask,
                group_ids=g_tr, n_groups=len(ids), add_intercept=True,
                tol_grad=1e-7, tol_param=1e-8, tol_ll=1e-10,
            )
            assert fit_n["converged"], f"NB2-GLM Newton failed to converge in {q}"
            mu_n = nbs.nb2_predict(X_te, fit_n["beta"], group_ids=g_te, n_groups=len(ids), add_intercept=True)

            if skip_fisher:
                assert abs(fit_n["alpha"] - float(q_existing.loc[q, "alpha_newton"])) < 1e-8
                print(f"  {q} alpha={fit_n['alpha']:.5f} (reused Fisher log; Newton {fit_n['seconds']:.2f}s)", flush=True)
            else:
                fit_f = nbs.solve_nb2(
                    X_tr, y_tr, kernel="fisher", l2_mean=L2_MEAN_GLM, pen_mask=pen_mask,
                    group_ids=g_tr, n_groups=len(ids), add_intercept=True,
                    tol_grad=1e-7, tol_param=1e-8, tol_ll=1e-10,
                )
                assert fit_f["converged"], f"NB2-GLM Fisher failed to converge in {q}"
                mu_f = nbs.nb2_predict(X_te, fit_f["beta"], group_ids=g_te, n_groups=len(ids), add_intercept=True)

                max_beta_diff = float(np.max(np.abs(fit_n["beta"] - fit_f["beta"])))
                alpha_diff = float(abs(fit_n["alpha"] - fit_f["alpha"]))
                max_mu_diff = float(np.max(np.abs(mu_n - mu_f)))
                ll_diff = float(abs(fit_n["ll"] - fit_f["ll"]))

                q_rows.append(
                    dict(
                        quarter=q,
                        fit_date=str(fit_t),
                        n_train=int(len(a)),
                        n_test=int(len(b)),
                        n_features=int(X_tr.shape[1]),
                        n_params=int(total_dim),
                        l2_mean=L2_MEAN_GLM,
                        alpha_newton=float(fit_n["alpha"]),
                        alpha_fisher=float(fit_f["alpha"]),
                        alpha_diff=alpha_diff,
                        max_beta_diff=max_beta_diff,
                        max_mu_diff=max_mu_diff,
                        ll_newton=float(fit_n["ll"]),
                        ll_fisher=float(fit_f["ll"]),
                        ll_diff=ll_diff,
                        outer_iter_newton=int(fit_n["outer_iterations"]),
                        inner_iter_newton=int(fit_n["inner_iterations"]),
                        backtracks_newton=int(fit_n["backtracks"]),
                        seconds_newton=float(fit_n["seconds"]),
                        grad_beta_newton=float(fit_n["grad_beta_inf"]),
                        outer_iter_fisher=int(fit_f["outer_iterations"]),
                        inner_iter_fisher=int(fit_f["inner_iterations"]),
                        backtracks_fisher=int(fit_f["backtracks"]),
                        seconds_fisher=float(fit_f["seconds"]),
                        grad_beta_fisher=float(fit_f["grad_beta_inf"]),
                        converged_newton=bool(fit_n["converged"]),
                        converged_fisher=bool(fit_f["converged"]),
                    )
                )
                print(
                    f"  {q} alpha={fit_n['alpha']:.5f} (diff={alpha_diff:.2e}, dBeta={max_beta_diff:.2e}) | "
                    f"Newton: {fit_n['outer_iterations']}o/{fit_n['inner_iterations']}i/{fit_n['backtracks']}bt ({fit_n['seconds']:.2f}s) | "
                    f"Fisher: {fit_f['outer_iterations']}o/{fit_f['inner_iterations']}i/{fit_f['backtracks']}bt ({fit_f['seconds']:.2f}s)",
                    flush=True,
                )

            out = b[spec.KEY + ["target", "forecast_origin_local", "usable_from_local"]].copy()
            out = out.rename(columns={"forecast_origin_local": "forecast_origin", "target": "actual_count"})
            out = out.assign(
                model="nb2_glm_s1_m1",
                model_label="NB2-GLM (S1+M1)",
                distribution="nb2",
                refit_quarter=q,
                training_cutoff=fit_t,
                predicted_count=mu_n.astype(np.float64),
                alpha=float(fit_n["alpha"]),
            )
            pred_parts.append(out)

    if skip_fisher:
        q_df = pd.read_csv(q_csv)
    else:
        q_df = pd.DataFrame(q_rows)
        q_df.to_csv(q_csv, index=False)
    nb_pred = pd.concat(pred_parts, ignore_index=True).sort_values(["week_start", "geoid"], ignore_index=True)
    assert len(nb_pred) == 94671
    nb_pred.to_parquet(nb_pred_cache, index=False)
    return q_df, nb_pred


def run_task3_xgb_historical_oof(d: pd.DataFrame, s1_dist: pd.DataFrame, m1_df: pd.DataFrame, reuse_existing: bool = False) -> pd.DataFrame:
    """Task 3.2: Leak-free historical expanding-window OOF XGBoost (2015Q1-2019Q2)."""
    oof_path = RESULTS_DIR / "xgb_historical_oof.parquet"
    if reuse_existing and oof_path.exists():
        print("\n=== Task 3.2: Reusing cached xgb_historical_oof.parquet (ensuring America/Chicago tz) ===", flush=True)
        oof_df = pd.read_parquet(oof_path).sort_values(["week_start", "geoid"], ignore_index=True)
        if oof_df["usable_from_local"].dt.tz is None:
            # Restore exact tz-aware usable_from_local directly from panel d
            ref_u = d[["week_start", "geoid", "usable_from_local"]].copy()
            ref_u["geoid"] = ref_u["geoid"].astype(str)
            oof_df = oof_df.drop(columns=["usable_from_local"]).merge(ref_u, on=["week_start", "geoid"], how="left", validate="1:1")
            assert oof_df["usable_from_local"].notna().all() and oof_df["usable_from_local"].dt.tz is not None
            oof_df.to_parquet(oof_path, index=False)
        return oof_df

    print("\n=== Task 3.2: Historical Expanding-Window OOF XGBoost (2015Q1-2019Q2) ===", flush=True)
    t0 = time.perf_counter()

    # Exact quarters from 2015Q1 through 2019Q2 (18 quarters)
    q_series = d["week_start"].dt.to_period("Q")
    target_quarters = [
        f"{yr}Q{qt}"
        for yr in range(2015, 2020)
        for qt in range(1, 5)
        if not (yr == 2019 and qt > 2)
    ]
    assert target_quarters[0] == "2015Q1" and target_quarters[-1] == "2019Q2" and len(target_quarters) == 18

    oof_parts = []
    with threadpool_limits(6):
        for q_str in target_quarters:
            b = d[q_series == pd.Period(q_str, freq="Q")]
            assert len(b) > 0, f"Empty quarter {q_str}"
            t_start = b["week_start"].min()
            fit_origin = b["forecast_origin_local"].min()
            a = spec.training_rows(d, t_start)
            assert len(a) > 0
            assert a["usable_from_local"].max() <= fit_origin, f"Maturity leakage in OOF {q_str}"

            ax = assemble_matrix(a, S0_TREE_COLS, s1_dist, m1_df)
            bx = assemble_matrix(b, S0_TREE_COLS, s1_dist, m1_df)
            model = xgboost.XGBRegressor(**P9_CFG["xgb"]).fit(ax, a["target"])
            mu_oof = np.asarray(model.predict(bx), dtype=np.float64)
            assert np.isfinite(mu_oof).all() and float(np.min(mu_oof)) > 0.0

            part = pd.DataFrame(
                dict(
                    week_start=b["week_start"].reset_index(drop=True),
                    geoid=b["geoid"].astype(str).reset_index(drop=True),
                    y_true=b["target"].to_numpy(dtype=np.int32),
                    mu_oof=mu_oof,
                    usable_from_local=b["usable_from_local"].reset_index(drop=True),
                    oof_quarter=q_str,
                    fit_origin_local=fit_origin,
                    n_train=int(len(a)),
                    last_train_usable_local=a["usable_from_local"].max(),
                )
            )
            oof_parts.append(part)
            print(
                f"  OOF {q_str}: n_train={len(a):6d}, n_oof={len(b):4d}, "
                f"last_train_usable={str(a['usable_from_local'].max())[:10]}, fit={str(fit_origin)[:10]}",
                flush=True,
            )

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["week_start", "geoid"], ignore_index=True)
    # Verify exact consistency with Phase 9 xgb_s1_m1 on overlapping quarters 2017Q1-2019Q2
    p9_preds = pd.read_parquet(RE / "phase9" / "validation_predictions.parquet")
    p9_xgb = p9_preds[p9_preds["model"] == "xgb_s1_m1"].sort_values(["week_start", "geoid"], ignore_index=True)
    ov_oof = oof_df[oof_df["week_start"] >= pd.Timestamp("2017-01-02")].sort_values(["week_start", "geoid"], ignore_index=True)
    ov_p9 = p9_xgb[p9_xgb["week_start"].isin(ov_oof["week_start"].unique())].sort_values(["week_start", "geoid"], ignore_index=True)
    assert len(ov_oof) == len(ov_p9)
    max_ov_diff = float(np.max(np.abs(ov_oof["mu_oof"].to_numpy() - ov_p9["predicted_count"].to_numpy())))
    print(f"  Overlap check (2017Q1-2019Q2 vs Phase 9 xgb_s1_m1): max |mu_oof - mu_p9| = {max_ov_diff:.3e}", flush=True)
    assert max_ov_diff < 1e-5, f"OOF mismatch with Phase 9 xgb_s1_m1: {max_ov_diff}"

    oof_df.to_parquet(oof_path, index=False)
    print(
        f"  Saved {oof_path.name} ({len(oof_df):,} rows, {oof_df['week_start'].nunique()} weeks, "
        f"{str(oof_df['week_start'].min())[:10]}..{str(oof_df['week_start'].max())[:10]}) in {time.perf_counter()-t0:.2f}s.",
        flush=True,
    )
    return oof_df


def run_task3_xgb_global_nb_alphas(
    d: pd.DataFrame,
    s1_dist: pd.DataFrame,
    m1_df: pd.DataFrame,
    oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Task 3.3: Estimate quarterly global alpha for XGB via OOF (52w primary & full sensitivity) vs In-sample."""
    print("\n=== Task 3.3: Estimating Quarterly Dispersion alpha (OOF 52w / OOF Full vs In-sample) ===", flush=True)
    rows = []

    for q, b, a, _, _ in p8a_train.splits(d):
        fit_date_q = b["forecast_origin_local"].min()

        # 1. Leak-free OOF slice: strictly usable_from_local <= fit_date_q
        oof_elig = oof_df[oof_df["usable_from_local"] <= fit_date_q].sort_values(["week_start", "geoid"])
        assert len(oof_elig) > 0
        assert oof_elig["usable_from_local"].max() <= fit_date_q
        assert oof_elig["week_start"].max() < b["week_start"].min()

        elig_weeks = np.sort(oof_elig["week_start"].unique())
        assert len(elig_weeks) >= 52, f"{q}: only {len(elig_weeks)} mature OOF weeks available"
        last52_weeks = elig_weeks[-52:]
        oof_52 = oof_elig[oof_elig["week_start"].isin(last52_weeks)]
        assert len(oof_52) == 52 * 603

        res_oof_52 = nbs.solve_alpha_profile(oof_52["y_true"].to_numpy(float), oof_52["mu_oof"].to_numpy(float))
        res_oof_full = nbs.solve_alpha_profile(oof_elig["y_true"].to_numpy(float), oof_elig["mu_oof"].to_numpy(float))

        # 2. In-sample diagnostic control: load exact Phase 9 saved XGBoost model for quarter q
        model_path = RE / "phase9" / "runs" / q / "xgb_s1_m1" / "model.ubj"
        assert model_path.exists(), f"Missing Phase 9 XGB model: {model_path}"
        xgb_m = xgboost.XGBRegressor()
        xgb_m.load_model(model_path)
        ax = assemble_matrix(a, S0_TREE_COLS, s1_dist, m1_df)
        mu_in_full = np.asarray(xgb_m.predict(ax), dtype=np.float64)
        y_in_full = a["target"].to_numpy(dtype=np.float64)

        res_in_full = nbs.solve_alpha_profile(y_in_full, mu_in_full)

        # Matched 52-week window in-sample (exact same 52 mature weeks as OOF-52w!)
        mask_52 = a["week_start"].isin(last52_weeks).to_numpy()
        assert int(mask_52.sum()) == 52 * 603
        res_in_52 = nbs.solve_alpha_profile(y_in_full[mask_52], mu_in_full[mask_52])

        # Also compute empirical overdispersion ratio Var(y - mu) / E[mu^2] diagnostics
        a_oof = float(res_oof_52["alpha"])
        a_oof_full = float(res_oof_full["alpha"])
        a_in_full = float(res_in_full["alpha"])
        a_in_52 = float(res_in_52["alpha"])

        rows.append(
            dict(
                quarter=q,
                fit_date=str(fit_date_q),
                oof_52_n=int(len(oof_52)),
                oof_52_start=str(pd.Timestamp(last52_weeks[0]).date()),
                oof_52_end=str(pd.Timestamp(last52_weeks[-1]).date()),
                oof_52_max_usable=str(oof_52["usable_from_local"].max()),
                oof_full_n=int(len(oof_elig)),
                oof_full_weeks=int(len(elig_weeks)),
                train_full_n=int(len(a)),
                alpha_oof_52w=a_oof,
                alpha_oof_full=a_oof_full,
                alpha_insample_full=a_in_full,
                alpha_insample_52w=a_in_52,
                ratio_in_full_to_oof52=a_in_full / max(a_oof, 1e-12),
                ratio_in_52w_to_oof52=a_in_52 / max(a_oof, 1e-12),
                underest_pct_in_full=(1.0 - a_in_full / max(a_oof, 1e-12)) * 100.0,
                underest_pct_in_52w=(1.0 - a_in_52 / max(a_oof, 1e-12)) * 100.0,
                oof_52_ll=float(res_oof_52["ll"]),
                in_52_ll=float(res_in_52["ll"]),
                oof_52_converged=bool(res_oof_52["converged"]),
                in_full_converged=bool(res_in_full["converged"]),
            )
        )
        print(
            f"  {q}: alpha_OOF(52w)={a_oof:.5f} | alpha_OOF(full,{len(elig_weeks):3d}w)={a_oof_full:.5f} | "
            f"alpha_In(52w)={a_in_52:.5f} (-{(1-a_in_52/a_oof)*100:4.1f}%) | "
            f"alpha_In(full)={a_in_full:.5f} (-{(1-a_in_full/a_oof)*100:4.1f}%)",
            flush=True,
        )

    adf = pd.DataFrame(rows)
    adf.to_csv(O / "xgb_alpha_oof_vs_insample.csv", index=False)
    return adf


def run_task3_probabilistic_evaluation(
    d: pd.DataFrame,
    nb_pred: pd.DataFrame,
    alpha_df: pd.DataFrame,
):
    """Task 3.4: Unified probabilistic evaluation across Phase 9 + Phase 10A models + Paired Block Bootstrap."""
    print("\n=== Task 3.4: Unified Discrete Probabilistic Evaluation (N=94,671) ===", flush=True)
    base = pd.read_parquet(RE / "validation_baselines.parquet").sort_values(["week_start", "geoid"], ignore_index=True)
    p9 = pd.read_parquet(RE / "phase9" / "validation_predictions.parquet")

    # Historical As-of intensity for zero calibration breakdown
    val_d = d[d["week_start"] >= spec.VALIDATION_START].sort_values(["week_start", "geoid"], ignore_index=True)
    assert len(val_d) == 94671
    np.testing.assert_array_equal(val_d["geoid"].to_numpy(), base["geoid"].to_numpy())
    np.testing.assert_array_equal(val_d["week_start"].to_numpy(), base["week_start"].to_numpy())
    intensity_vec = val_d["total_rolling_mean_52"].to_numpy(dtype=np.float64)

    def _get_p9(model_name: str, new_name: str, new_label: str, dist: str = "poisson", alpha_map: dict | None = None) -> pd.DataFrame:
        g = p9[p9["model"] == model_name].sort_values(["week_start", "geoid"], ignore_index=True).copy()
        assert len(g) == 94671
        for k, j in [("geoid", "geoid"), ("week_start", "week_start"), ("actual_count", "target")]:
            np.testing.assert_array_equal(g[k].values, base[j].values)
        out = g[["week_start", "geoid", "actual_count", "forecast_origin", "usable_from_local", "refit_quarter", "training_cutoff", "predicted_count"]].copy()
        out["model"] = new_name
        out["model_label"] = new_label
        out["distribution"] = dist
        if alpha_map is None:
            out["alpha"] = 0.0
        else:
            out["alpha"] = out["refit_quarter"].map(alpha_map).astype(np.float64)
            assert out["alpha"].notna().all() and (out["alpha"] > 0).all()
        return out

    map_oof_52 = dict(zip(alpha_df["quarter"], alpha_df["alpha_oof_52w"]))
    map_oof_full = dict(zip(alpha_df["quarter"], alpha_df["alpha_oof_full"]))
    map_in_full = dict(zip(alpha_df["quarter"], alpha_df["alpha_insample_full"]))
    map_in_52 = dict(zip(alpha_df["quarter"], alpha_df["alpha_insample_52w"]))

    model_frames = [
        _get_p9("poisson_s1_m1", "poisson_s1_m1", "Poisson + S1 + M1", "poisson", None),
        nb_pred[["week_start", "geoid", "actual_count", "forecast_origin", "usable_from_local", "refit_quarter", "training_cutoff", "predicted_count", "model", "model_label", "distribution", "alpha"]].copy(),
        _get_p9("mlp_pois_s1_m1_2stage", "mlp_pois_s1_m1_2stage", "MLP-Pois (S1+M1, 2-Stage)", "poisson", None),
        _get_p9("xgb_s1_m1", "xgb_poisson", "XGB-Poisson (S1+M1)", "poisson", None),
        _get_p9("xgb_s1_m1", "xgb_global_nb_insample", "XGB-Global NB (In-sample)", "nb2", map_in_full),
        _get_p9("xgb_s1_m1", "xgb_global_nb_insample_52w", "XGB-Global NB (In-sample 52w)", "nb2", map_in_52),
        _get_p9("xgb_s1_m1", "xgb_global_nb_oof", "XGB-Global NB (OOF 52w)", "nb2", map_oof_52),
        _get_p9("xgb_s1_m1", "xgb_global_nb_oof_full", "XGB-Global NB (OOF Full)", "nb2", map_oof_full),
    ]

    # Save consolidated validation_predictions_p10a.parquet
    all_preds = pd.concat(model_frames, ignore_index=True)
    all_preds.to_parquet(O / "validation_predictions_p10a.parquet", index=False)

    metric_rows = []
    pit_rows = []
    pit_sens_rows = []
    zero_strat_parts = []
    weekly_by_model = {}

    for df in model_frames:
        mname = str(df["model"].iloc[0])
        mlabel = str(df["model_label"].iloc[0])
        dist = str(df["distribution"].iloc[0])
        y = df["actual_count"].to_numpy(dtype=np.float64)
        mu = df["predicted_count"].to_numpy(dtype=np.float64)
        alpha = df["alpha"].to_numpy(dtype=np.float64)

        ev = pm.evaluate_probabilistic_predictions(
            y=y, mu=mu, alpha=alpha, seed=SEED, intensity=intensity_vec, use_cuda=True,
        )
        s = ev["summary"]
        metric_rows.append(dict(model=mname, label=mlabel, distribution=dist, **s))

        # PIT 20-bin histogram rows
        pit = ev["pit"]
        for b_idx in range(len(pit["counts"])):
            pit_rows.append(
                dict(
                    model=mname,
                    label=mlabel,
                    bin_index=b_idx,
                    bin_left=float(pit["edges"][b_idx]),
                    bin_right=float(pit["edges"][b_idx + 1]),
                    count=int(pit["counts"][b_idx]),
                    proportion=float(pit["proportions"][b_idx]),
                    density=float(pit["density"][b_idx]),
                    pit_mean=pit["pit_mean"],
                    pit_var=pit["pit_var"],
                    ks_stat=pit["ks_stat"],
                    ks_pvalue=pit["ks_pvalue"],
                )
            )
        for sr in ev["pit_seed_sensitivity"]:
            pit_sens_rows.append(dict(model=mname, label=mlabel, **sr))

        zs = ev["zero_by_intensity"].copy()
        zs.insert(0, "label", mlabel)
        zs.insert(0, "model", mname)
        zero_strat_parts.append(zs)

        weekly_by_model[mname] = pm.weekly_aggregate_prob(df["week_start"].to_numpy(), ev["per_sample"], n_cbg=603)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(O / "probabilistic_metrics.csv", index=False)
    pd.DataFrame(pit_rows).to_csv(O / "pit_histograms.csv", index=False)
    pd.DataFrame(pit_sens_rows).to_csv(O / "pit_seed_sensitivity.csv", index=False)
    pd.concat(zero_strat_parts, ignore_index=True).to_csv(O / "zero_calibration_by_intensity.csv", index=False)

    show_cols = [
        "model", "mean_nll", "discrete_rps", "pred_zero_rate", "zero_gap",
        "cov50", "cov80", "cov90", "cov95", "width90", "pit_ks", "pit_var", "rmse", "poisson_deviance",
    ]
    print(metrics_df[show_cols].to_string(index=False), flush=True)

    # Paired Moving-Block Bootstrap (reusing phase8a/indices.npz)
    comparisons = [
        ("NB2_GLM_vs_Pois_GLM", "nb2_glm_s1_m1", "poisson_s1_m1"),
        ("XGB_NB_OOF_vs_XGB_Pois", "xgb_global_nb_oof", "xgb_poisson"),
        ("XGB_NB_OOF_vs_XGB_NB_InSample", "xgb_global_nb_oof", "xgb_global_nb_insample"),
        ("XGB_NB_OOF_vs_XGB_NB_InSample52w", "xgb_global_nb_oof", "xgb_global_nb_insample_52w"),
        ("XGB_NB_OOF_vs_XGB_NB_OOFFull", "xgb_global_nb_oof", "xgb_global_nb_oof_full"),
        ("XGB_NB_OOF_vs_NB2_GLM", "xgb_global_nb_oof", "nb2_glm_s1_m1"),
        ("XGB_NB_OOF_vs_Pois_GLM", "xgb_global_nb_oof", "poisson_s1_m1"),
        ("XGB_NB_OOF_vs_MLP_Pois", "xgb_global_nb_oof", "mlp_pois_s1_m1_2stage"),
        ("XGB_NB_InSample_vs_XGB_Pois", "xgb_global_nb_insample", "xgb_poisson"),
        ("NB2_GLM_vs_XGB_Pois", "nb2_glm_s1_m1", "xgb_poisson"),
    ]
    boot_df = pm.paired_block_bootstrap(
        weekly_by_model=weekly_by_model,
        comparisons=comparisons,
        indices_npz_path=RE / "phase8a" / "indices.npz",
        blocks=(13, 4, 26),
    )
    boot_df.to_csv(O / "bootstrap_comparisons.csv", index=False)

    print("\n=== Key 13-Week Paired Block Bootstrap Comparisons (5,000 draws) ===", flush=True)
    key_b = boot_df[
        (boot_df["block"] == 13)
        & boot_df["metric"].isin(["mean_nll", "discrete_rps", "zero_gap", "abs_zero_gap", "cov90", "rmse", "poisson_deviance"])
        & boot_df["comparison"].isin([
            "NB2_GLM_vs_Pois_GLM",
            "XGB_NB_OOF_vs_XGB_Pois",
            "XGB_NB_OOF_vs_XGB_NB_InSample",
            "XGB_NB_OOF_vs_XGB_NB_InSample52w",
            "XGB_NB_OOF_vs_NB2_GLM",
            "NB2_GLM_vs_XGB_Pois",
        ])
    ]
    print(key_b[["comparison", "metric", "delta", "lower", "upper", "excludes_zero"]].to_string(index=False), flush=True)
    return metrics_df, boot_df


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Reuse completed Task 1.3 / 3.1 / 3.2 artifacts")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("Loading 2004-2019 panel & frozen Phase 9 S1(W_dist_decay)+M1 features...", flush=True)
    d = p8a_train.load()
    weights, geoids, _ = load_p9_weights()
    s1_dist = build_s1_features(d, weights[PRIMARY_W], geoids)
    m1_df = build_m1_features(d, geoids)

    if args.resume and (O / "solver_benchmark.csv").exists() and (O / "simulation_glm_results.csv").exists():
        print("\n=== Task 1.3: Reusing cached simulation & solver benchmark CSVs ===", flush=True)
    else:
        run_task1_simulation_and_benchmark(d, s1_dist, m1_df)
    _, nb_pred = run_task3_nb2_glm(d, s1_dist, m1_df, reuse_quarters=args.resume)
    oof_df = run_task3_xgb_historical_oof(d, s1_dist, m1_df, reuse_existing=args.resume)
    alpha_df = run_task3_xgb_global_nb_alphas(d, s1_dist, m1_df, oof_df)
    run_task3_probabilistic_evaluation(d, nb_pred, alpha_df)

    print(f"\nPhase 10A pipeline completed in {time.perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
