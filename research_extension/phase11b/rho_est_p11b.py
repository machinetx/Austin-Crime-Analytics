"""Phase 11B Step 1: Quarterly leak-free batch correlation (rho_q) estimation.

Strictly uses only mature historical records available at as_of = W[t_q] (156 mature weeks).
Compares two batch granularities:
  (a) Occurred-Day x Citywide / Crime / Crime x Intensity Bin (delay thresholds d = 0, 1, 7, 14, 30)
  (b) Occurred-Week x CBG (lag = 1, 2, 4, 8 and pooled lags 1..13) with both unstratified D0 and stratified D1.
Estimates both Beta-Binomial MLE and Method-of-Moments (MoM) with weekly block bootstrap 95% CIs.

Outputs:
  - rho_estimation_quarters.csv
  - cache/rho_selected_quarters.json
"""
from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from common_p11b import (
    G,
    O,
    QUARTERS_ALL,
    VAL_QUARTERS,
    WEEKS,
    load_p11a_events,
    load_p11a_intensity,
    load_p11a_params,
    save_csv,
)
from base11 import groups, historical, mature, visible
from delay11 import effective


def bb_neg_loglik_rho(rho: float, k: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    """Negative Beta-Binomial log-likelihood (up to binomial coeff const) for scalar rho in (0, 1)."""
    if rho <= 1e-10:
        # Binomial limit
        ll = np.sum(k * np.log(np.clip(p, 1e-15, 1.0)) + (n - k) * np.log(np.clip(1.0 - p, 1e-15, 1.0)))
        return -float(ll)
    m = (1.0 - rho) / rho
    a = np.maximum(m * p, 1e-12)
    b = np.maximum(m * (1.0 - p), 1e-12)
    # log B(k+a, n-k+b) - log B(a, b)
    ll = np.sum(
        gammaln(k + a)
        + gammaln(n - k + b)
        - gammaln(n + a + b)
        - gammaln(a)
        - gammaln(b)
        + gammaln(a + b)
    )
    return -float(ll)


def fit_beta_binomial_mle(k: np.ndarray, n: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Return (rho_mle, delta_ll_vs_binomial) in float64."""
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    mask = n >= 2
    if not np.any(mask):
        return 0.0, 0.0
    k, n, p = k[mask], n[mask], p[mask]
    nll0 = bb_neg_loglik_rho(0.0, k, n, p)
    # Optimize over log10(rho) in [-7, -0.05]
    res = minimize_scalar(
        lambda log_r: bb_neg_loglik_rho(10.0 ** log_r, k, n, p),
        bounds=(-7.0, -0.05),
        method="bounded",
        options={"xatol": 1e-5},
    )
    rho_hat = float(10.0 ** res.x)
    nll_hat = float(res.fun)
    if nll_hat >= nll0 - 1e-9:
        return 0.0, 0.0
    return rho_hat, float(nll0 - nll_hat)


def fit_beta_binomial_mom(k: np.ndarray, n: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    """Return (rho_mom, vif, mean_n) on batches with n >= 2."""
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    mask = n >= 2
    if not np.any(mask):
        return 0.0, 1.0, 0.0
    k, n, p = k[mask], n[mask], p[mask]
    sq = (k - n * p) ** 2
    var0 = n * p * (1.0 - p)
    extra = var0 * (n - 1.0)
    vif = float(sq.sum() / max(var0.sum(), 1e-12))
    rho_mom = float((sq.sum() - var0.sum()) / max(extra.sum(), 1e-12))
    return rho_mom, vif, float(n.mean())


def block_bootstrap_rho(
    w_arr: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    p: np.ndarray,
    n_draws: int = 300,
    block_weeks: int = 8,
    seed: int = 42,
) -> dict:
    """Weekly moving-block bootstrap over historical mature weeks for MoM and MLE rho."""
    mask = n >= 2
    if not np.any(mask):
        return dict(mom_lo=np.nan, mom_hi=np.nan, mle_lo=np.nan, mle_hi=np.nan)
    w_arr = w_arr[mask]
    k = k[mask].astype(np.float64)
    n = n[mask].astype(np.float64)
    p = np.clip(p[mask].astype(np.float64), 1e-6, 1.0 - 1e-6)

    uniq_w = np.sort(np.unique(w_arr))
    nw = len(uniq_w)
    w_idx = np.searchsorted(uniq_w, w_arr)

    # Pre-aggregate per-week sufficient stats for fast MoM bootstrap
    sq = (k - n * p) ** 2
    var0 = n * p * (1.0 - p)
    extra = var0 * (n - 1.0)
    w_sq = np.bincount(w_idx, weights=sq, minlength=nw)
    w_v0 = np.bincount(w_idx, weights=var0, minlength=nw)
    w_ex = np.bincount(w_idx, weights=extra, minlength=nw)

    rng = np.random.default_rng(seed)
    b = min(block_weeks, nw)
    n_blocks = (nw + b - 1) // b
    starts = rng.integers(0, nw - b + 1, size=(n_draws, n_blocks))
    ix = (starts[:, :, None] + np.arange(b)).reshape(n_draws, -1)[:, :nw]

    mom_draws = (w_sq[ix].sum(1) - w_v0[ix].sum(1)) / np.maximum(w_ex[ix].sum(1), 1e-12)

    # For MLE bootstrap, run 100 draws (fast vectorized evaluation over grid + refine)
    n_mle_draws = min(100, n_draws)
    # Precompute log-likelihood per week on a dense log-rho grid for blazing-fast exact bootstrap MLE!
    rho_grid = np.concatenate([[0.0], np.geomspace(1e-5, 0.6, 80)])
    ll_week_grid = np.zeros((nw, len(rho_grid)), dtype=np.float64)
    for gi, rval in enumerate(rho_grid):
        if rval == 0.0:
            elem = k * np.log(p) + (n - k) * np.log(1.0 - p)
        else:
            m = (1.0 - rval) / rval
            a = np.maximum(m * p, 1e-12)
            b_par = np.maximum(m * (1.0 - p), 1e-12)
            elem = (
                gammaln(k + a)
                + gammaln(n - k + b_par)
                - gammaln(n + a + b_par)
                - gammaln(a)
                - gammaln(b_par)
                + gammaln(a + b_par)
            )
        ll_week_grid[:, gi] = np.bincount(w_idx, weights=elem, minlength=nw)

    mle_draws = np.empty(n_mle_draws, dtype=np.float64)
    for d_i in range(n_mle_draws):
        tot_ll = ll_week_grid[ix[d_i]].sum(0)
        best_idx = int(np.argmax(tot_ll))
        mle_draws[d_i] = rho_grid[best_idx]

    return dict(
        mom_lo=float(np.quantile(mom_draws, 0.025)),
        mom_hi=float(np.quantile(mom_draws, 0.975)),
        mle_lo=float(np.quantile(mle_draws, 0.025)),
        mle_hi=float(np.quantile(mle_draws, 0.975)),
    )


def estimate_all_quarters() -> pd.DataFrame:
    t0 = time.perf_counter()
    e = load_p11a_events()
    intensity = load_p11a_intensity()
    bins_all = groups(intensity)
    params = load_p11a_params(180)

    # Pre-filter valid mature events (age <= 186, delay >= 0)
    e_mat = mature(e, 180).copy()

    rows = []
    selected_rho = {}

    for qi, qs in enumerate(VAL_QUARTERS):
        s = params[qs]
        t_q = int(s["fit"])
        end_w = int(s["end"])  # historical(180, t_q)
        begin_w = max(0, end_w - 156)
        # Strictly mature events visible before as_of = W[t_q]
        sub = e_mat[(e_mat["w"] >= begin_w) & (e_mat["w"] < end_w) & (e_mat["r"] < WEEKS[t_q])].copy()
        assert len(sub) > 0

        d0 = s["D0"]  # shape (5, 4, 7, 187)
        d1 = s["D1"]  # shape (5, 4, 7, 187)

        # ---- Granularity (a): Occurred-Day batches ----
        for thresh in (0, 1, 7, 14, 30):
            sub["hit"] = (sub["delay"] <= thresh).astype(np.int32)
            sub["p_d0"] = d0[sub["bin"].values, sub["j"].values, sub["dow"].values, thresh]
            sub["p_d1"] = d1[sub["bin"].values, sub["j"].values, sub["dow"].values, thresh]

            # (a1) Occurred-Day x Citywide (p = empirical mean of event-level D1 or D0)
            g_city = sub.groupby("o", as_index=False).agg(
                w=("w", "first"),
                n=("hit", "size"),
                k=("hit", "sum"),
                p_d0=("p_d0", "mean"),
                p_d1=("p_d1", "mean"),
            )
            for p_label, pcol in [("D0_unstrat", "p_d0"), ("D1_strat", "p_d1")]:
                rho_mom, vif, mean_n = fit_beta_binomial_mom(g_city["k"].values, g_city["n"].values, g_city[pcol].values)
                rho_mle, dll = fit_beta_binomial_mle(g_city["k"].values, g_city["n"].values, g_city[pcol].values)
                ci = (
                    block_bootstrap_rho(g_city["w"].values, g_city["k"].values, g_city["n"].values, g_city[pcol].values, seed=42 + qi)
                    if thresh in (0, 7)
                    else dict(mom_lo=np.nan, mom_hi=np.nan, mle_lo=np.nan, mle_hi=np.nan)
                )
                rows.append(
                    dict(
                        quarter=qs,
                        as_of=str(WEEKS[t_q].date()),
                        granularity="day_citywide",
                        prob_model=p_label,
                        horizon=f"day_{thresh}",
                        n_cohorts=int((g_city["n"] >= 2).sum()),
                        mean_n=mean_n,
                        mean_p=float(g_city.loc[g_city["n"] >= 2, pcol].mean()),
                        vif=vif,
                        rho_mom=rho_mom,
                        rho_mle=rho_mle,
                        delta_ll_vs_binom=dll,
                        **ci,
                    )
                )

            # (a2) Occurred-Day x Crime x Intensity Bin (controlling crime, weekday, intensity)
            g_dcb = sub.groupby(["o", "j", "bin"], as_index=False).agg(
                w=("w", "first"),
                n=("hit", "size"),
                k=("hit", "sum"),
                p_d1=("p_d1", "mean"),
            )
            rho_mom, vif, mean_n = fit_beta_binomial_mom(g_dcb["k"].values, g_dcb["n"].values, g_dcb["p_d1"].values)
            rho_mle, dll = fit_beta_binomial_mle(g_dcb["k"].values, g_dcb["n"].values, g_dcb["p_d1"].values)
            ci = (
                block_bootstrap_rho(g_dcb["w"].values, g_dcb["k"].values, g_dcb["n"].values, g_dcb["p_d1"].values, seed=142 + qi)
                if thresh in (0, 7)
                else dict(mom_lo=np.nan, mom_hi=np.nan, mle_lo=np.nan, mle_hi=np.nan)
            )
            rows.append(
                dict(
                    quarter=qs,
                    as_of=str(WEEKS[t_q].date()),
                    granularity="day_crime_bin",
                    prob_model="D1_strat",
                    horizon=f"day_{thresh}",
                    n_cohorts=int((g_dcb["n"] >= 2).sum()),
                    mean_n=mean_n,
                    mean_p=float(g_dcb.loc[g_dcb["n"] >= 2, "p_d1"].mean()),
                    vif=vif,
                    rho_mom=rho_mom,
                    rho_mle=rho_mle,
                    delta_ll_vs_binom=dll,
                    **ci,
                )
            )

        # ---- Granularity (b): Occurred-Week x CBG (exact Phase 11B panel unit!) ----
        # Compute CBG-week effective p using snapshot s (D0 and D1) and prior CBG weights
        # For each week in [begin_w, end_w), bin = bins_all[w, g], weights = s['weights'] (603, 4, 7)
        cbg_lags = [1, 2, 4, 8]
        weights_q = s["weights"]  # (G, 4, 7)
        p_grid = {}
        for mname in ("D0", "D1"):
            m_eff = effective(
                s[mname],
                np.repeat(np.arange(5), G),
                np.tile(weights_q, (5, 1, 1)),
                cbg_lags,
            ).reshape(5, G, len(cbg_lags), 4).sum(3).clip(1e-6, 1.0 - 1e-9)
            p_grid[mname] = m_eff  # (5, G, len(cbg_lags))

        # Build mature total count per (w, g)
        w_vals = sub["w"].to_numpy() - begin_w
        g_vals = sub["g"].to_numpy()
        nw_hist = end_w - begin_w
        n_wg = np.zeros((nw_hist, G), dtype=np.int32)
        np.add.at(n_wg, (w_vals, g_vals), 1)
        bins_hist = bins_all[begin_w:end_w]  # (nw_hist, G)

        pooled_records = {mname: ([], [], [], []) for mname in ("D0", "D1")}
        for li, lag in enumerate(cbg_lags):
            # Event visible at lag weeks after occurrence week: age < 7 * lag
            vis = sub["age"].to_numpy() < 7 * lag
            k_wg = np.zeros((nw_hist, G), dtype=np.int32)
            np.add.at(k_wg, (w_vals[vis], g_vals[vis]), 1)

            mask = n_wg >= 2
            ww_flat = np.repeat(np.arange(begin_w, end_w), G)[mask.ravel()]
            n_flat = n_wg[mask]
            k_flat = k_wg[mask]

            for mname, plabel in [("D0", "D0_unstrat"), ("D1", "D1_strat")]:
                p_wg = p_grid[mname][bins_hist, np.arange(G)[None, :], li]
                p_flat = p_wg[mask]
                pooled_records[mname][0].append(ww_flat)
                pooled_records[mname][1].append(k_flat)
                pooled_records[mname][2].append(n_flat)
                pooled_records[mname][3].append(p_flat)

                rho_mom, vif, mean_n = fit_beta_binomial_mom(k_flat, n_flat, p_flat)
                rho_mle, dll = fit_beta_binomial_mle(k_flat, n_flat, p_flat)
                ci = (
                    block_bootstrap_rho(ww_flat, k_flat, n_flat, p_flat, seed=242 + qi)
                    if lag in (1, 2)
                    else dict(mom_lo=np.nan, mom_hi=np.nan, mle_lo=np.nan, mle_hi=np.nan)
                )
                rows.append(
                    dict(
                        quarter=qs,
                        as_of=str(WEEKS[t_q].date()),
                        granularity="week_cbg",
                        prob_model=plabel,
                        horizon=f"lag_{lag}",
                        n_cohorts=int(len(n_flat)),
                        mean_n=mean_n,
                        mean_p=float(p_flat.mean()),
                        vif=vif,
                        rho_mom=rho_mom,
                        rho_mle=rho_mle,
                        delta_ll_vs_binom=dll,
                        **ci,
                    )
                )
                if mname == "D1" and lag == 1:
                    selected_rho[qs] = dict(
                        rho_mle_lag1=rho_mle,
                        rho_mom_lag1=rho_mom,
                        vif_lag1=vif,
                        mean_n_lag1=mean_n,
                    )

        # Pooled across lags 1, 2, 4, 8 for week_cbg (D1_strat)
        ww_p = np.concatenate(pooled_records["D1"][0])
        k_p = np.concatenate(pooled_records["D1"][1])
        n_p = np.concatenate(pooled_records["D1"][2])
        p_p = np.concatenate(pooled_records["D1"][3])
        rho_mom_p, vif_p, mean_n_p = fit_beta_binomial_mom(k_p, n_p, p_p)
        rho_mle_p, dll_p = fit_beta_binomial_mle(k_p, n_p, p_p)
        ci_p = block_bootstrap_rho(ww_p, k_p, n_p, p_p, seed=342 + qi)
        rows.append(
            dict(
                quarter=qs,
                as_of=str(WEEKS[t_q].date()),
                granularity="week_cbg",
                prob_model="D1_strat",
                horizon="lags_1_2_4_8_pooled",
                n_cohorts=int(len(n_p)),
                mean_n=mean_n_p,
                mean_p=float(p_p.mean()),
                vif=vif_p,
                rho_mom=rho_mom_p,
                rho_mle=rho_mle_p,
                delta_ll_vs_binom=dll_p,
                **ci_p,
            )
        )
        selected_rho[qs]["rho_mle_pooled"] = rho_mle_p
        selected_rho[qs]["rho_mom_pooled"] = rho_mom_p
        print(
            f"{qs}: week_cbg D1 lag1 rho_mle={selected_rho[qs]['rho_mle_lag1']:.5f} "
            f"(mom={selected_rho[qs]['rho_mom_lag1']:.5f}, vif={selected_rho[qs]['vif_lag1']:.3f}), "
            f"pooled mle={rho_mle_p:.5f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    save_csv(df, "rho_estimation_quarters")
    (O / "cache" / "rho_selected_quarters.json").write_text(
        json.dumps(selected_rho, indent=2), encoding="utf-8"
    )
    print("\n=== Summary Mean across 12 Quarters ===")
    summ = (
        df.groupby(["granularity", "prob_model", "horizon"], as_index=False)[
            ["n_cohorts", "mean_n", "mean_p", "vif", "rho_mom", "rho_mle"]
        ]
        .mean()
        .sort_values(["granularity", "horizon", "prob_model"])
    )
    print(summ.to_string(index=False))
    print(f"Done in {time.perf_counter() - t0:.2f}s")
    return df


if __name__ == "__main__":
    estimate_all_quarters()
