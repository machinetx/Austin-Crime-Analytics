"""Task 5: Hotspot Ranking Stability & Leakage-Free 'Static vs Dynamic' Decomposition.

Evaluates:
  1. Weekly pairwise Spearman rank correlation and Top-5/10/20% Jaccard similarity across models.
  2. Week-to-week turnover (Week t vs Week t-1) and cross-year overlap of Top-K hotspot sets.
  3. Leakage-free Expanding Historical CBG Mean (strict 180-day maturity gate) vs dynamic models,
     with paired 13-week (and 4/26-week) moving-block Bootstrap (5,000 draws).
  4. Variance / log-mean residual decomposition to guide Phase 12 GNN parameterization.
"""

import json
import time

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import spearmanr

from common import (
    E,
    EPS,
    MODELS,
    N_CBG,
    N_WEEKS,
    R,
    TZ,
    VAL_END,
    VAL_START,
    load_aligned_data,
    load_bootstrap_indices,
    load_historical_mature_panel,
    save_csv,
    to_matrix,
)

K_LIST = [5, 10, 20]


def topk_indices(scores_2d, k_pct, reverse_tie=False):
    """Return boolean mask (T, N) of selected Top-K% CBGs per week.

    Frozen protocol rule: prediction descending, GEOID ascending (columns are sorted by GEOID),
    ceil(N * k / 100). reverse_tie=True reverses GEOID tie-breaking order for sensitivity.
    """
    T, N = scores_2d.shape
    n_sel = (N * k_pct + 99) // 100
    mask = np.zeros((T, N), dtype=bool)
    if not reverse_tie:
        order = np.argsort(-scores_2d, axis=1, kind="stable")[:, :n_sel]
        rows = np.repeat(np.arange(T), n_sel)
        mask[rows, order.ravel()] = True
    else:
        rev_scores = scores_2d[:, ::-1]
        order_rev = np.argsort(-rev_scores, axis=1, kind="stable")[:, :n_sel]
        orig_cols = (N - 1) - order_rev
        rows = np.repeat(np.arange(T), n_sel)
        mask[rows, orig_cols.ravel()] = True
    return mask, n_sel


def weekly_hotspot_and_errors(y_tn, p_tn):
    """Exact Phase 8A/7.5 weekly error & hotspot statistics (pure function, zero side effects)."""
    T, N = y_tn.shape
    e = p_tn - y_tn
    u = np.maximum(p_tn, EPS)
    tot = y_tn.sum(axis=1)
    out = dict(
        n=np.full(T, N, dtype=np.float64),
        sae=np.abs(e).sum(axis=1),
        sse=(e * e).sum(axis=1),
        signed=e.sum(axis=1),
        dev=2.0 * (xlogy(y_tn, y_tn / u) - y_tn + u).sum(axis=1),
        total=tot,
    )
    for k in K_LIST:
        for rev in (False, True):
            mask, n_sel = topk_indices(p_tn, k, reverse_tie=rev)
            hit_cases = (y_tn * mask).sum(axis=1)
            suffix = f"{k}{'_reverse' if rev else ''}"
            out[f"cases{suffix}"] = hit_cases
            out[f"hit{suffix}"] = np.divide(hit_cases, tot, out=np.full(T, np.nan), where=tot > 0)
            out[f"lift{suffix}"] = out[f"hit{suffix}"] * N / n_sel
    return out


def aggregate_metrics(w_dict, idx=None):
    """Compute scalar or vectorized bootstrap draw metrics from weekly arrays."""
    def arr(k):
        a = w_dict[k]
        return a if idx is None else a[idx]

    def total(k):
        return arr(k).sum(axis=-1)

    n = total("n")
    res = dict(
        mae=total("sae") / n,
        rmse=np.sqrt(total("sse") / n),
        deviance=total("dev") / n,
        bias=total("signed") / n,
    )
    for k in K_LIST:
        n_sel = (N_CBG * k + 99) // 100
        suffixes = ["", "_reverse"] if idx is None else [""]
        for suf in suffixes:
            key = f"{k}{suf}"
            res[f"hit{key}"] = np.nanmean(arr(f"hit{key}"), axis=-1)
            res[f"lift{key}"] = np.nanmean(arr(f"lift{key}"), axis=-1)
            res[f"micro_hit{key}"] = total(f"cases{key}") / total("total")
            res[f"micro_lift{key}"] = res[f"micro_hit{key}"] * N_CBG / n_sel
    return res


def build_static_expanding_baselines(hist_df, weeks, geoids):
    """Construct strictly leakage-free Expanding Historical CBG Mean baselines.

    1. static_expanding: updated at every forecast week t in 2017-01-02..2019-12-30,
       strictly using mature rows with week_start < t AND usable_from_local <= t (America/Chicago).
    2. static_quarterly: updated at each natural quarter's first Monday (same schedule as Phase 8A models).
    """
    # Pivot mature panel to (n_all_weeks, 603) for fast exact cumulative computation
    all_weeks = pd.DatetimeIndex(sorted(hist_df["week_start"].unique()))
    usable_by_week = (
        hist_df.drop_duplicates("week_start")
        .set_index("week_start")["usable_from_local"]
        .reindex(all_weeks)
    )
    wide = (
        hist_df.pivot(index="week_start", columns="geoid", values="target")
        .reindex(index=all_weeks, columns=geoids)
        .to_numpy(dtype=np.float64)
    )
    assert np.isfinite(wide).all()

    static_weekly = np.zeros((len(weeks), len(geoids)), dtype=np.float64)
    static_quarterly = np.zeros((len(weeks), len(geoids)), dtype=np.float64)
    audit_rows = []

    q_periods = pd.DatetimeIndex(weeks).to_period("Q")
    q_first_week = {}
    for wk, qp in zip(weeks, q_periods):
        if qp not in q_first_week:
            q_first_week[qp] = wk

    for t_idx, (wk, qp) in enumerate(zip(weeks, q_periods)):
        # Weekly expanding maturity gate
        origin_tz = pd.Timestamp(wk).tz_localize(TZ)
        eligible_w = (all_weeks < wk) & (usable_by_week <= origin_tz).to_numpy()
        assert eligible_w.any(), f"No mature history before {wk}"
        assert all_weeks[eligible_w].max() < wk
        assert usable_by_week[eligible_w].max() <= origin_tz
        static_weekly[t_idx] = wide[eligible_w].mean(axis=0)

        # Quarterly expanding maturity gate (matches Phase 8A quarterly refit schedule)
        q_cut = q_first_week[qp]
        q_cut_tz = pd.Timestamp(q_cut).tz_localize(TZ)
        eligible_q = (all_weeks < q_cut) & (usable_by_week <= q_cut_tz).to_numpy()
        assert eligible_q.any() and usable_by_week[eligible_q].max() <= q_cut_tz
        static_quarterly[t_idx] = wide[eligible_q].mean(axis=0)

        audit_rows.append(
            dict(
                week_start=wk,
                quarter=str(qp),
                n_mature_weeks_weekly=int(eligible_w.sum()),
                last_mature_week_weekly=all_weeks[eligible_w].max(),
                max_usable_weekly=usable_by_week[eligible_w].max(),
                n_mature_weeks_quarterly=int(eligible_q.sum()),
                last_mature_week_quarterly=all_weeks[eligible_q].max(),
            )
        )

    return static_weekly, static_quarterly, pd.DataFrame(audit_rows)


def jaccard_vec(mask_a, mask_b):
    inter = (mask_a & mask_b).sum(axis=1)
    union = (mask_a | mask_b).sum(axis=1)
    return inter / np.maximum(union, 1)


def main():
    t0 = time.perf_counter()
    bundle = load_aligned_data()
    weeks = bundle["weeks"]
    geoids = bundle["geoids"]
    y, mu = bundle["y"], bundle["mu"]

    # Convert to (T=157, N=603) matrices
    Y_tn = to_matrix(y, weeks, geoids).T
    P_tn = {m: to_matrix(mu[m], weeks, geoids).T for m in MODELS}

    # Add rolling_4w_average from Phase 7.5 validation_baselines.parquet (read-only)
    vb = pd.read_parquet(E / "validation_baselines.parquet")
    vb["week_start"] = pd.to_datetime(vb["week_start"]).dt.as_unit("ns")
    vb["geoid"] = vb["geoid"].astype("string")
    vb = vb.set_index(["week_start", "geoid"]).sort_index().loc[y.index]
    P_tn["rolling_4w_average"] = to_matrix(vb["rolling_4w_average"], weeks, geoids).T

    # Build leakage-free static expanding historical CBG mean baselines
    hist_df = load_historical_mature_panel()
    static_w, static_q, static_audit = build_static_expanding_baselines(hist_df, weeks, geoids)
    P_tn["static_expanding"] = static_w
    P_tn["static_quarterly"] = static_q
    save_csv(static_audit, "static_baseline_maturity_audit")

    # Save static predictions for audit/reusability
    static_df = pd.DataFrame(
        dict(
            week_start=np.repeat(weeks.to_numpy(), N_CBG),
            geoid=np.tile(geoids.to_numpy(), N_WEEKS),
            actual_count=Y_tn.ravel(),
            static_expanding=static_w.ravel(),
            static_quarterly=static_q.ravel(),
        )
    )
    static_df.to_parquet(R / "static_historical_predictions.parquet", index=False)

    # --- 5.1 Inter-model Ranking Agreement (Spearman & Top-K Jaccard) ---
    stability_rows = []
    all_rank_models = MODELS + ["static_expanding", "rolling_4w_average"]
    masks = {
        (m, k): topk_indices(P_tn[m], k, reverse_tie=False)[0]
        for m in all_rank_models
        for k in K_LIST
    }
    actual_masks = {k: topk_indices(Y_tn, k, reverse_tie=False)[0] for k in K_LIST}
    actual_masks_rev = {k: topk_indices(Y_tn, k, reverse_tie=True)[0] for k in K_LIST}

    for i_m, m1 in enumerate(all_rank_models):
        for m2 in all_rank_models[i_m + 1 :]:
            sp = np.array([spearmanr(P_tn[m1][t], P_tn[m2][t]).statistic for t in range(N_WEEKS)], dtype=np.float64)
            q25, q50, q75 = np.percentile(sp, [25, 50, 75])
            stability_rows.append(
                dict(
                    analysis="pairwise_spearman",
                    model_a=m1,
                    model_b=m2,
                    k_pct=0,
                    mean=float(sp.mean()),
                    sd=float(sp.std(ddof=1)),
                    median=float(q50),
                    q25=float(q25),
                    q75=float(q75),
                    min=float(sp.min()),
                    max=float(sp.max()),
                )
            )
            for k in K_LIST:
                jac = jaccard_vec(masks[(m1, k)], masks[(m2, k)])
                jq25, jq50, jq75 = np.percentile(jac, [25, 50, 75])
                stability_rows.append(
                    dict(
                        analysis="pairwise_jaccard",
                        model_a=m1,
                        model_b=m2,
                        k_pct=k,
                        mean=float(jac.mean()),
                        sd=float(jac.std(ddof=1)),
                        median=float(jq50),
                        q25=float(jq25),
                        q75=float(jq75),
                        min=float(jac.min()),
                        max=float(jac.max()),
                    )
                )

    # --- 5.2 Week-to-Week Turnover & Cross-Year Overlap ---
    turnover_targets = [("actual_count", actual_masks), ("actual_count_revtie", actual_masks_rev)] + [
        (m, {k: masks[(m, k)] for k in K_LIST}) for m in all_rank_models
    ]
    years = pd.DatetimeIndex(weeks).year
    for name, m_dict in turnover_targets:
        for k in K_LIST:
            M = m_dict[k]
            n_sel = int(M[0].sum())
            # Week t vs Week t-1 turnover = 1 - |S_t ∩ S_{t-1}| / n_sel
            overlap_1w = (M[1:] & M[:-1]).sum(axis=1) / n_sel
            turn_1w = 1.0 - overlap_1w
            jac_1w = jaccard_vec(M[1:], M[:-1])
            q25, q50, q75 = np.percentile(turn_1w, [25, 50, 75])
            stability_rows.append(
                dict(
                    analysis="weekly_turnover",
                    model_a=name,
                    model_b="lag1_week",
                    k_pct=k,
                    mean=float(turn_1w.mean()),
                    sd=float(turn_1w.std(ddof=1)),
                    median=float(q50),
                    q25=float(q25),
                    q75=float(q75),
                    min=float(turn_1w.min()),
                    max=float(turn_1w.max()),
                )
            )
            jq25, jq50, jq75 = np.percentile(jac_1w, [25, 50, 75])
            stability_rows.append(
                dict(
                    analysis="weekly_jaccard_lag1",
                    model_a=name,
                    model_b="lag1_week",
                    k_pct=k,
                    mean=float(jac_1w.mean()),
                    sd=float(jac_1w.std(ddof=1)),
                    median=float(jq50),
                    q25=float(jq25),
                    q75=float(jq75),
                    min=float(jac_1w.min()),
                    max=float(jac_1w.max()),
                )
            )
            # Same-week-of-year (52-week lag) overlap
            overlap_52w = (M[52:] & M[:-52]).sum(axis=1) / n_sel
            q25_52, q50_52, q75_52 = np.percentile(overlap_52w, [25, 50, 75])
            stability_rows.append(
                dict(
                    analysis="yoy_overlap_52w",
                    model_a=name,
                    model_b="lag52_week",
                    k_pct=k,
                    mean=float(overlap_52w.mean()),
                    sd=float(overlap_52w.std(ddof=1)),
                    median=float(q50_52),
                    q25=float(q25_52),
                    q75=float(q75_52),
                    min=float(overlap_52w.min()),
                    max=float(overlap_52w.max()),
                )
            )
            # Annual Top-K overlap (ranking CBGs by annual sum of actual/predicted)
            arr_ref = Y_tn if name.startswith("actual_count") else P_tn[name]
            rev_flag = name.endswith("_revtie")
            ann_masks = {}
            for yr in [2017, 2018, 2019]:
                yr_vec = arr_ref[years == yr].sum(axis=0, keepdims=True)
                ann_masks[yr] = topk_indices(yr_vec, k, reverse_tie=rev_flag)[0][0]
            for ya, yb in [(2017, 2018), (2018, 2019), (2017, 2019)]:
                ov = float((ann_masks[ya] & ann_masks[yb]).sum() / n_sel)
                jac_y = float((ann_masks[ya] & ann_masks[yb]).sum() / (ann_masks[ya] | ann_masks[yb]).sum())
                stability_rows.append(
                    dict(
                        analysis="annual_overlap",
                        model_a=name,
                        model_b=f"{ya}_vs_{yb}",
                        k_pct=k,
                        mean=ov,
                        sd=np.nan,
                        median=jac_y,  # store annual Jaccard in median column for compactness
                        q25=np.nan,
                        q75=np.nan,
                        min=ov,
                        max=ov,
                    )
                )

    stability_df = pd.DataFrame(stability_rows)
    save_csv(stability_df, "hotspot_stability")

    # --- 5.3 Static vs Dynamic Performance & Paired Moving-Block Bootstrap ---
    eval_models = ["static_expanding", "static_quarterly", "rolling_4w_average"] + MODELS
    weekly_stats = {m: weekly_hotspot_and_errors(Y_tn, P_tn[m]) for m in eval_models}
    point_metrics = {m: aggregate_metrics(weekly_stats[m]) for m in eval_models}
    boot_indices = load_bootstrap_indices()

    comp_rows = []
    key_metrics = ["mae", "rmse", "deviance", "bias", "hit5", "lift5", "hit10", "lift10", "hit20", "lift20", "micro_hit10", "micro_lift10"]
    for m in eval_models:
        row = dict(row_type="model_point", block=0, model=m, reference="none")
        for km in key_metrics + ["hit5_reverse", "hit10_reverse", "hit20_reverse"]:
            row[km] = float(point_metrics[m][km])
        comp_rows.append(row)

    # Paired Bootstrap: each dynamic model vs static_expanding (and vs static_quarterly & rolling_4w_average)
    boot_comp_rows = []
    dyn_models = ["poisson", "xgboost", "mse_corrected", "poisson_corrected", "rolling_4w_average"]
    refs = ["static_expanding", "static_quarterly"]
    for block, idx in boot_indices.items():
        draws_cache = {m: aggregate_metrics(weekly_stats[m], idx) for m in eval_models}
        for ref in refs:
            for m in dyn_models:
                for km in key_metrics:
                    pt = float(point_metrics[m][km] - point_metrics[ref][km])
                    delta = draws_cache[m][km] - draws_cache[ref][km]
                    lo, hi = np.quantile(delta, [0.025, 0.975])
                    boot_comp_rows.append(
                        dict(
                            block=block,
                            model=m,
                            reference=ref,
                            metric=km,
                            model_point=float(point_metrics[m][km]),
                            ref_point=float(point_metrics[ref][km]),
                            delta=pt,
                            lower=float(lo),
                            upper=float(hi),
                            excludes_zero=bool(lo > 0 or hi < 0),
                            pct_of_model_from_static=(
                                float(point_metrics[ref][km] / point_metrics[m][km])
                                if km.startswith("hit") and point_metrics[m][km] > 0
                                else np.nan
                            ),
                        )
                    )

    save_csv(comp_rows, "hotspot_static_vs_dynamic_points")
    boot_comp_df = pd.DataFrame(boot_comp_rows)
    save_csv(boot_comp_df, "hotspot_static_vs_dynamic")

    # --- 5.4 Static vs Dynamic Variance & Log-Mean Residual Decomposition ---
    # Decompose log(mu_{i,t} + eps) = log(static_{i,t} + eps) + delta_{i,t}
    # and quantify how much of predictive variance and log-rate variance is cross-sectional vs dynamic
    decomp_rows = []
    eps_log = 0.05  # small smoothing constant for zero static entries (check sensitivity with 1e-3 too)
    for m in MODELS:
        p = P_tn[m]
        # Total variance decomposition of predicted rate mu_{i,t}: between-CBG vs within-CBG
        cbg_mean = p.mean(axis=0, keepdims=True)
        tot_var = float(np.var(p))
        between_var = float(np.var(cbg_mean))
        within_var = float(np.mean(np.var(p - cbg_mean, axis=0)))
        # Correlation with static_expanding
        r_level = float(np.corrcoef(p.ravel(), static_w.ravel())[0, 1])
        # Log-scale deviation delta = log(p + eps) - log(static + eps)
        lp = np.log(p + eps_log)
        ls = np.log(static_w + eps_log)
        delta_log = lp - ls
        # Share of log-prediction variance explained by static log-level
        r2_log_static = float(1.0 - np.var(delta_log) / np.var(lp))
        # Predictive R^2 on Y: static vs model
        ss_tot = float(np.sum((Y_tn - Y_tn.mean()) ** 2))
        r2_y_model = float(1.0 - np.sum((Y_tn - p) ** 2) / ss_tot)
        r2_y_static = float(1.0 - np.sum((Y_tn - static_w) ** 2) / ss_tot)
        # Share of Hit@10% already captured by static_expanding
        h10_static = float(point_metrics["static_expanding"]["hit10"])
        h10_model = float(point_metrics[m]["hit10"])
        # Excess over random expectation (coverage = 61/603 = 10.116%)
        rand10 = ((N_CBG * 10 + 99) // 100) / N_CBG
        static_share_total = h10_static / h10_model
        static_share_excess = (h10_static - rand10) / (h10_model - rand10)
        decomp_rows.append(
            dict(
                model=m,
                pred_between_cbg_var_share=between_var / tot_var,
                pred_within_cbg_var_share=within_var / tot_var,
                corr_with_static_level=r_level,
                log_var_explained_by_static=r2_log_static,
                delta_log_sd=float(delta_log.std()),
                r2_y_static=r2_y_static,
                r2_y_model=r2_y_model,
                hit10_static=h10_static,
                hit10_model=h10_model,
                hit10_dynamic_gain=h10_model - h10_static,
                static_share_of_hit10=static_share_total,
                static_share_of_excess_hit10=static_share_excess,
            )
        )
    decomp_df = pd.DataFrame(decomp_rows)
    save_csv(decomp_df, "hotspot_variance_decomposition")

    elapsed = time.perf_counter() - t0
    (R / "hotspot_timing.json").write_text(json.dumps(dict(total_sec=elapsed), indent=2), encoding="utf-8")

    print("=== Task 5 Complete ===")
    print(f"Elapsed: {elapsed:.2f}s")
    print("\n--- Static vs Dynamic Point Performance ---")
    pts_df = pd.DataFrame(comp_rows)
    print(pts_df[["model", "mae", "rmse", "deviance", "hit5", "hit10", "lift10", "hit20"]].to_string(index=False))
    print("\n--- 13-Week Paired Bootstrap: Dynamic vs Static Expanding Mean ---")
    sub_b = boot_comp_df[
        (boot_comp_df["block"] == 13)
        & (boot_comp_df["reference"] == "static_expanding")
        & (boot_comp_df["metric"].isin(["mae", "rmse", "deviance", "hit5", "hit10", "hit20"]))
    ]
    print(sub_b[["model", "metric", "delta", "lower", "upper", "excludes_zero"]].to_string(index=False))
    print("\n--- Variance & Static Share Decomposition ---")
    print(
        decomp_df[
            ["model", "pred_between_cbg_var_share", "corr_with_static_level", "hit10_dynamic_gain", "static_share_of_excess_hit10"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
