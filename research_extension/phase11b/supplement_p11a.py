"""Phase 11B Section II: Lightweight supplements & audits for Phase 11A (no Phase 11A retraining).

Outputs:
  1. eb_median_supplement.csv
  2. phase11a_audit_supplement.csv
  3. phase11a_audit_summary.json
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import nbinom

from common_p11b import (
    G,
    O,
    P11A,
    WEEKS,
    VAL_IDX,
    load_bootstrap_indices,
    load_p11a_events,
    save_csv,
)


def run_eb_median_supplement() -> pd.DataFrame:
    df = pd.read_parquet(
        P11A / "nowcasting_predictions.parquet",
        filters=[("H", "=", 180), ("field", "=", "lag1")],
    ).sort_values(["week_start", "geoid"], ignore_index=True)
    prior_rows = pd.read_parquet(
        P11A / "prior_rows.parquet",
        filters=[("H", "=", 180)],
    )
    # Lag 1 occurring week is week_start - 7 days
    df["occ_week"] = df["week_start"] - pd.Timedelta(weeks=1)
    pr = prior_rows.rename(columns={"week_start": "occ_week"})
    m = df.merge(pr[["occ_week", "geoid", "P1", "A0", "A1", "A2"]], on=["occ_week", "geoid"], how="left", validate="1:1")
    np.testing.assert_allclose(m["P1"].values, m["prior"].values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m["A1"].values, m["alpha"].values, rtol=1e-12, atol=1e-12)

    obs = m["N0"].to_numpy(np.float64)
    truth = m["truth"].to_numpy(np.float64)
    p = m["p"].to_numpy(np.float64)
    mu0 = m["P1"].to_numpy(np.float64)

    # Compute exact posterior median for N2 (A0), N3 (A1), N4 (A2):
    # U | Y_obs = k ~ NB(r_post = r0 + k, q_succ = (beta0 + p) / (beta0 + 1))
    # Numerically stable form: r_post = (1 + a0*k) / a0, q_succ = (1 + a0*mu0*p) / (1 + a0*mu0)
    preds = {
        "N0": obs,
        "N1": m["N1"].to_numpy(np.float64),
        "N2": m["N2"].to_numpy(np.float64),
        "N3": m["N3"].to_numpy(np.float64),
        "N4": m["N4"].to_numpy(np.float64),
    }
    for name, acol in [("N2_med", "A0"), ("N3_med", "A1"), ("N4_med", "A2")]:
        a0 = m[acol].to_numpy(np.float64)
        r0 = 1.0 / a0
        beta0 = r0 / np.maximum(mu0, 1e-15)
        r_post = r0 + obs
        q_succ = (beta0 + p) / (beta0 + 1.0)
        # Verify posterior mean matches Phase 11A saved mean
        post_mean = obs + r_post * (1.0 - q_succ) / q_succ
        base_name = name.replace("_med", "")
        np.testing.assert_allclose(post_mean, preds[base_name], rtol=1e-10, atol=1e-10)
        # Exact discrete posterior median of U | obs
        u_med = nbinom.ppf(0.5, r_post, q_succ)
        # Verify median property: CDF(u_med) >= 0.5 and CDF(u_med - 1) < 0.5
        assert np.all(nbinom.cdf(u_med, r_post, q_succ) >= 0.5 - 1e-12)
        pos_u = u_med > 0
        if np.any(pos_u):
            assert np.all(nbinom.cdf(u_med[pos_u] - 1, r_post[pos_u], q_succ[pos_u]) < 0.5 + 1e-12)
        preds[name] = obs + u_med

    b_ix = load_bootstrap_indices()[13]
    rows = []
    strata = [
        ("all", np.ones(len(m), dtype=bool)),
        ("obs_zero", obs == 0),
        ("obs_positive", obs > 0),
    ]
    for sname, mask in strata:
        for method, yhat in preds.items():
            err = yhat[mask] - truth[mask]
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            mean_bias = float(np.mean(err))
            total_bias = float(np.sum(err))
            row = dict(
                stratum=sname,
                n=int(mask.sum()),
                method=method,
                estimator="median" if method.endswith("_med") else ("mean" if method in ("N2", "N3", "N4") else "point"),
                rmse=rmse,
                mae=mae,
                mean_bias=mean_bias,
                total_bias=total_bias,
                actual_mean=float(truth[mask].mean()),
                pred_mean=float(yhat[mask].mean()),
                pred_zero_share=float(np.mean(yhat[mask] == 0)),
            )
            # Add 13w block bootstrap delta vs N3 and N0 on 'all'
            if sname == "all" and method in ("N3_med", "N2_med", "N4_med", "N3", "N1"):
                se_w = ((yhat - truth) ** 2).reshape(157, G).mean(1)
                ae_w = np.abs(yhat - truth).reshape(157, G).mean(1)
                for ref_name in ("N0", "N3"):
                    ref = preds[ref_name]
                    r_se_w = ((ref - truth) ** 2).reshape(157, G).mean(1)
                    r_ae_w = np.abs(ref - truth).reshape(157, G).mean(1)
                    d_rmse = np.sqrt(se_w[b_ix].mean(1)) - np.sqrt(r_se_w[b_ix].mean(1))
                    d_mae = ae_w[b_ix].mean(1) - r_ae_w[b_ix].mean(1)
                    row[f"dRMSE_vs_{ref_name}_lo"] = float(np.quantile(d_rmse, 0.025))
                    row[f"dRMSE_vs_{ref_name}_hi"] = float(np.quantile(d_rmse, 0.975))
                    row[f"dMAE_vs_{ref_name}_lo"] = float(np.quantile(d_mae, 0.025))
                    row[f"dMAE_vs_{ref_name}_hi"] = float(np.quantile(d_mae, 0.975))
            rows.append(row)

    out = pd.DataFrame(rows)
    save_csv(out, "eb_median_supplement")
    # Save per-row N3 vs N3_med weekly series for Fig 5
    wk_df = pd.DataFrame(
        dict(
            week_start=WEEKS[VAL_IDX:],
            N0_rmse=np.sqrt(((preds["N0"] - truth) ** 2).reshape(157, G).mean(1)),
            N3_rmse=np.sqrt(((preds["N3"] - truth) ** 2).reshape(157, G).mean(1)),
            N3_med_rmse=np.sqrt(((preds["N3_med"] - truth) ** 2).reshape(157, G).mean(1)),
            N0_mae=np.abs(preds["N0"] - truth).reshape(157, G).mean(1),
            N3_mae=np.abs(preds["N3"] - truth).reshape(157, G).mean(1),
            N3_med_mae=np.abs(preds["N3_med"] - truth).reshape(157, G).mean(1),
        )
    )
    wk_df.to_csv(O / "cache" / "eb_median_weekly.csv", index=False)
    print("=== EB Median Supplement (all) ===")
    print(out[out.stratum == "all"][["method", "rmse", "mae", "mean_bias", "total_bias"]].to_string(index=False))
    return out


def run_phase11a_audits() -> dict:
    # Audit 1: Extreme CBG-week contributing ~33.04% SSE of N3
    nc = pd.read_parquet(
        P11A / "nowcasting_predictions.parquet",
        filters=[("H", "=", 180), ("field", "=", "lag1")],
    )
    nc["n3_se"] = (nc["N3"] - nc["truth"]) ** 2
    total_sse = float(nc["n3_se"].sum())
    nc["n3_sse_share"] = nc["n3_se"] / total_sse
    top10 = nc.nlargest(10, "n3_se").copy()
    top1 = top10.iloc[0]

    e = load_p11a_events()
    occ_start = pd.Timestamp(top1["week_start"]) - pd.Timedelta(weeks=1)
    occ_end = occ_start + pd.Timedelta(days=6)
    ev_top1 = e[
        (e["geoid"] == top1["geoid"])
        & (e["o"] >= occ_start)
        & (e["o"] <= occ_end)
        & (e["delay"] >= 0)
        & (e["age"] <= 186)
    ].copy()

    # Check crime types, occurred dates, report dates, delay quantiles
    crime_counts = ev_top1["crime"].value_counts().to_dict()
    occ_date_counts = {str(k.date()): int(v) for k, v in ev_top1["o"].value_counts().sort_index().items()}
    rep_date_top5 = {str(k.date()): int(v) for k, v in ev_top1["r"].value_counts().head(5).items()}
    delay_q = {
        f"q{q}": float(ev_top1["delay"].quantile(q / 100.0)) for q in (0, 25, 50, 75, 90, 95, 100)
    }
    # Also check same CBG historical weekly mean & max in other weeks
    cbg_hist = e[(e["geoid"] == top1["geoid"]) & (e["delay"] >= 0) & (e["age"] <= 186)].groupby("w").size()
    cbg_oct_weeks = (
        e[(e["geoid"] == top1["geoid"]) & (e["o"].dt.month == 10) & (e["delay"] >= 0) & (e["age"] <= 186)]
        .groupby(e["o"].dt.year)
        .size()
        .to_dict()
    )

    # Audit 2: Why Phase 11A Oracle RMSE (1.407842) > F0 (1.394787) / F4 (1.374884)
    dp = pd.read_parquet(P11A / "downstream_predictions.parquet")
    piv = dp.pivot(index=["week_start", "geoid", "actual_count", "quarter"], columns="model", values="predicted_count").reset_index()
    y = piv["actual_count"].to_numpy(np.float64)
    se_oracle = (piv["Oracle"].to_numpy(np.float64) - y) ** 2
    se_f0 = (piv["F0"].to_numpy(np.float64) - y) ** 2
    se_f4 = (piv["F4"].to_numpy(np.float64) - y) ** 2
    piv["se_Oracle"] = se_oracle
    piv["se_F0"] = se_f0
    piv["se_F4"] = se_f4
    piv["diff_Oracle_minus_F0"] = se_oracle - se_f0

    top_oracle_loss = piv.nlargest(15, "diff_Oracle_minus_F0")[
        ["week_start", "geoid", "quarter", "actual_count", "F0", "F3", "F4", "Oracle", "se_F0", "se_Oracle", "diff_Oracle_minus_F0"]
    ].copy()

    # Check RMSE excluding the extreme CBG-week and its immediate following weeks (Oct 2019 ACL Fest)
    extreme_geoid = str(top1["geoid"])
    mask_no_acl = ~((piv["geoid"] == extreme_geoid) & (piv["week_start"].between("2019-09-30", "2019-10-28")))
    mask_no_extreme_week = ~(piv["week_start"] == pd.Timestamp("2019-09-30"))
    mask_no_next_week = ~(piv["week_start"] == pd.Timestamp("2019-10-07"))
    mask_no_oct_cbg = ~((piv["geoid"] == extreme_geoid) & (piv["week_start"].dt.month == 10))

    rmse_check = {}
    for label, msk in [
        ("full_94671", np.ones(len(piv), dtype=bool)),
        ("drop_top1_cbg_2019oct_5wks", mask_no_acl),
        ("drop_week_2019_09_30", mask_no_extreme_week),
        ("drop_week_2019_10_07", mask_no_next_week),
        ("drop_top1_cbg_all_oct", mask_no_oct_cbg),
    ]:
        rmse_check[label] = {
            mod: float(np.sqrt(np.mean((piv.loc[msk, mod] - piv.loc[msk, "actual_count"]) ** 2)))
            for mod in ("F0", "F1", "F2", "F3", "F4", "Oracle")
        }

    # Check Oracle vs F0 around the ACL week (2019-09-23 to 2019-10-28) for that exact CBG
    cbg_trace = piv[
        (piv["geoid"] == extreme_geoid)
        & (piv["week_start"].between("2019-09-23", "2019-10-28"))
    ][["week_start", "geoid", "actual_count", "F0", "F3", "F4", "Oracle", "diff_Oracle_minus_F0"]].copy()

    # Audit 3: F4 vs F0 13w / 4w / 26w paired block bootstrap 95% CI
    ix_map = load_bootstrap_indices()
    f_boot_rows = []
    for block, ix in ix_map.items():
        for cand, ref in [("F4", "F0"), ("F3", "F0"), ("Oracle", "F0"), ("F4", "F3")]:
            se_c = ((piv[cand] - piv["actual_count"]) ** 2).to_numpy().reshape(157, G).mean(1)
            se_r = ((piv[ref] - piv["actual_count"]) ** 2).to_numpy().reshape(157, G).mean(1)
            ae_c = np.abs(piv[cand] - piv["actual_count"]).to_numpy().reshape(157, G).mean(1)
            ae_r = np.abs(piv[ref] - piv["actual_count"]).to_numpy().reshape(157, G).mean(1)
            u_c = np.maximum(piv[cand].to_numpy(), 1e-6)
            u_r = np.maximum(piv[ref].to_numpy(), 1e-6)
            yv = piv["actual_count"].to_numpy()
            dev_c = (2.0 * (xlogy(yv, yv / u_c) - yv + u_c)).reshape(157, G).mean(1)
            dev_r = (2.0 * (xlogy(yv, yv / u_r) - yv + u_r)).reshape(157, G).mean(1)
            for met, vc, vr, is_rmse in [
                ("rmse", se_c, se_r, True),
                ("poisson_deviance", dev_c, dev_r, False),
                ("mae", ae_c, ae_r, False),
            ]:
                p_c = float(np.sqrt(vc.mean()) if is_rmse else vc.mean())
                p_r = float(np.sqrt(vr.mean()) if is_rmse else vr.mean())
                d_draws = (np.sqrt(vc[ix].mean(1)) - np.sqrt(vr[ix].mean(1))) if is_rmse else (vc[ix].mean(1) - vr[ix].mean(1))
                lo, hi = np.quantile(d_draws, [0.025, 0.975])
                f_boot_rows.append(
                    dict(
                        audit_type="f_bootstrap",
                        comparison=f"{cand}-{ref}",
                        metric=met,
                        block=block,
                        candidate=p_c,
                        reference=p_r,
                        delta=p_c - p_r,
                        relative_gain_pct=100.0 * (p_r - p_c) / abs(p_r),
                        ci_lower=float(lo),
                        ci_upper=float(hi),
                        excludes_zero=bool(lo > 0 or hi < 0),
                    )
                )

    # Also check F4 vs F0 bootstrap after removing ACL 2019-10-07 week (week idx)
    week_dates = pd.Series(WEEKS[VAL_IDX:])
    save_csv(f_boot_rows, "phase11a_audit_supplement")

    summary = dict(
        extreme_cbg_week=dict(
            issue_week=str(pd.Timestamp(top1["week_start"]).date()),
            occurred_week_start=str(occ_start.date()),
            occurred_week_end=str(occ_end.date()),
            geoid=extreme_geoid,
            truth_180d=int(top1["truth"]),
            observed_lag1=int(top1["N0"]),
            estimated_p=float(top1["p"]),
            prior_mu=float(top1["prior"]),
            N3_pred=float(top1["N3"]),
            N3_sse=float(top1["n3_se"]),
            N3_sse_share_pct=float(100.0 * top1["n3_sse_share"]),
            top10_sse_share_pct=float(100.0 * top10["n3_sse_share"].sum()),
            n_events_verified=int(len(ev_top1)),
            n_distinct_occurred_dates=int(ev_top1["o"].nunique()),
            n_distinct_report_dates=int(ev_top1["r"].nunique()),
            crime_counts=crime_counts,
            occurred_date_counts=occ_date_counts,
            top5_report_dates=rep_date_top5,
            delay_quantiles=delay_q,
            cbg_all_weeks_mean=float(cbg_hist.mean()),
            cbg_all_weeks_median=float(cbg_hist.median()),
            cbg_all_weeks_max=int(cbg_hist.max()),
            cbg_october_by_year={int(k): int(v) for k, v in cbg_oct_weeks.items()},
        ),
        oracle_audit=dict(
            rmse_slices=rmse_check,
            total_sse_oracle_minus_f0=float(se_oracle.sum() - se_f0.sum()),
            top1_oracle_loss_row=top_oracle_loss.iloc[0].astype(str).to_dict(),
            top5_oracle_loss_rows=top_oracle_loss.head(5).astype(str).to_dict(orient="records"),
            acl_cbg_trace=cbg_trace.astype(str).to_dict(orient="records"),
        ),
        f4_vs_f0_13w=[r for r in f_boot_rows if r["comparison"] == "F4-F0" and r["block"] == 13],
    )
    (O / "phase11a_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Extreme CBG-Week Audit ===")
    print(json.dumps(summary["extreme_cbg_week"], indent=2, ensure_ascii=False))
    print("\n=== Oracle vs F0/F4 RMSE Slices ===")
    print(pd.DataFrame(rmse_check).T.round(6).to_string())
    print("\n=== ACL CBG Forecast Trace ===")
    print(cbg_trace.to_string(index=False))
    print("\n=== Top 5 Rows Where Oracle Loses to F0 ===")
    print(top_oracle_loss.head(5).to_string(index=False))
    print("\n=== F4 vs F0 13w Bootstrap ===")
    print(pd.DataFrame(summary["f4_vs_f0_13w"]).to_string(index=False))
    return summary


if __name__ == "__main__":
    run_eb_median_supplement()
    run_phase11a_audits()
