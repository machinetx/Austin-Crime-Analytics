"""Task 4: 3-tier Temporal Autocorrelation & Seasonality Residual Diagnostics.

Strictly prohibits concatenating distinct CBGs into a single time series.
Analyzes independently:
  Tier 1: 603 independent per-CBG 157-week series (ACF, PACF, Ljung-Box + BH-FDR)
  Tier 2: 1 citywide weekly aggregate 157-week series + monthly/quarterly seasonal drift
  Tier 3: Forecast-time-visible historical intensity strata
"""

import json
import time

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf as sm_acf
from statsmodels.tsa.stattools import pacf as sm_pacf

from common import (
    MODELS,
    N_CBG,
    N_WEEKS,
    R,
    bh_fdr,
    intensity_bins,
    load_aligned_data,
    save_csv,
    to_matrix,
)

LAGS = [1, 2, 4, 8, 13, 26, 52]
MAX_LAG = max(LAGS)


def compute_series_acf_pacf_lb(x, lags=LAGS):
    """Compute exact ACF, Yule-Walker PACF, and Ljung-Box for a single 1D series.

    Returns dict with zero_variance flag; never concatenates across entities.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    var = float(np.var(arr, ddof=0))
    if not np.isfinite(arr).all() or var <= 1e-12:
        return dict(
            zero_variance=True,
            n=n,
            acf={k: np.nan for k in lags},
            pacf={k: np.nan for k in lags},
            acf_p={k: np.nan for k in lags},
            lb_stat={k: np.nan for k in lags},
            lb_p={k: np.nan for k in lags},
        )

    acf_vals = sm_acf(arr, nlags=max(lags), fft=False)
    pacf_vals = sm_pacf(arr, nlags=max(lags), method="ywm")
    lb = acorr_ljungbox(arr, lags=lags, return_df=True)
    # Approximate white-noise two-sided z-test p-value for individual lag ACF: SE = 1/sqrt(n)
    se = 1.0 / np.sqrt(n)
    acf_out, pacf_out, acf_p_out, lb_stat_out, lb_p_out = {}, {}, {}, {}, {}
    for k in lags:
        rk = float(acf_vals[k])
        acf_out[k] = rk
        pacf_out[k] = float(pacf_vals[k])
        acf_p_out[k] = float(2.0 * (1.0 - sp_stats.norm.cdf(abs(rk) / se)))
        lb_stat_out[k] = float(lb.loc[k, "lb_stat"])
        lb_p_out[k] = float(lb.loc[k, "lb_pvalue"])

    return dict(
        zero_variance=False,
        n=n,
        acf=acf_out,
        pacf=pacf_out,
        acf_p=acf_p_out,
        lb_stat=lb_stat_out,
        lb_p=lb_p_out,
    )


def analyze_cbg_panel(X_mat, geoids, init_intensity, init_bin, series_name, rtype):
    """Run Tier-1 independent per-CBG ACF/PACF/Ljung-Box over N_CBG rows of length T."""
    n_cbg, n_wks = X_mat.shape
    assert n_cbg == len(geoids)
    rows = []
    for i, g in enumerate(geoids):
        res = compute_series_acf_pacf_lb(X_mat[i], LAGS)
        row = dict(
            series=series_name,
            residual_type=rtype,
            geoid=str(g),
            init_intensity_52w=float(init_intensity[i]),
            init_intensity_bin=str(init_bin[i]),
            n_weeks=n_wks,
            zero_variance=res["zero_variance"],
            series_mean=float(X_mat[i].mean()),
            series_sd=float(X_mat[i].std(ddof=1)),
        )
        for k in LAGS:
            row[f"acf_{k}"] = res["acf"][k]
            row[f"pacf_{k}"] = res["pacf"][k]
            row[f"acf_p_{k}"] = res["acf_p"][k]
            row[f"lb_stat_{k}"] = res["lb_stat"][k]
            row[f"lb_p_{k}"] = res["lb_p"][k]
        rows.append(row)

    df = pd.DataFrame(rows)
    # BH-FDR across all valid CBGs at each lag
    for k in LAGS:
        df[f"acf_q_{k}"] = bh_fdr(df[f"acf_p_{k}"].to_numpy())
        df[f"lb_q_{k}"] = bh_fdr(df[f"lb_p_{k}"].to_numpy())
    return df


def summarize_cbg_acf(cbg_df):
    rows = []
    for (s, rt), g in cbg_df.groupby(["series", "residual_type"], sort=False):
        n_total = len(g)
        n_zero = int(g["zero_variance"].sum())
        valid = g[~g["zero_variance"]]
        n_valid = len(valid)
        for k in LAGS:
            a = valid[f"acf_{k}"].to_numpy(dtype=np.float64)
            pa = valid[f"pacf_{k}"].to_numpy(dtype=np.float64)
            q25, q50, q75 = np.nanpercentile(a, [25, 50, 75])
            rows.append(
                dict(
                    level="cbg",
                    stratum="all",
                    series=s,
                    residual_type=rt,
                    lag=k,
                    n_total=n_total,
                    n_valid=n_valid,
                    n_zero_var=n_zero,
                    mean_acf=float(np.nanmean(a)),
                    median_acf=float(q50),
                    iqr_acf=float(q75 - q25),
                    sd_acf=float(np.nanstd(a, ddof=1)),
                    mean_pacf=float(np.nanmean(pa)),
                    median_pacf=float(np.nanmedian(pa)),
                    pct_acf_pos=float(np.mean(a > 0)),
                    pct_acf_raw_005=float(np.mean(valid[f"acf_p_{k}"] < 0.05)),
                    pct_acf_fdr_005=float(np.mean(valid[f"acf_q_{k}"] < 0.05)),
                    pct_lb_raw_005=float(np.mean(valid[f"lb_p_{k}"] < 0.05)),
                    pct_lb_fdr_005=float(np.mean(valid[f"lb_q_{k}"] < 0.05)),
                )
            )
    return pd.DataFrame(rows)


def summarize_intensity_acf(cbg_df):
    rows = []
    for (s, rt, ibin), g in cbg_df.groupby(["series", "residual_type", "init_intensity_bin"], sort=False):
        n_total = len(g)
        n_zero = int(g["zero_variance"].sum())
        valid = g[~g["zero_variance"]]
        n_valid = len(valid)
        for k in LAGS:
            a = valid[f"acf_{k}"].to_numpy(dtype=np.float64)
            pa = valid[f"pacf_{k}"].to_numpy(dtype=np.float64)
            if n_valid > 0:
                q25, q50, q75 = np.nanpercentile(a, [25, 50, 75])
                row = dict(
                    level="intensity_stratum",
                    stratum=str(ibin),
                    series=s,
                    residual_type=rt,
                    lag=k,
                    n_total=n_total,
                    n_valid=n_valid,
                    n_zero_var=n_zero,
                    mean_acf=float(np.nanmean(a)),
                    median_acf=float(q50),
                    iqr_acf=float(q75 - q25),
                    sd_acf=float(np.nanstd(a, ddof=1)) if n_valid > 1 else np.nan,
                    mean_pacf=float(np.nanmean(pa)),
                    median_pacf=float(np.nanmedian(pa)),
                    pct_acf_pos=float(np.mean(a > 0)),
                    pct_acf_raw_005=float(np.mean(valid[f"acf_p_{k}"] < 0.05)),
                    pct_acf_fdr_005=float(np.mean(valid[f"acf_q_{k}"] < 0.05)),
                    pct_lb_raw_005=float(np.mean(valid[f"lb_p_{k}"] < 0.05)),
                    pct_lb_fdr_005=float(np.mean(valid[f"lb_q_{k}"] < 0.05)),
                )
            else:
                row = dict(
                    level="intensity_stratum",
                    stratum=str(ibin),
                    series=s,
                    residual_type=rt,
                    lag=k,
                    n_total=n_total,
                    n_valid=0,
                    n_zero_var=n_zero,
                )
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    t0 = time.perf_counter()
    bundle = load_aligned_data()
    weeks = bundle["weeks"]
    geoids = bundle["geoids"]
    y = bundle["y"]
    raw_res = bundle["raw_res"]
    pearson_res = bundle["pearson_res"]
    feat = bundle["feat"]

    # Forecast-time-visible initial intensity at 2017-01-02 (strictly pre-validation as-of 52w mean)
    init_intensity = feat.loc[weeks[0]].loc[geoids, "total_rolling_mean_52"].to_numpy(dtype=np.float64)
    init_bin = intensity_bins(pd.Series(init_intensity)).astype(str).to_numpy()

    targets = [("actual_count", "count", to_matrix(y, weeks, geoids))]
    for m in MODELS:
        targets.append((m, "raw", to_matrix(raw_res[m], weeks, geoids)))
        targets.append((m, "pearson", to_matrix(pearson_res[m], weeks, geoids)))

    # Tier 1: Per-CBG independent series
    cbg_parts = []
    for s, rt, X in targets:
        cbg_parts.append(analyze_cbg_panel(X, geoids, init_intensity, init_bin, s, rt))
    cbg_df = pd.concat(cbg_parts, ignore_index=True)
    cbg_df.to_parquet(R / "temporal_acf_cbg.parquet", index=False)

    tier1_sum = summarize_cbg_acf(cbg_df)
    tier3_sum = summarize_intensity_acf(cbg_df)

    # Tier 2: Citywide weekly aggregate series (157 weeks)
    city_rows = []
    seasonal_rows = []
    dt = pd.DatetimeIndex(weeks)
    months = dt.month
    quarters = dt.to_period("Q").astype(str)
    cal_quarters = "Q" + dt.quarter.astype(str)

    for s, rt, X in targets:
        # Weekly citywide total for counts & raw residuals; weekly mean for Pearson residuals
        agg = X.mean(axis=0) if rt == "pearson" else X.sum(axis=0)
        res = compute_series_acf_pacf_lb(agg, LAGS)
        for k in LAGS:
            city_rows.append(
                dict(
                    level="citywide",
                    stratum="all",
                    series=s,
                    residual_type=rt,
                    lag=k,
                    n_total=1,
                    n_valid=0 if res["zero_variance"] else 1,
                    n_zero_var=1 if res["zero_variance"] else 0,
                    mean_acf=res["acf"][k],
                    median_acf=res["acf"][k],
                    iqr_acf=0.0,
                    sd_acf=np.nan,
                    mean_pacf=res["pacf"][k],
                    median_pacf=res["pacf"][k],
                    pct_acf_pos=float(res["acf"][k] > 0) if np.isfinite(res["acf"][k]) else np.nan,
                    pct_acf_raw_005=float(res["acf_p"][k] < 0.05) if np.isfinite(res["acf_p"][k]) else np.nan,
                    pct_acf_fdr_005=np.nan,
                    pct_lb_raw_005=float(res["lb_p"][k] < 0.05) if np.isfinite(res["lb_p"][k]) else np.nan,
                    pct_lb_fdr_005=np.nan,
                    acf_p_city=res["acf_p"][k],
                    lb_stat_city=res["lb_stat"][k],
                    lb_p_city=res["lb_p"][k],
                )
            )
        # Monthly & quarterly seasonal drift (using weekly mean residual per CBG for interpretability)
        wk_mean = X.mean(axis=0)
        wk_sum = X.sum(axis=0)
        for dim_name, labels in [("month", months), ("cal_quarter", cal_quarters), ("year_quarter", quarters)]:
            tmp = pd.DataFrame(dict(grp=labels, wk_mean=wk_mean, wk_sum=wk_sum))
            for grp, g in tmp.groupby("grp", sort=True):
                seasonal_rows.append(
                    dict(
                        series=s,
                        residual_type=rt,
                        dim=dim_name,
                        period=str(grp),
                        n_weeks=len(g),
                        mean_per_cbg=float(g["wk_mean"].mean()),
                        sd_per_cbg=float(g["wk_mean"].std(ddof=1)) if len(g) > 1 else np.nan,
                        mean_city_sum=float(g["wk_sum"].mean()),
                    )
                )

    city_df = pd.DataFrame(city_rows)
    summary_all = pd.concat([tier1_sum, city_df, tier3_sum], ignore_index=True)
    save_csv(summary_all, "temporal_acf_summary")
    save_csv(seasonal_rows, "temporal_seasonal_drift")

    elapsed = time.perf_counter() - t0
    (R / "temporal_timing.json").write_text(json.dumps(dict(total_sec=elapsed), indent=2), encoding="utf-8")

    print("=== Task 4 Complete ===")
    print(f"Elapsed: {elapsed:.2f}s")
    print("\n--- Tier 1: Per-CBG ACF & Ljung-Box BH-FDR Summary (Actual & Raw Residuals) ---")
    sub1 = tier1_sum[tier1_sum["residual_type"].isin(["count", "raw"]) & tier1_sum["lag"].isin([1, 2, 4, 13, 52])]
    print(
        sub1[
            ["series", "lag", "n_valid", "n_zero_var", "mean_acf", "median_acf", "pct_acf_fdr_005", "pct_lb_fdr_005"]
        ].to_string(index=False)
    )
    print("\n--- Tier 2: Citywide Weekly Aggregate ACF & Ljung-Box (Actual & Raw Residuals) ---")
    sub2 = city_df[city_df["residual_type"].isin(["count", "raw"]) & city_df["lag"].isin([1, 2, 4, 13, 26, 52])]
    print(sub2[["series", "lag", "mean_acf", "mean_pacf", "acf_p_city", "lb_p_city"]].to_string(index=False))


if __name__ == "__main__":
    main()
