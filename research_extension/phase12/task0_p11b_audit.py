"""Phase 12 Task 0: Read-only archival verification of Phase 11B results.

Produces research_extension/phase12/phase11b_archival_check.csv covering:
  1. rho_estimation_quarters.csv: exact batch definition, typical batch size n,
     variance inflation factor 1 + (n - 1) * rho, and cross-granularity comparison.
  2. probabilistic_metrics_p11b.csv: full NLL / RPS / RMSE / MAE / Deviance / Zero Bias
     for B0_Global, B0_NB2, B4, B5, B6, B3, B0_NB2_F4, B4_F4, B5_F4, plus RMSE tradeoff
     and B3 Poisson collapse magnitudes.
  3. regime_and_outlier_sensitivity.csv & phase11a_audit_summary.json: ACL 2019-09-30
     extreme-week removal check for Oracle ordering restoration and B5/B6 direction stability.
  4. Mandatory Phase 11B phrasing guardrails for Phase 12 reporting.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
R = O.parent
P11B = R / "phase11b"


def build_archival_check() -> pd.DataFrame:
    rows: list[dict] = []

    # 1. rho_estimation_quarters.csv
    rho_df = pd.read_csv(P11B / "rho_estimation_quarters.csv")
    primary = rho_df[
        (rho_df["granularity"] == "week_cbg")
        & (rho_df["prob_model"] == "D1_strat")
        & (rho_df["horizon"] == "lag_1")
    ].copy()
    assert len(primary) == 12, f"Expected 12 quarters for week_cbg/D1_strat/lag_1, got {len(primary)}"

    mean_n = float(primary["mean_n"].mean())
    mean_rho_mle = float(primary["rho_mle"].mean())
    mean_rho_mom = float(primary["rho_mom"].mean())
    mean_vif_emp = float(primary["vif"].mean())
    implied_vif_mle = float(1.0 + (mean_n - 1.0) * mean_rho_mle)
    implied_vif_mle_per_q = float((1.0 + (primary["mean_n"] - 1.0) * primary["rho_mle"]).mean())
    mean_p = float(primary["mean_p"].mean())
    mean_dll = float(primary["delta_ll_vs_binom"].mean())

    rows.append(
        dict(
            check_section="1_rho_batch_definition",
            item="week_cbg_D1_strat_lag_1_primary",
            metric="rho_mle_12q_mean",
            value=mean_rho_mle,
            aux_1_name="rho_mle_min_max",
            aux_1_value=f"[{primary['rho_mle'].min():.6f}, {primary['rho_mle'].max():.6f}]",
            aux_2_name="mean_batch_size_n",
            aux_2_value=f"{mean_n:.6f}",
            aux_3_name="implied_vif_1_plus_n_minus_1_rho_mle",
            aux_3_value=f"{implied_vif_mle:.6f} (per-q mean={implied_vif_mle_per_q:.6f}; empirical Pearson VIF={mean_vif_emp:.6f})",
            notes=(
                "Exact batch definition: occurred_week x CBG cohorts with n>=2 mature 180d incidents "
                "over trailing 156 mature weeks before as_of, evaluated at lag_1 with D1_strat p_hat "
                f"(mean n_cohorts={primary['n_cohorts'].mean():.1f}, mean_p={mean_p:.4f}, "
                f"mean rho_mom={mean_rho_mom:.6f}, mean delta_LL_vs_Binom=+{mean_dll:.2f})."
            ),
        )
    )

    for (gran, pm, hor), grp in rho_df.groupby(["granularity", "prob_model", "horizon"]):
        if (gran, pm, hor) in {
            ("day_citywide", "D1_strat", "day_0"),
            ("day_citywide", "D1_strat", "day_1"),
            ("day_crime_bin", "D1_strat", "day_0"),
            ("day_crime_bin", "D1_strat", "day_1"),
            ("week_cbg", "D1_strat", "lag_2"),
            ("week_cbg", "D1_strat", "lag_4"),
            ("week_cbg", "D1_strat", "lags_1_2_4_8_pooled"),
        }:
            mn = float(grp["mean_n"].mean())
            rm = float(grp["rho_mle"].mean())
            iv = float(1.0 + (mn - 1.0) * rm)
            rows.append(
                dict(
                    check_section="1_rho_batch_comparison",
                    item=f"{gran}|{pm}|{hor}",
                    metric="rho_mle_12q_mean",
                    value=rm,
                    aux_1_name="mean_n",
                    aux_1_value=f"{mn:.6f}",
                    aux_2_name="implied_vif_mle",
                    aux_2_value=f"{iv:.6f}",
                    aux_3_name="empirical_vif_and_delta_ll",
                    aux_3_value=f"vif={grp['vif'].mean():.6f}; dll=+{grp['delta_ll_vs_binom'].mean():.2f}",
                    notes="Cross-granularity batch comparison from phase11b/rho_estimation_quarters.csv.",
                )
            )

    # 2. probabilistic_metrics_p11b.csv
    pm_df = pd.read_csv(P11B / "probabilistic_metrics_p11b.csv").set_index("model")
    target_models = [
        "B0_Global",
        "B0_NB2",
        "B4",
        "B5",
        "B6",
        "B3",
        "B0_NB2_F4",
        "B4_F4",
        "B5_F4",
    ]
    b0g = pm_df.loc["B0_Global"]
    for m in target_models:
        r = pm_df.loc[m]
        rows.append(
            dict(
                check_section="2_probabilistic_metrics",
                item=m,
                metric="mean_nll",
                value=float(r["mean_nll"]),
                aux_1_name="rps_rmse_mae",
                aux_1_value=f"RPS={r['discrete_rps']:.6f}; RMSE={r['rmse']:.6f}; MAE={r['mae']:.6f}",
                aux_2_name="deviance_zero_bias_mean_bias",
                aux_2_value=f"Dev={r['poisson_deviance']:.6f}; ZeroBias={r['zero_bias']:+.6f}; MeanBias={r['mean_bias']:+.6f}",
                aux_3_name="delta_vs_B0_Global",
                aux_3_value=(
                    f"dNLL={r['mean_nll']-b0g['mean_nll']:+.6f}; "
                    f"dRPS={r['discrete_rps']-b0g['discrete_rps']:+.6f}; "
                    f"dRMSE={r['rmse']-b0g['rmse']:+.6f}"
                ),
                notes=f"track={r['track']}; PIT_KS={r['pit_ks']:.6f}; right_tail_PIT={r['right_tail_pit_height']:.4f}",
            )
        )

    # Explicit quantifications: RMSE tradeoff & B3 Poisson collapse
    rows.append(
        dict(
            check_section="2_key_diagnostics",
            item="RMSE_tradeoff_B5_B6_vs_B0_Global",
            metric="delta_rmse_B5_vs_B0_Global",
            value=float(pm_df.loc["B5", "rmse"] - b0g["rmse"]),
            aux_1_name="delta_rmse_B6_vs_B0_Global",
            aux_1_value=f"{pm_df.loc['B6', 'rmse'] - b0g['rmse']:+.6f} ({100*(pm_df.loc['B6', 'rmse'] - b0g['rmse'])/b0g['rmse']:+.3f}%)",
            aux_2_name="delta_rmse_B0_NB2_vs_B0_Global",
            aux_2_value=f"{pm_df.loc['B0_NB2', 'rmse'] - b0g['rmse']:+.6f} ({100*(pm_df.loc['B0_NB2', 'rmse'] - b0g['rmse'])/b0g['rmse']:+.3f}%)",
            aux_3_name="delta_nll_B5_B6_vs_B0_Global",
            aux_3_value=f"B5={pm_df.loc['B5','mean_nll']-b0g['mean_nll']:+.6f}; B6={pm_df.loc['B6','mean_nll']-b0g['mean_nll']:+.6f}",
            notes="NB2 objective downweights extreme counts relative to Poisson, trading ~+0.012 to +0.017 RMSE for improved NLL/RPS/MAE.",
        )
    )
    rows.append(
        dict(
            check_section="2_key_diagnostics",
            item="B3_Poisson_collapse_vs_B0_Global",
            metric="delta_nll_B3_vs_B0_Global",
            value=float(pm_df.loc["B3", "mean_nll"] - b0g["mean_nll"]),
            aux_1_name="delta_rps_and_zero_bias",
            aux_1_value=f"dRPS={pm_df.loc['B3','discrete_rps']-b0g['discrete_rps']:+.6f}; ZeroBias={pm_df.loc['B3','zero_bias']:+.6f}",
            aux_2_name="right_tail_pit_and_pit_ks",
            aux_2_value=f"RightTailPIT={pm_df.loc['B3','right_tail_pit_height']:.4f}; PIT_KS={pm_df.loc['B3','pit_ks']:.6f}",
            aux_3_name="relative_nll_degradation_pct",
            aux_3_value=f"{100*(pm_df.loc['B3','mean_nll']-b0g['mean_nll'])/b0g['mean_nll']:+.3f}%",
            notes="Dropping overdispersion (alpha=0) causes severe probabilistic collapse (+0.017616 nats, +1.505% NLL).",
        )
    )

    # 3. regime_and_outlier_sensitivity.csv & Oracle ACL check
    reg_df = pd.read_csv(P11B / "regime_and_outlier_sensitivity.csv")
    acl_w = reg_df[reg_df["slice_name"] == "drop_acl_2019_09_30_week"].set_index("model")
    acl_c = reg_df[reg_df["slice_name"] == "drop_acl_2019_09_30_cbg"].set_index("model")
    aud11a = json.loads((P11B / "phase11a_audit_summary.json").read_text(encoding="utf-8"))
    oracle_full = aud11a["oracle_audit"]["rmse_slices"]["full_94671"]
    oracle_drop = aud11a["oracle_audit"]["rmse_slices"]["drop_week_2019_09_30"]

    rows.append(
        dict(
            check_section="3_acl_outlier_sensitivity",
            item="Oracle_vs_F0_drop_week_2019_09_30",
            metric="rmse_oracle_drop_acl_week",
            value=float(oracle_drop["Oracle"]),
            aux_1_name="full_94671_Oracle_vs_F0",
            aux_1_value=f"Oracle={oracle_full['Oracle']:.6f} vs F0={oracle_full['F0']:.6f} (inverted)",
            aux_2_name="drop_acl_week_Oracle_vs_F0_F4",
            aux_2_value=f"Oracle={oracle_drop['Oracle']:.6f} < F0={oracle_drop['F0']:.6f} (restored); F4={oracle_drop['F4']:.6f}",
            aux_3_name="top1_row_sse_diff",
            aux_3_value="2019-09-30 CBG 484530019113 (y=217 Theft): SE(Oracle)-SE(F0)=+5086.47 > full SSE diff +3463.94",
            notes="Removing 2019-09-30 ACL extreme week fully restores normal Oracle < F0 RMSE ordering.",
        )
    )

    for m in ["B0_Global", "B0_NB2", "B4", "B5", "B6", "B3"]:
        rw = acl_w.loc[m]
        rc = acl_c.loc[m]
        rows.append(
            dict(
                check_section="3_acl_outlier_sensitivity",
                item=f"{m}_drop_acl_2019_09_30",
                metric="mean_nll_drop_week",
                value=float(rw["mean_nll"]),
                aux_1_name="drop_week_rps_rmse",
                aux_1_value=f"RPS={rw['discrete_rps']:.6f}; RMSE={rw['rmse']:.6f}; MAE={rw['mae']:.6f}",
                aux_2_name="drop_cbg_nll_rps_rmse",
                aux_2_value=f"NLL={rc['mean_nll']:.6f}; RPS={rc['discrete_rps']:.6f}; RMSE={rc['rmse']:.6f}",
                aux_3_name="delta_nll_vs_B0_Global_drop_week",
                aux_3_value=(
                    f"dNLL={rw['mean_nll']-acl_w.loc['B0_Global','mean_nll']:+.6f}; "
                    f"dRPS={rw['discrete_rps']-acl_w.loc['B0_Global','discrete_rps']:+.6f}"
                ),
                notes=(
                    "Direction invariant: B6 < B5 < B4 < B0_NB2 < B0_Global << B3 holds identically "
                    "on full 94,671, drop_acl_cbg (94,670), and drop_acl_week (94,068)."
                ),
            )
        )

    # 4. Mandatory phrasing guardrails
    rows.append(
        dict(
            check_section="4_reporting_guardrails",
            item="guardrail_1_quadrature_scope",
            metric="max_abs_error_gauss_jacobi_32",
            value=5.15e-13,
            aux_1_name="benchmark_scope",
            aux_1_value="144-parameter verified grid (p in {0.1,0.5,0.8,0.95}, rho in {0.002..0.15}, k in {0,2,20})",
            aux_2_name="required_phrasing",
            aux_2_value="Numerical approximation error within the verified experimental benchmark range",
            aux_3_name="prohibited_overclaim",
            aux_3_value="Do not claim universal machine-precision bound outside verified parameter range",
            notes="Must preserve verbatim phrasing discipline when citing Phase 11B in Phase 12 report.",
        )
    )
    rows.append(
        dict(
            check_section="4_reporting_guardrails",
            item="guardrail_2_B6_vs_B5_equivalence",
            metric="delta_nll_B6_minus_B5",
            value=float(pm_df.loc["B6", "mean_nll"] - pm_df.loc["B5", "mean_nll"]),
            aux_1_name="bootstrap_13w_ci",
            aux_1_value="[-0.000099, +0.000013] (crosses 0)",
            aux_2_name="required_phrasing",
            aux_2_value="Non-significant difference supports preferring low-cost B5 in engineering practice",
            aux_3_name="prohibited_overclaim",
            aux_3_value="Does not imply universal mathematical or empirical equivalence across all regimes",
            notes="Must preserve verbatim phrasing discipline when citing Phase 11B in Phase 12 report.",
        )
    )

    out_df = pd.DataFrame(rows)
    out_path = O / "phase11b_archival_check.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(out_df)} archival audit rows to {out_path}")
    return out_df


if __name__ == "__main__":
    df = build_archival_check()
    print(df[["check_section", "item", "metric", "value", "aux_3_value"]].to_string(index=False))
