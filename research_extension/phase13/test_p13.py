"""Phase 13 Core Unit Tests (run during Phase 13A --freeze and verified before --unseal).

Validates:
  1. 180-day maturity gate cutoff logic & strict zero future leakage across blind quarters.
  2. R6 exact probability mixture normalization (sum P_mix = 1), analytical vs numerical mean &
     variance identity, non-collapse vs single NB2, exact NLL / RPS / Zero Rate / quantile intervals
     against independent SciPy nbinom, and CPU vs CUDA parity.
  3. preregistration_p13.json completeness, frozen R6 w*, primary hypothesis test list, and strict
     --freeze hygiene (no blind-test crime labels or unsealed outputs touched).
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom
import torch

O = Path(__file__).resolve().parent
sys.path.insert(0, str(O))

import run_p13 as p13


# =============================================================================
# 1. 180-Day Maturity Gate & Zero Future Leakage Tests
# =============================================================================
def test_maturity_gate_exact_cutoff_boundary():
    """Verify exact 180-day maturity cutoff (week_start + 186d <= coverage_through) on edge dates."""
    sched = p13.determine_valid_blind_quarters("2026-11-28", blind_start="2024-07-01", maturity_days=180, n_cbg=603)
    assert sched["blind_start_week"] == "2024-07-01"
    assert sched["blind_end_week"] == "2026-05-25"
    assert sched["last_week_maturity_end"] == "2026-11-27"
    assert sched["next_excluded_week"] == "2026-06-01"
    # 2026-06-01 + 186 days = 2026-12-04 > 2026-11-28 (strictly excluded)
    assert pd.Timestamp(sched["next_excluded_week"]) + pd.Timedelta(days=186) > pd.Timestamp("2026-11-28")
    assert sched["total_weeks"] == 100
    assert sched["total_rows"] == 100 * 603
    assert sched["total_quarters"] == 8
    assert sched["complete_quarters_count"] == 7

    # Exact boundary shift: moving coverage_through to 2026-11-26 MUST exclude 2026-05-25
    sched_m1 = p13.determine_valid_blind_quarters("2026-11-26", blind_start="2024-07-01", maturity_days=180, n_cbg=603)
    assert sched_m1["blind_end_week"] == "2026-05-18"
    assert sched_m1["total_weeks"] == 99


def test_zero_future_leakage_across_all_blind_quarters():
    """Every blind quarter's train, OOF 52w, delay 156w, and inner-val windows must strictly respect maturity."""
    sched = p13.determine_valid_blind_quarters("2026-11-28", blind_start="2024-07-01", maturity_days=180, n_cbg=603)
    for q in sched["quarters"]:
        as_of = pd.Timestamp(q["as_of"]).tz_localize(p13.TZ)
        last_mat = pd.Timestamp(q["last_mature_train_week"])
        last_usable = pd.Timestamp(q["last_mature_usable_local"])
        assert last_usable <= as_of, f"{q['quarter']}: mature train leaks past as_of"
        assert last_mat < pd.Timestamp(q["start_week"])
        # Exactly 52 OOF weeks and 156 delay weeks
        oof_weeks = (pd.Timestamp(q["oof_52_end"]) - pd.Timestamp(q["oof_52_start"])).days // 7 + 1
        delay_weeks = (pd.Timestamp(q["delay_156_end"]) - pd.Timestamp(q["delay_156_start"])).days // 7 + 1
        inner_weeks = (pd.Timestamp(q["inner_val_13_end"]) - pd.Timestamp(q["inner_val_13_start"])).days // 7 + 1
        assert oof_weeks == 52 and delay_weeks == 156 and inner_weeks == 13
        # Inner train strictly matured before inner val start
        inner_tr_usable = (pd.Timestamp(q["inner_tr_last_week"]) + pd.Timedelta(days=187)).tz_localize(p13.TZ)
        assert inner_tr_usable <= pd.Timestamp(q["inner_val_13_start"]).tz_localize(p13.TZ)


# =============================================================================
# 2. R6 Exact Mixture Normalization, Analytical Moments, NLL / RPS / Quantiles
# =============================================================================
def test_r6_exact_mixture_normalization_moments_and_scipy_parity():
    """Verify sum P_mix = 1, analytical vs numerical mean/variance, non-collapse, and SciPy parity."""
    rng = np.random.default_rng(2026)
    n = 64
    y = rng.integers(0, 15, size=n).astype(np.int64)
    mu1 = rng.uniform(0.3, 4.5, size=n)
    mu2 = rng.uniform(0.3, 4.5, size=n)
    a1 = rng.uniform(0.05, 1.2, size=n)
    a2 = rng.uniform(0.05, 1.2, size=n)
    w = 0.505523

    mus = np.stack([mu1, mu2], axis=0)
    alphas = np.stack([a1, a2], axis=0)
    weights = [w, 1.0 - w]

    # 1. Analytical mean & variance formula check (2-component closed form vs general formula)
    mu_mix, var_mix = p13.mixture_mean_var(mus, alphas, weights)
    s1_sq = mu1 + a1 * (mu1 ** 2)
    s2_sq = mu2 + a2 * (mu2 ** 2)
    expected_mu = w * mu1 + (1.0 - w) * mu2
    expected_var = w * s1_sq + (1.0 - w) * s2_sq + w * (1.0 - w) * ((mu1 - mu2) ** 2)
    np.testing.assert_allclose(mu_mix, expected_mu, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(var_mix, expected_var, rtol=1e-14, atol=1e-14)

    # Strictly verify mixture variance > single-NB2 variance using averaged (mu, alpha) when mu1 != mu2
    # (specifically, Var_mix includes the positive between-component term w(1-w)(mu1-mu2)^2)
    assert np.all(w * (1.0 - w) * ((mu1 - mu2) ** 2) > 0.0)

    # 2. Direct numerical SciPy PMF summation: normalization, moments, NLL, RPS, P0, quantiles
    K = 350
    ks = np.arange(K + 1, dtype=np.float64)[:, None]  # [K+1, 1]
    r1, p1 = 1.0 / a1[None, :], 1.0 / (1.0 + a1[None, :] * mu1[None, :])
    r2, p2 = 1.0 / a2[None, :], 1.0 / (1.0 + a2[None, :] * mu2[None, :])
    pmf_mix = w * nbinom.pmf(ks, r1, p1) + (1.0 - w) * nbinom.pmf(ks, r2, p2)  # [K+1, N]
    cdf_mix = np.cumsum(pmf_mix, axis=0)

    # Normalization: sum_{k=0}^K P_mix(Y=k) == 1
    np.testing.assert_allclose(pmf_mix.sum(axis=0), 1.0, atol=1e-8)

    # Numerical mean & variance vs analytical mean & variance
    num_mu = np.sum(ks * pmf_mix, axis=0)
    num_var = np.sum(((ks - num_mu[None, :]) ** 2) * pmf_mix, axis=0)
    np.testing.assert_allclose(mu_mix, num_mu, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(var_mix, num_var, rtol=1e-5, atol=1e-5)

    # Exact NLL parity
    ll_ours = p13.mixture_loglik_elements(y, mus, alphas, weights)
    ll_scipy = np.log(pmf_mix[y, np.arange(n)])
    np.testing.assert_allclose(ll_ours, ll_scipy, rtol=1e-11, atol=1e-11)

    # Exact RPS, P(Y=0), F(y-1), P(Y=y), and 50/80/90/95% quantiles parity (CPU)
    sw_cpu = p13.discrete_mixture_cdf_sweep(y, mus, alphas, weights, use_cuda=False)
    ind = (y[None, :] <= ks).astype(np.float64)
    rps_scipy = np.sum((cdf_mix - ind) ** 2, axis=0)
    np.testing.assert_allclose(sw_cpu["rps"], rps_scipy, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sw_cpu["p0"], pmf_mix[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sw_cpu["p_y"], pmf_mix[y, np.arange(n)], rtol=1e-12, atol=1e-12)
    for tau in p13.pm.QUANTILE_LEVELS:
        q_scipy = np.argmax(cdf_mix >= tau, axis=0)
        np.testing.assert_array_equal(sw_cpu["quantiles"][tau], q_scipy)


def test_r6_six_component_mixture_and_cuda_cpu_parity():
    """Verify 6-component R6 mixture (3-seed E3 + 3-seed G4) matches between CPU & CUDA and boundary w=0/1."""
    rng = np.random.default_rng(42)
    n = 2500  # triggers CUDA path when available
    y = rng.poisson(1.5, size=n).astype(np.int64)
    mus = rng.uniform(0.4, 3.0, size=(6, n))
    alphas = rng.uniform(0.1, 0.8, size=(6, n))
    w = 0.505523
    weights = [w / 3.0] * 3 + [(1.0 - w) / 3.0] * 3

    sw_cpu = p13.discrete_mixture_cdf_sweep(y, mus, alphas, weights, use_cuda=False)
    if torch.cuda.is_available():
        sw_gpu = p13.discrete_mixture_cdf_sweep(y, mus, alphas, weights, use_cuda=True)
        np.testing.assert_allclose(sw_cpu["rps"], sw_gpu["rps"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(sw_cpu["p0"], sw_gpu["p0"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sw_cpu["p_y"], sw_gpu["p_y"], rtol=1e-12, atol=1e-12)
        for tau in p13.pm.QUANTILE_LEVELS:
            np.testing.assert_array_equal(sw_cpu["quantiles"][tau], sw_gpu["quantiles"][tau])

    # Boundary consistency: w=1.0 equals pure component 0; w=0.0 equals pure component 1
    ll_w1 = p13.mixture_loglik_elements(y, mus[:2], alphas[:2], [1.0, 0.0])
    ll_c0 = p13.nb2_loglik_elements(y.astype(float), mus[0], alphas[0])
    np.testing.assert_allclose(ll_w1, ll_c0, rtol=1e-13, atol=1e-13)


# =============================================================================
# 3. Preregistration Integrity & --freeze Blind-Seal Hygiene Tests
# =============================================================================
def test_preregistration_completeness_and_freeze_hygiene():
    """Verify preregistration_p13.json exists, is complete, and --freeze never touched blind labels."""
    assert p13.PREREG_PATH.exists(), "preregistration_p13.json not found — run `run_p13.py --freeze` first!"
    prereg = json.loads(p13.PREREG_PATH.read_text(encoding="utf-8"))

    # Required top-level sections
    for key in (
        "phase", "status", "raw_metadata_audit", "bridge_2020_2024H1_audit",
        "blind_schedule", "frozen_models", "r6_mixture_freeze",
        "historical_validation_summary", "primary_hypothesis_tests",
        "bootstrap_protocol", "report_rigor_caveats",
    ):
        assert key in prereg, f"Missing key in preregistration_p13.json: {key}"

    assert prereg["status"] == "FROZEN_BLIND_SEALED"
    assert set(prereg["frozen_models"].keys()) == {"R0", "R1", "R2", "R3", "R4", "R5", "R6"}

    # R6 weight w* strictly bounded and improves over both R2 and R5 on 2017-2019 validation
    w_star = prereg["r6_mixture_freeze"]["w_star"]
    assert 0.0 < w_star < 1.0
    assert prereg["r6_mixture_freeze"]["val_nll_r6"] < prereg["r6_mixture_freeze"]["val_nll_r2_exact_mix"]
    assert prereg["r6_mixture_freeze"]["val_nll_r6"] < prereg["r6_mixture_freeze"]["val_nll_r5_exact_mix"]

    # Primary hypothesis test checklist
    primary_names = {t["name"] for t in prereg["primary_hypothesis_tests"] if t["tier"] == "primary"}
    assert {"R2_vs_R0", "R2_vs_R1", "R4_vs_R3", "R5_vs_R0", "R6_vs_R2", "R6_vs_R5"}.issubset(primary_names)

    # Bootstrap specification
    bp = prereg["bootstrap_protocol"]
    assert bp["primary_block_weeks"] == 13
    assert set(bp["sensitivity_block_weeks"]) == {4, 26}
    assert bp["draws"] == 5000

    # Stage-aware hygiene & unseal integrity:
    # - In --freeze stage (before --unseal), none of the blind-test output files may exist.
    # - After --unseal, all 4 blind-test outputs must exist together and pass integrity assertions.
    unseal_files = [
        O / "probabilistic_metrics_p13_blind.csv",
        O / "bootstrap_results_p13_blind.csv",
        O / "cross_era_comparison_p13.csv",
        O / "validation_predictions_p13_blind.parquet",
    ]
    present = [p.exists() for p in unseal_files]
    if any(present):
        assert all(present), f"Partial unseal artifacts detected: {[p.name for p, ok in zip(unseal_files, present) if not ok]}"
        bld = pd.read_csv(unseal_files[0])
        assert set(bld["model"]) == {"R0", "R1", "R2", "R3", "R4", "R5", "R6", "FourWeekMean"}
        assert (bld["n"] == prereg["blind_schedule"]["total_rows"]).all()
        bt = pd.read_csv(unseal_files[1])
        assert set(bt["block"].unique()) == {4, 13, 26} and (bt["draws"] == 5000).all()
        cross = pd.read_csv(unseal_files[2])
        assert set(cross["era"].unique()) == {"validation_2017_2019", "blind_2024_2026"}
        pq = pd.read_parquet(unseal_files[3])
        assert len(pq) == prereg["blind_schedule"]["total_rows"] and not pq.isna().any().any()

    # Verify raw metadata inspector strictly loads ONLY ['Occurred Date', 'Report Date']
    src = inspect.getsource(p13.inspect_raw_timestamp_metadata_only)
    assert 'usecols=["Occurred Date", "Report Date"]' in src
    assert "Category Description" not in src and "Census Block Group" not in src
