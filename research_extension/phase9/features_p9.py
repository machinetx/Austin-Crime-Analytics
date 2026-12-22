"""Phase 9 Task 2: Strictly leak-free Spatial Lag (S1) and Citywide Leave-One-Out Macro Momentum (M1) features.

All features are computed purely from verified As-of historical columns (occurred <= reported < forecast_origin).
Zero access to current-week or future targets.
"""
import os
import sys
from pathlib import Path

os.environ.update(PYTHONDONTWRITEBYTECODE="1")

import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
RE = O.parent
sys.path.insert(0, str(RE))
sys.path.insert(0, str(O))

S1_EPS = 0.05
M1_EPS = 1e-4

S1_COLS = [
    "s1_nbr_lag1",
    "s1_nbr_roll4",
    "s1_nbr_roll13",
    "s1_nbr_roll52",
    "s1_nbr_trend_4_13",
    "s1_nbr_ratio_4_52",
    "s1_contrast_roll4",
    "s1_contrast_roll52",
    "s1_nbr_std13",
    "s1_nbr_theft_short",
    "s1_nbr_burglary_short",
    "s1_nbr_auto_theft_short",
    "s1_nbr_robbery_short",
]

S1_LOG1P_COLS = [
    "s1_nbr_lag1",
    "s1_nbr_roll4",
    "s1_nbr_roll13",
    "s1_nbr_roll52",
    "s1_nbr_std13",
    "s1_nbr_theft_short",
    "s1_nbr_burglary_short",
    "s1_nbr_auto_theft_short",
    "s1_nbr_robbery_short",
]
S1_RAW_COLS = [c for c in S1_COLS if c not in S1_LOG1P_COLS]

M1_COLS = [
    "m1_city_lag1",
    "m1_city_roll4",
    "m1_city_roll13",
    "m1_city_roll52",
    "m1_city_ratio_4_52",
    "m1_city_ratio_13_52",
    "m1_city_diff_4_13",
    "m1_scaled_roll52_by_4",
    "m1_scaled_roll52_by_13",
]

M1_LOG1P_COLS = [
    "m1_city_lag1",
    "m1_city_roll4",
    "m1_city_roll13",
    "m1_city_roll52",
    "m1_scaled_roll52_by_4",
    "m1_scaled_roll52_by_13",
]
M1_RAW_COLS = [c for c in M1_COLS if c not in M1_LOG1P_COLS]


def _verify_panel_order(df: pd.DataFrame, geoids: pd.Index):
    n_cbg = len(geoids)
    assert len(df) % n_cbg == 0, f"Row count {len(df)} not divisible by {n_cbg}"
    n_weeks = len(df) // n_cbg
    g_arr = df["geoid"].astype(str).to_numpy()
    expected_g = np.tile(geoids.astype(str).to_numpy(), n_weeks)
    assert np.array_equal(g_arr, expected_g), "DataFrame must be sorted by ['week_start', 'geoid'] matching weights geoids"
    return n_weeks, n_cbg


def build_s1_features(df: pd.DataFrame, W: np.ndarray, geoids: pd.Index) -> pd.DataFrame:
    """Construct 13 strictly As-of neighbor spatial lag features (S1) for any 603x603 matrix W."""
    n_weeks, n_cbg = _verify_panel_order(df, geoids)
    W_T = np.asarray(W, dtype=np.float64).T

    def mat(col: str) -> np.ndarray:
        return df[col].to_numpy(dtype=np.float64).reshape(n_weeks, n_cbg)

    def slag(M: np.ndarray) -> np.ndarray:
        return M @ W_T

    lag1 = mat("total_lag_1")
    r4 = mat("total_rolling_mean_4")
    r13 = mat("total_rolling_mean_13")
    r52 = mat("total_rolling_mean_52")
    std13 = mat("total_rolling_std_13")

    w_lag1 = slag(lag1)
    w_r4 = slag(r4)
    w_r13 = slag(r13)
    w_r52 = slag(r52)
    w_std13 = slag(std13)

    # Short-term crime-type As-of composites strictly from existing lag_1, lag_2, lag_4 columns
    type_feats = {}
    for ctype in ["theft", "burglary", "auto_theft", "robbery"]:
        short_avg = (mat(f"{ctype}_lag_1") + mat(f"{ctype}_lag_2") + mat(f"{ctype}_lag_4")) / 3.0
        type_feats[f"s1_nbr_{ctype}_short"] = slag(short_avg).ravel()

    out = pd.DataFrame(
        {
            "s1_nbr_lag1": w_lag1.ravel(),
            "s1_nbr_roll4": w_r4.ravel(),
            "s1_nbr_roll13": w_r13.ravel(),
            "s1_nbr_roll52": w_r52.ravel(),
            "s1_nbr_trend_4_13": (w_r4 - w_r13).ravel(),
            "s1_nbr_ratio_4_52": ((w_r4 + S1_EPS) / (w_r52 + S1_EPS)).ravel(),
            "s1_contrast_roll4": (r4 - w_r4).ravel(),
            "s1_contrast_roll52": (r52 - w_r52).ravel(),
            "s1_nbr_std13": w_std13.ravel(),
            **type_feats,
        },
        index=df.index,
        dtype=np.float32,
    )
    assert list(out.columns) == S1_COLS
    assert np.isfinite(out.to_numpy()).all()
    return out


def build_m1_features(df: pd.DataFrame, geoids: pd.Index) -> pd.DataFrame:
    """Construct 9 strictly As-of citywide Leave-One-Out macro momentum features (M1)."""
    n_weeks, n_cbg = _verify_panel_order(df, geoids)

    def mat(col: str) -> np.ndarray:
        return df[col].to_numpy(dtype=np.float64).reshape(n_weeks, n_cbg)

    def loo_mean(M: np.ndarray) -> np.ndarray:
        tot = M.sum(axis=1, keepdims=True)
        return (tot - M) / float(n_cbg - 1)

    c_lag1 = loo_mean(mat("total_lag_1"))
    c_r4 = loo_mean(mat("total_rolling_mean_4"))
    c_r13 = loo_mean(mat("total_rolling_mean_13"))
    c_r52 = loo_mean(mat("total_rolling_mean_52"))
    local_r52 = mat("total_rolling_mean_52")

    ratio_4_52 = c_r4 / (c_r52 + M1_EPS)
    ratio_13_52 = c_r13 / (c_r52 + M1_EPS)
    diff_4_13 = c_r4 - c_r13

    out = pd.DataFrame(
        {
            "m1_city_lag1": c_lag1.ravel(),
            "m1_city_roll4": c_r4.ravel(),
            "m1_city_roll13": c_r13.ravel(),
            "m1_city_roll52": c_r52.ravel(),
            "m1_city_ratio_4_52": ratio_4_52.ravel(),
            "m1_city_ratio_13_52": ratio_13_52.ravel(),
            "m1_city_diff_4_13": diff_4_13.ravel(),
            "m1_scaled_roll52_by_4": (local_r52 * ratio_4_52).ravel(),
            "m1_scaled_roll52_by_13": (local_r52 * ratio_13_52).ravel(),
        },
        index=df.index,
        dtype=np.float32,
    )
    assert list(out.columns) == M1_COLS
    assert np.isfinite(out.to_numpy()).all()
    return out
