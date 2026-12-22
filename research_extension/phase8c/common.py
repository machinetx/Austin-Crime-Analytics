"""Phase 8C shared data loaders, index normalization, and statistical helpers.

Strictly read-only with respect to Phase 1-8B artifacts and strictly quarantined
from the 2024-07-01+ prospective candidate period.
"""

from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
E = O.parent
ROOT = E.parent
A = E / "phase8a"
B = E / "phase8b"
R = O / "results"
G = O / "figures"
R.mkdir(parents=True, exist_ok=True)
G.mkdir(parents=True, exist_ok=True)

SRC = Path(os.getenv("AUSTIN_SOURCE", ROOT.parent / "犯罪时空分析")).resolve()
P = SRC / "results" / "processed"
GEO = SRC / "data" / "geography"

TZ = "America/Chicago"
VAL_START = pd.Timestamp("2017-01-02")
VAL_END = pd.Timestamp("2019-12-30")
HIST_START = pd.Timestamp("2004-01-05")
QUARANTINE_START = pd.Timestamp("2024-07-01")
N_CBG = 603
N_WEEKS = 157
MODELS = ["poisson", "xgboost", "mse_legacy", "mse_corrected", "poisson_corrected"]
MODEL_LABELS = {
    "actual_count": "Actual Count",
    "poisson": "Poisson GLM",
    "xgboost": "XGBoost",
    "mse_legacy": "MLP-MSE (Legacy)",
    "mse_corrected": "MLP-MSE (Corrected)",
    "poisson_corrected": "MLP-Poisson (Corrected)",
    "static_expanding": "Static Expanding Mean",
    "static_quarterly": "Static Quarterly Mean",
    "rolling_4w_average": "4-Week Rolling Mean",
}
SEED = 42
EPS = 1e-6


def save_csv(rows, name):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path = R / f"{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def normalize_panel_index(obj):
    """Normalize a (week_start, geoid) MultiIndex to consistent datetime64[ns] + string[python]."""
    idx = obj.index
    assert isinstance(idx, pd.MultiIndex) and list(idx.names) == ["week_start", "geoid"], (
        f"Unexpected MultiIndex names: {idx.names}"
    )
    weeks = pd.DatetimeIndex(idx.get_level_values(0)).as_unit("ns")
    geoids = pd.Index(idx.get_level_values(1).astype("string"), dtype="string[python]", name="geoid")
    out = obj.copy()
    out.index = pd.MultiIndex.from_arrays([weeks, geoids], names=["week_start", "geoid"])
    return out.sort_index()


def load_aligned_data():
    """Load 2017-2019 A/180 truth, predictions, residuals, crime types, and features with unified index."""
    pred = pd.read_parquet(A / "validation_predictions.parquet")
    assert pred["scenario"].eq("A").all() and pred["maturity_days"].eq(180).all()
    assert pred["week_start"].between(VAL_START, VAL_END).all()
    assert pred["training_cutoff"].le(pred["forecast_origin"]).all()
    assert pred["latest_eligible_label_date"].le(pred["training_cutoff"]).all()

    pred["week_start"] = pd.to_datetime(pred["week_start"]).dt.as_unit("ns")
    pred["geoid"] = pred["geoid"].astype("string")
    keys = ["week_start", "geoid"]
    assert pred.groupby(keys)["actual_count"].nunique().eq(1).all()

    y = normalize_panel_index(
        pred.drop_duplicates(keys).set_index(keys)["actual_count"].astype(np.float64)
    )
    mu = normalize_panel_index(
        pred.pivot(index=keys, columns="model", values="predicted_count")[MODELS].astype(np.float64)
    )
    res_b = normalize_panel_index(pd.read_parquet(B / "results" / "residuals.parquet"))
    types = normalize_panel_index(pd.read_parquet(B / "results" / "types.parquet"))

    # Features strictly restricted to 2017-01-02 .. 2019-12-30
    feat_raw = pd.read_parquet(
        P / "asof_features.parquet",
        filters=[("week_start", ">=", VAL_START), ("week_start", "<=", VAL_END)],
    )
    feat_raw["week_start"] = pd.to_datetime(feat_raw["week_start"]).dt.as_unit("ns")
    feat_raw["geoid"] = feat_raw["geoid"].astype("string")
    feat = normalize_panel_index(feat_raw.set_index(keys)).loc[y.index]

    # Strict assertions on index uniqueness, dtype equality, alignment, and causality
    for name, obj in [("y", y), ("mu", mu), ("res_b", res_b), ("types", types), ("feat", feat)]:
        assert obj.index.is_unique, f"Duplicate index in {name}"
        assert obj.index.equals(y.index), f"Index mismatch in {name}"
        assert str(obj.index.get_level_values(1).dtype) == "string", f"geoid dtype mismatch in {name}"

    weeks = y.index.get_level_values(0).unique()
    geoids = y.index.get_level_values(1).unique()
    assert len(y) == N_WEEKS * N_CBG == 94671
    assert len(weeks) == N_WEEKS and len(geoids) == N_CBG
    assert weeks.min() == VAL_START and weeks.max() == VAL_END
    assert np.isfinite(mu.to_numpy()).all() and (mu.to_numpy() >= 0).all()
    assert feat["history_available_through_date"].lt(feat.index.get_level_values(0)).all()
    assert (types.sum(axis=1).to_numpy(dtype=np.float64) == y.to_numpy()).all()

    # Raw residuals = actual - predicted (matches Phase 8A convention)
    raw_res = pd.DataFrame(
        {m: y.to_numpy() - mu[m].to_numpy() for m in MODELS},
        index=y.index,
        dtype=np.float64,
    )
    pearson_res = pd.DataFrame(
        {m: res_b[f"{m}_pearson"].to_numpy(dtype=np.float64) for m in MODELS},
        index=y.index,
        dtype=np.float64,
    )
    # Cross-check Pearson residual formula directly
    for m in MODELS:
        u = np.maximum(mu[m].to_numpy(), EPS)
        calc = (y.to_numpy() - u) / np.sqrt(u)
        np.testing.assert_allclose(pearson_res[m].to_numpy(), calc, rtol=1e-10, atol=1e-10)

    return dict(
        y=y,
        mu=mu,
        raw_res=raw_res,
        pearson_res=pearson_res,
        types=types,
        feat=feat,
        weeks=weeks,
        geoids=geoids,
    )


def load_historical_mature_panel():
    """Load 2004-01-05 .. 2019-12-30 Scenario A 180d mature panel (zero post-2019 access)."""
    filt = [("week_start", ">=", HIST_START), ("week_start", "<=", VAL_END)]
    f = pd.read_parquet(
        P / "asof_features.parquet",
        filters=filt,
        columns=["geoid", "week_start", "eligible_a", "complete_week", "forecast_origin_local"],
    )
    l = pd.read_parquet(
        P / "label_targets.parquet",
        filters=filt,
        columns=["geoid", "week_start", "target_count_180d", "usable_from_local_180d"],
    )
    d = (
        f.loc[f["eligible_a"] & f["complete_week"]]
        .merge(l, on=["geoid", "week_start"], validate="1:1")
        .rename(columns={"target_count_180d": "target", "usable_from_local_180d": "usable_from_local"})
    )
    d["week_start"] = pd.to_datetime(d["week_start"]).dt.as_unit("ns")
    d["geoid"] = d["geoid"].astype("string")
    d = d.sort_values(["week_start", "geoid"], ignore_index=True)
    assert d["target"].notna().all()
    assert d["week_start"].min() == HIST_START and d["week_start"].max() == VAL_END
    assert d.groupby("week_start").size().eq(N_CBG).all()
    assert d["week_start"].lt(QUARANTINE_START).all()
    return d


def load_bootstrap_indices():
    """Load Phase 8A paired moving-block bootstrap indices as int64 arrays (5000 x 157)."""
    raw = np.load(A / "indices.npz")
    out = {}
    for k in ["13", "4", "26"]:
        idx = raw[k].astype(np.int64)
        assert idx.shape == (5000, N_WEEKS)
        assert idx.min() >= 0 and idx.max() < N_WEEKS
        out[int(k)] = idx
    return out


def intensity_bins(series):
    """Same forecast-time-visible intensity cuts used in Phase 8B."""
    labels = ["[0, 0.25)", "[0.25, 0.5)", "[0.5, 1)", "[1, 2)", "[2, 4)", "[4, 8)", "[8, inf)"]
    return pd.cut(series, [-1.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf], right=False, labels=labels)


def bh_fdr(pvals):
    """Exact Benjamini-Hochberg FDR adjusted q-values, preserving NaN positions."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return q
    pv = p[valid]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adj = ranked * (m / ranks)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    q[valid] = out
    return q


def to_matrix(series_or_col, weeks, geoids):
    """Convert a (week_start, geoid) MultiIndex Series to (N_CBG, N_WEEKS) float64 array."""
    wide = series_or_col.unstack("geoid").reindex(index=weeks, columns=geoids)
    assert wide.shape == (len(weeks), len(geoids))
    assert wide.notna().all().all()
    return wide.to_numpy(dtype=np.float64).T  # shape (N, T)
