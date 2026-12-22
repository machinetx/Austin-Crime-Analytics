"""Phase 11B shared constants, read-only data loaders, and scoring utilities."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

O = Path(__file__).resolve().parent
R = O.parent
P11A = R / "phase11a"
P10B = R / "phase10b"
P10A = R / "phase10a"
P9 = R / "phase9"
P8A = R / "phase8a"

for p in (P9, P10A, P10B, P11A, P8A, R / "phase8d", R):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

os.environ.update(
    OMP_NUM_THREADS="6",
    OPENBLAS_NUM_THREADS="6",
    MKL_NUM_THREADS="6",
    PYTHONDONTWRITEBYTECODE="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp, xlogy

import prob_metrics as pm
from nb_solver import ALPHA_POISSON_TOL, nb2_loglik_elements, solve_alpha_profile

FIG_DIR = O / "figures"
CACHE_DIR = O / "cache"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CRIME_TYPES = ["Theft", "Burglary", "Auto Theft", "Robbery"]
WEEKS = pd.date_range("2003-01-06", "2019-12-30", freq="W-MON")
QUARTERS_ALL = WEEKS.to_period("Q")
G = 603
N_WEEKS = len(WEEKS)
START_IDX = WEEKS.get_loc("2004-01-05")
VAL_IDX = WEEKS.get_loc("2017-01-02")
assert N_WEEKS - VAL_IDX == 157 and START_IDX == 52

GEOIDS = pd.Index(np.load(P9 / "spatial_weights_p9.npz")["geoids"].astype(str))
VAL_QUARTERS = [str(q) for q in QUARTERS_ALL[VAL_IDX:].unique()]
INDICES_PATH = P8A / "indices.npz"
SEEDS = [42, 123, 2026]
MATURITY_DAYS = 180
READY_WEEKS = (MATURITY_DAYS + 13) // 7  # 27 weeks (w + 187 days <= t_q)


def save_csv(rows, name: str) -> Path:
    path = O / f"{name}.csv"
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return path


def load_p11a_events() -> pd.DataFrame:
    return pd.read_parquet(P11A / "events.parquet")


def load_p11a_intensity() -> np.ndarray:
    return np.load(P11A / "intensity.npy")


def load_p11a_params(H: int = 180) -> dict:
    snap = P11A / "snapshots"
    out = {}
    for q in QUARTERS_ALL.unique():
        qs = str(q)
        with np.load(snap / f"{H}_{qs}.npz") as f:
            out[qs] = {k: f[k] for k in f.files}
    return out


def load_bootstrap_indices() -> dict[int, np.ndarray]:
    saved = np.load(INDICES_PATH)
    rng = np.random.default_rng(42)
    out = {}
    for b in (13, 4, 26):
        starts = rng.integers(0, 158 - b, (5000, (156 + b) // b))
        ix = (starts[:, :, None] + np.arange(b)).reshape(5000, -1)[:, :157]
        np.testing.assert_array_equal(ix, saved[str(b)])
        out[b] = ix
    return out


def compute_right_tail_pit_height(pit: np.ndarray) -> float:
    """Density of randomized PIT in the right-most bin [0.95, 1.0] (expected 1.0 under Uniform)."""
    return float(20.0 * np.mean(pit >= 0.95))


def ranking_masks(mu: np.ndarray) -> dict[int, np.ndarray]:
    rank = np.argsort(np.argsort(-mu.reshape(-1, G), kind="stable"), axis=1).flatten()
    return {k: rank < ((G * k + 99) // 100) for k in (5, 10, 20)}


def full_prob_scorecard(
    y: np.ndarray,
    mu: np.ndarray,
    alpha: np.ndarray | float,
    idx: np.ndarray | None = None,
    use_cuda: bool = True,
) -> tuple[dict, dict]:
    """Compute unified per-sample and summary probabilistic scorecard in float64."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 1e-12)
    if np.ndim(alpha) == 0:
        a = np.full_like(mu, float(alpha), dtype=np.float64)
    else:
        a = np.asarray(alpha, dtype=np.float64)
    c = pm.discrete_cdf_sweep(y.astype(np.int64), mu, a, use_cuda=use_cuda)
    assert c["max_tail_prob"] < 1e-8, f"tail_prob={c['max_tail_prob']}"
    ll = nb2_loglik_elements(y, mu, a)
    pit = pm.compute_randomized_pit(c["F_y_minus_1"], c["p_y"], seed=42)["u"]
    u = np.maximum(mu, 1e-6)
    per = dict(
        y=y,
        mu=mu,
        alpha=a,
        nll=-ll,
        rps=c["rps"],
        pit=pit,
        p0=c["p0"],
        is_zero=(y == 0).astype(np.float64),
        ae=np.abs(mu - y),
        se=(mu - y) ** 2,
        signed=mu - y,
        dev=2.0 * (xlogy(y, y / u) - y + u),
    )
    for level, lo_q, hi_q in pm.INTERVAL_SPECS:
        lo, hi = c["quantiles"][lo_q], c["quantiles"][hi_q]
        per[f"cov{level}"] = ((lo <= y) & (y <= hi)).astype(np.float64)
        per[f"width{level}"] = (hi - lo).astype(np.float64)
    ranks = ranking_masks(mu)
    if idx is None:
        idx = np.arange(len(y))
    return per, summarize_scorecard(per, idx, ranks)


def summarize_scorecard(per: dict, idx: np.ndarray, ranks: dict[int, np.ndarray]) -> dict:
    def avg(k):
        return float(np.mean(per[k][idx]))

    y = per["y"][idx]
    pit_sub = np.sort(per["pit"][idx])
    n = len(pit_sub)
    grid = np.arange(n, dtype=np.float64) / n
    ks = float(max(np.max(pit_sub - grid), np.max(grid + 1.0 / n - pit_sub)))
    right_pit = compute_right_tail_pit_height(pit_sub)

    out = dict(
        n=int(n),
        mean_y=float(y.mean()),
        mean_mu=avg("mu"),
        mae=avg("ae"),
        rmse=float(np.sqrt(avg("se"))),
        poisson_deviance=avg("dev"),
        mean_bias=avg("signed"),
        mean_nll=avg("nll"),
        discrete_rps=avg("rps"),
        pit_ks=ks,
        right_tail_pit_height=right_pit,
        actual_zero_rate=avg("is_zero"),
        pred_zero_rate=avg("p0"),
        zero_bias=avg("p0") - avg("is_zero"),
        alpha_mean=float(np.nanmean(per["alpha"][idx])),
    )
    for level, *_ in pm.INTERVAL_SPECS:
        out[f"cov{level}"] = avg(f"cov{level}")
        out[f"width{level}"] = avg(f"width{level}")

    weeks = idx // G
    total = np.bincount(weeks, weights=y)
    valid = total > 0
    for k in (5, 10, 20):
        hit = np.bincount(weeks, weights=y * ranks[k][idx])
        rate = float(np.mean(hit[valid] / total[valid])) if valid.any() else np.nan
        out[f"hit{k}"] = rate
        out[f"lift{k}"] = rate * G / ((G * k + 99) // 100)
    return out
