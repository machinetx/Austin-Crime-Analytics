"""Phase 8D Single Controlled Diagnostic Check:
Triggered because |Mean Bias(Arm B)| = 0.05117 > 0.05.
Tests whether extending budget (max_epochs=20, patience=5) eliminates the residual -0.051 bias,
and decomposes the training-window recency gap between MLP (double-gated tr) and XGBoost (full a).
"""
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
sys.path.insert(0, str(O))

from config import np, pd, spec
from scipy.special import xlogy
import torch
from threadpoolctl import threadpool_limits

import train as p8a_train
from train_d import CFG, DEVICE, compute_val_metrics, train_arm_quarter

DIAG_ARM = dict(
    name="diag_b_mse_mse_ep20",
    label="Diag B+ (MSE+MSE, Ep20/Pat5)",
    loss="mse",
    es_metric="mse",
)


def main():
    t0 = time.perf_counter()
    d = p8a_train.load()
    diag_root = O / "runs_diag"
    diag_root.mkdir(exist_ok=True)

    preds = []
    manifest_rows = []
    traj_rows = []
    recency_rows = []

    for q, b, a, tr, h in p8a_train.splits(d):
        # Quantify recency / mean-shift between MLP gradient set (tr), inner val (h), full mature set (a), and test (b)
        gap_weeks = int((a.week_start.max() - tr.week_start.max()).days // 7)
        recency_rows.append(
            dict(
                quarter=q,
                tr_last_week=str(tr.week_start.max().date()),
                a_last_week=str(a.week_start.max().date()),
                recency_gap_weeks=gap_weeks,
                tr_mean_y=float(tr.target.mean()),
                h_mean_y=float(h.target.mean()),
                a_mean_y=float(a.target.mean()),
                b_mean_y=float(b.target.mean()),
                a_recent52_mean_y=float(a[a.week_start > a.week_start.max() - pd.Timedelta(weeks=52)].target.mean()),
                tr_recent52_mean_y=float(tr[tr.week_start > tr.week_start.max() - pd.Timedelta(weeks=52)].target.mean()),
            )
        )

        qpath = diag_root / q / DIAG_ARM["name"]
        qpath.mkdir(parents=True, exist_ok=True)
        meta = dict(model=DIAG_ARM["name"], quarter=q, seed=CFG["seed"])

        with threadpool_limits(6):
            pred, trace = train_arm_quarter(
                DIAG_ARM,
                b,
                tr,
                h,
                qpath,
                meta,
                max_epochs=20,
                patience=5,
                log_counterfactual_post_stop=False,
            )

        out = b[spec.KEY + ["target"]].rename(columns={"target": "actual_count"}).copy()
        out["quarter"] = q
        out["predicted_count"] = pred.astype(float)
        preds.append(out)

        manifest_rows.append(
            dict(
                quarter=q,
                best_epoch=meta["best_epoch"],
                stop_epoch=meta["stop_epoch"],
                reason=meta["reason"],
                best_val_mse=meta["best_validation_metric"],
                val_bias_at_best=trace[meta["best_epoch"] - 1]["val_mean_bias"],
                test_bias=float(np.mean(pred - b.target.to_numpy(float))),
                seconds=meta["active_train_seconds"],
            )
        )
        for row in trace:
            traj_rows.append(dict(quarter=q, **row))
        print(
            f"  {q} diag_b_ep20: best_ep={meta['best_epoch']:2d} stop_ep={meta['stop_epoch']:2d} "
            f"({meta['reason']:8s}) val_bias={trace[meta['best_epoch']-1]['val_mean_bias']:+.5f} "
            f"test_bias={np.mean(pred - b.target.to_numpy(float)):+.5f}",
            flush=True,
        )

    pred_df = pd.concat(preds, ignore_index=True)
    y = pred_df.actual_count.to_numpy(float)
    p = pred_df.predicted_count.to_numpy(float)
    e = p - y
    u = np.maximum(p, 1e-6)
    dev = float(2.0 * np.mean(xlogy(y, y / u) - y + u))
    mf = pd.DataFrame(manifest_rows)
    rec = pd.DataFrame(recency_rows)

    summary = dict(
        model=DIAG_ARM["name"],
        n=len(pred_df),
        mae=float(np.abs(e).mean()),
        rmse=float(np.sqrt(np.mean(e ** 2))),
        deviance=dev,
        bias=float(e.mean()),
        calibration_ratio=float(y.sum() / p.sum()),
        avg_best_epoch=float(mf.best_epoch.mean()),
        avg_stop_epoch=float(mf.stop_epoch.mean()),
        avg_val_bias_at_best=float(mf.val_bias_at_best.mean()),
        avg_recency_gap_weeks=float(rec.recency_gap_weeks.mean()),
        avg_recent52_shift_a_minus_tr=float((rec.a_recent52_mean_y - rec.tr_recent52_mean_y).mean()),
        total_seconds=float(time.perf_counter() - t0),
    )

    pd.DataFrame([summary]).to_csv(O / "diagnostic_arm_b_ep20_summary.csv", index=False)
    mf.to_csv(O / "diagnostic_arm_b_ep20_quarters.csv", index=False)
    pd.DataFrame(traj_rows).to_csv(O / "diagnostic_arm_b_ep20_trajectories.csv", index=False)
    rec.to_csv(O / "diagnostic_recency_gap.csv", index=False)

    print("\n=== Diagnostic Arm B+ (MSE+MSE, max_epochs=20, patience=5) Summary ===", flush=True)
    for k, v in summary.items():
        print(f"  {k:32s}: {v}", flush=True)

    # Annual breakdown of Diag B+
    pred_df["year"] = pred_df.week_start.dt.year
    print("\n=== Diagnostic Arm B+ Annual Bias ===", flush=True)
    for yr, g in pred_df.groupby("year"):
        print(f"  {yr}: bias={(g.predicted_count - g.actual_count).mean():+.5f}, actual_mean={g.actual_count.mean():.5f}", flush=True)


if __name__ == "__main__":
    main()
