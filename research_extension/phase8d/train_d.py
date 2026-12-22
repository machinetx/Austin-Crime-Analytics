"""Phase 8D: Controlled factorial experiment on Training Loss vs Early Stopping Metric mismatch."""
import argparse
import copy
import hashlib
import json
import os
import platform
import shutil
import sys
import time
import traceback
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

from config import P, SEED, mod, np, pd, spec
import joblib
import psutil
import pyarrow
import scipy
from scipy.special import xlogy
import sklearn
import torch
from threadpoolctl import threadpool_limits
import xgboost

import train as p8a_train

dl = mod("13_train_mlp")

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.set_num_threads(4)
DEVICE = "cuda"
F = spec.HISTORY + spec.TEMPORAL

ARMS = [
    dict(name="arm_a_mse_mae",   label="Arm A (MSE+MAE)",   loss="mse",         es_metric="mae"),
    dict(name="arm_b_mse_mse",   label="Arm B (MSE+MSE)",   loss="mse",         es_metric="mse"),
    dict(name="arm_c_mse_dev",   label="Arm C (MSE+Dev)",   loss="mse",         es_metric="poisson_deviance"),
    dict(name="arm_d_pois_mae",  label="Arm D (Pois+MAE)",  loss="poisson_nll", es_metric="mae"),
    dict(name="arm_e_pois_pois", label="Arm E (Pois+Pois)", loss="poisson_nll", es_metric="poisson_nll"),
    dict(name="arm_f_l1_mae",    label="Arm F (L1+MAE)",    loss="l1",          es_metric="mae"),
]
ARM_MAP = {a["name"]: a for a in ARMS}

CFG = dict(
    seed=42,
    inner_weeks=13,
    epochs=8,
    patience=2,
    delta=1e-5,
    batch=4096,
    mlp=dict(hidden=[64, 32], embedding=8, dropout=0.1, learning_rate=0.001),
    optimizer="AdamW",
    weight_decay=0.01,
    clip=5.0,
    mixed_precision=False,
    scaler="float64_centered",
    deviance_eps=1e-6,
    mlp_features=F,
    arms=ARMS,
    version="8D.1",
)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def dump(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, default=str, indent=2), encoding="utf-8")


class EarlyStopper:
    """Deterministic early-stopping state machine matching Phase 8A protocol."""

    def __init__(self, patience: int = 2, min_delta: float = 1e-5):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = float("inf")
        self.best_epoch = None
        self.wait = 0
        self.stopped = False
        self.stop_epoch = None
        self.reason = None

    def step(self, epoch: int, value: float):
        if not np.isfinite(value):
            raise ValueError(f"Non-finite validation metric at epoch {epoch}: {value}")
        if self.stopped:
            return False, False
        is_best = False
        if value < self.best - self.min_delta:
            self.best = float(value)
            self.best_epoch = int(epoch)
            self.wait = 0
            is_best = True
        else:
            self.wait += 1
        just_stopped = False
        if self.wait >= self.patience:
            self.stopped = True
            self.stop_epoch = int(epoch)
            self.reason = "patience"
            just_stopped = True
        return is_best, just_stopped

    def finalize(self, max_epochs: int):
        if not self.stopped:
            self.stop_epoch = int(max_epochs)
            self.reason = "budget"


def compute_train_loss(loss_name: str, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if loss_name == "mse":
        return (pred - target).square().mean()
    if loss_name == "poisson_nll":
        return torch.nn.functional.poisson_nll_loss(pred, target, log_input=False)
    if loss_name == "l1":
        return (pred - target).abs().mean()
    raise ValueError(f"Unsupported training loss: {loss_name}")


def compute_val_metrics(pv: torch.Tensor, yv: torch.Tensor, eps: float = 1e-6) -> dict:
    val_mae = float((pv - yv).abs().mean().item())
    val_mse = float((pv - yv).square().mean().item())
    val_poisson_nll = float(torch.nn.functional.poisson_nll_loss(pv, yv, log_input=False).item())
    pv_np = pv.detach().cpu().numpy().astype(np.float64)
    yv_np = yv.detach().cpu().numpy().astype(np.float64)
    u = np.maximum(pv_np, eps)
    val_poisson_deviance = float(2.0 * np.mean(xlogy(yv_np, yv_np / u) - yv_np + u))
    val_mean_bias = float(np.mean(pv_np - yv_np))  # Predicted - Actual
    return dict(
        val_mae=val_mae,
        val_mse=val_mse,
        val_poisson_nll=val_poisson_nll,
        val_poisson_deviance=val_poisson_deviance,
        val_mean_bias=val_mean_bias,
        val_pred_mean=float(np.mean(pv_np)),
        val_actual_mean=float(np.mean(yv_np)),
    )


def scale_float64_centered(x: torch.Tensor, n: int):
    z = x[:n].double()
    m = z.mean(0)
    v = (z - m).square().mean(0)
    s = torch.where(v > 1e-9, v.sqrt(), torch.ones_like(v))
    return m, s


def train_arm_quarter(
    arm: dict,
    b: pd.DataFrame,
    tr: pd.DataFrame,
    h: pd.DataFrame,
    path: Path,
    meta: dict,
    max_epochs: int = None,
    patience: int = None,
    log_counterfactual_post_stop: bool = True,
):
    max_ep = int(CFG["epochs"] if max_epochs is None else max_epochs)
    pat = int(CFG["patience"] if patience is None else patience)
    min_delta = float(CFG["delta"])

    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])

    ids = pd.Index(sorted(tr.geoid.unique()))
    sub = pd.concat([tr, h, b], ignore_index=True)
    g = ids.get_indexer(sub.geoid)
    assert min(g) >= 0

    geo = torch.tensor(g, device=DEVICE)
    x_raw = torch.tensor(sub[F].to_numpy("float32"), device=DEVICE)
    n = len(tr)
    end = n + len(h)
    y = torch.tensor(sub.target.iloc[:end].to_numpy("float32"), device=DEVICE)

    m, s = scale_float64_centered(x_raw, n)
    x = ((x_raw.to(m.dtype) - m) / s).float()

    net = dl.build(CFG["mlp"], len(F), len(ids)).to(DEVICE)
    meta["init_hash"] = sha(b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["mlp"]["learning_rate"], weight_decay=CFG["weight_decay"])

    stopper = EarlyStopper(patience=pat, min_delta=min_delta)
    best_state = None
    trace = []
    t_loop_start = time.perf_counter()
    active_seconds = None

    es_key_map = {
        "mae": "val_mae",
        "mse": "val_mse",
        "poisson_deviance": "val_poisson_deviance",
        "poisson_nll": "val_poisson_nll",
    }
    es_col = es_key_map[arm["es_metric"]]

    for epoch in range(1, max_ep + 1):
        was_stopped = stopper.stopped
        net.train()
        total = 0.0
        order = torch.randperm(n, device=DEVICE)
        for idx in order.split(CFG["batch"]):
            opt.zero_grad(set_to_none=True)
            p = net(x[idx], geo[idx])
            loss = compute_train_loss(arm["loss"], p, y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CFG["clip"])
            opt.step()
            total += loss.detach() * len(idx)

        net.eval()
        with torch.no_grad():
            pv = net(x[n:end], geo[n:end])
        vm = compute_val_metrics(pv, y[n:end], eps=CFG["deviance_eps"])
        es_val = vm[es_col]
        assert np.isfinite(es_val)

        is_best, just_stopped = stopper.step(epoch, es_val)
        if is_best:
            best_state = copy.deepcopy(net.state_dict())
        if just_stopped and active_seconds is None:
            active_seconds = time.perf_counter() - t_loop_start

        trace.append(
            dict(
                epoch=epoch,
                train_loss=float(total.item() / n),
                val_mse=vm["val_mse"],
                val_mae=vm["val_mae"],
                val_poisson_nll=vm["val_poisson_nll"],
                val_poisson_deviance=vm["val_poisson_deviance"],
                val_mean_bias=vm["val_mean_bias"],
                val_pred_mean=vm["val_pred_mean"],
                val_actual_mean=vm["val_actual_mean"],
                es_value=float(es_val),
                post_stop=bool(was_stopped),
                order_hash=sha(order.cpu().numpy().tobytes()),
            )
        )

        if stopper.stopped and not log_counterfactual_post_stop:
            break

    stopper.finalize(max_ep)
    if active_seconds is None:
        active_seconds = time.perf_counter() - t_loop_start

    assert best_state is not None and stopper.best_epoch is not None
    for row in trace:
        row["is_best_epoch"] = row["epoch"] == stopper.best_epoch
        row["best_epoch"] = stopper.best_epoch
        row["stop_epoch"] = stopper.stop_epoch

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(x[end:], geo[end:]).cpu().numpy()

    meta.update(
        best_epoch=stopper.best_epoch,
        prediction_epoch=stopper.best_epoch,
        stop_epoch=stopper.stop_epoch,
        best_validation_metric=stopper.best,
        max_epochs=max_ep,
        patience=pat,
        min_delta=min_delta,
        reason=stopper.reason,
        lr=opt.param_groups[0]["lr"],
        inner_start=h.week_start.min(),
        inner_end=h.week_start.max(),
        active_train_seconds=active_seconds,
        trace=json.dumps(trace),
    )
    torch.save(
        dict(
            state=best_state,
            mean=m,
            scale=s,
            ids=ids.tolist(),
            config=CFG,
            arm=arm,
            epoch=stopper.best_epoch,
        ),
        path / "best.pt",
    )
    return pred, trace


def fit_quarter(arm: dict, q: str, b: pd.DataFrame, a: pd.DataFrame, tr: pd.DataFrame, h: pd.DataFrame, version: str):
    name = arm["name"]
    path = O / "runs" / q / name
    path.mkdir(parents=True, exist_ok=True)
    done = path / "done.json"
    if done.exists():
        record = json.loads(done.read_text(encoding="utf-8"))
        assert record["version"] == version, "Config/version mismatch; clean runs or use new version."
        if all((path / k).exists() and sha((path / k).read_bytes()) == v for k, v in record["hashes"].items()):
            return record
        done.unlink()

    start = time.perf_counter()
    t = b.forecast_origin_local.min()
    meta = dict(
        model=name,
        arm_label=arm["label"],
        training_loss=arm["loss"],
        es_metric=arm["es_metric"],
        quarter=q,
        version=version,
        fit=t,
        n_train=len(tr),
        n_inner_val=len(h),
        last_train=tr.week_start.max(),
        train_available=tr.usable_from_local.max(),
        latest_eligible=a.usable_from_local.max(),
        n_test=len(b),
        seed=CFG["seed"],
        device=DEVICE,
    )
    torch.cuda.reset_peak_memory_stats()
    with threadpool_limits(6):
        pred, trace = train_arm_quarter(arm, b, tr, h, path, meta)

    assert np.isfinite(pred).all() and float(np.min(pred)) >= 0.0 and len(pred) == len(b)

    out = b[spec.KEY + ["target", "forecast_origin_local", "usable_from_local"]].copy()
    out = out.rename(columns={"forecast_origin_local": "forecast_origin", "target": "actual_count"})
    out = out.assign(
        model=name,
        arm_label=arm["label"],
        training_loss=arm["loss"],
        es_metric=arm["es_metric"],
        model_version=version,
        refit_quarter=q,
        training_cutoff=t,
        latest_eligible_label_date=a.usable_from_local.max(),
        last_gradient_week=tr.week_start.max(),
        predicted_count=pred.astype(float),
        scenario="A",
        maturity_days=180,
        seed=CFG["seed"],
    )
    out["residual"] = out.actual_count - out.predicted_count
    out["absolute_error"] = out.residual.abs()
    out["squared_error"] = out.residual ** 2
    out.to_parquet(path / "pred.parquet", index=False)

    traj_df = pd.DataFrame(trace).assign(
        model=name,
        arm_label=arm["label"],
        training_loss=arm["loss"],
        es_metric=arm["es_metric"],
        quarter=q,
    )
    traj_df.to_csv(path / "trajectory.csv", index=False)

    meta.update(
        seconds=time.perf_counter() - start,
        gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20,
        rss_mb=psutil.Process().memory_info().rss / 2**20,
        free_gb=shutil.disk_usage(O).free / 2**30,
    )
    meta["hashes"] = {f.name: sha(f.read_bytes()) for f in path.iterdir() if f.is_file() and f != done}
    dump(done, meta)
    print(
        f"{q} {name:16s} best_ep={meta['best_epoch']} stop_ep={meta['stop_epoch']} "
        f"({meta['reason']:8s}) sec={meta['seconds']:.2f} gpu={meta['gpu_peak_mb']:.1f}MB",
        flush=True,
    )
    return meta


def verify_pilot_alignment(q: str = "2017Q1"):
    """Verify Arm A vs Phase 8A mse_corrected and Arm D vs Phase 8A poisson_corrected on pilot quarter."""
    p8a_preds = pd.read_parquet(RE / "phase8a" / "validation_predictions.parquet")
    p8a_manifest = pd.read_csv(RE / "phase8a" / "training_manifest.csv")
    print("\n=== Pilot Alignment Check (2017Q1 vs Phase 8A) ===", flush=True)
    for arm_name, p8a_model in [("arm_a_mse_mae", "mse_corrected"), ("arm_d_pois_mae", "poisson_corrected")]:
        d_pred = pd.read_parquet(O / "runs" / q / arm_name / "pred.parquet").sort_values(["week_start", "geoid"])
        a_pred = p8a_preds[(p8a_preds.model == p8a_model) & (p8a_preds.refit_quarter == q)].sort_values(
            ["week_start", "geoid"]
        )
        np.testing.assert_array_equal(d_pred.geoid.values, a_pred.geoid.values)
        np.testing.assert_array_equal(d_pred.week_start.values, a_pred.week_start.values)
        np.testing.assert_array_equal(d_pred.actual_count.values, a_pred.actual_count.values)
        max_diff = float(np.max(np.abs(d_pred.predicted_count.values - a_pred.predicted_count.values)))

        d_done = json.loads((O / "runs" / q / arm_name / "done.json").read_text(encoding="utf-8"))
        a_row = p8a_manifest[(p8a_manifest.model == p8a_model) & (p8a_manifest.quarter == q)].iloc[0]
        assert d_done["init_hash"] == a_row["init_hash"], f"init_hash mismatch for {arm_name}"
        assert int(d_done["best_epoch"]) == int(a_row["best_epoch"]), f"best_epoch mismatch for {arm_name}"
        assert int(d_done["stop_epoch"]) == int(a_row["stopping_epoch"]), f"stop_epoch mismatch for {arm_name}"
        print(
            f"  {arm_name:16s} vs Phase8A {p8a_model:18s}: "
            f"init_hash=EXACT, best_ep={d_done['best_epoch']}, stop_ep={d_done['stop_epoch']}, "
            f"max|pred_diff|={max_diff:.3e}",
            flush=True,
        )
        assert max_diff < 1e-6, f"Prediction diff too large: {max_diff}"

    # Verify controlled variables across all 6 arms in pilot quarter
    dones = {a["name"]: json.loads((O / "runs" / q / a["name"] / "done.json").read_text(encoding="utf-8")) for a in ARMS}
    hashes = {d["init_hash"] for d in dones.values()}
    assert len(hashes) == 1, f"init_hash differs across arms: {hashes}"
    orders_a = [r["order_hash"] for r in json.loads(dones["arm_a_mse_mae"]["trace"])]
    for name, d in dones.items():
        orders_cur = [r["order_hash"] for r in json.loads(d["trace"])]
        assert orders_cur == orders_a, f"Batch order hash differs for {name}"
    print("  Controlled variables (init_hash & 8-epoch batch order_hash across all 6 arms): EXACT MATCH", flush=True)

    # Print MSE-family & Poisson-family trajectory preview
    for arm_name in ["arm_a_mse_mae", "arm_b_mse_mse", "arm_c_mse_dev", "arm_d_pois_mae", "arm_e_pois_pois", "arm_f_l1_mae"]:
        tr = pd.read_csv(O / "runs" / q / arm_name / "trajectory.csv")
        be = int(tr.best_epoch.iloc[0])
        se = int(tr.stop_epoch.iloc[0])
        best_row = tr[tr.epoch == be].iloc[0]
        print(
            f"  {arm_name:16s}: best_ep={be}, stop_ep={se}, "
            f"val_mae={best_row.val_mae:.5f}, val_mse={best_row.val_mse:.5f}, "
            f"val_dev={best_row.val_poisson_deviance:.5f}, val_bias={best_row.val_mean_bias:+.5f}",
            flush=True,
        )


def consolidate_outputs(records: list):
    pd.DataFrame(records).to_csv(O / "training_manifest.csv", index=False)

    traj_parts = [pd.read_csv(O / "runs" / r["quarter"] / r["model"] / "trajectory.csv") for r in records]
    traj = pd.concat(traj_parts, ignore_index=True)
    col_order = [
        "model", "arm_label", "training_loss", "es_metric", "quarter", "epoch",
        "train_loss", "val_mse", "val_mae", "val_poisson_nll", "val_poisson_deviance",
        "val_mean_bias", "val_pred_mean", "val_actual_mean", "es_value",
        "is_best_epoch", "best_epoch", "stop_epoch", "post_stop", "order_hash",
    ]
    traj[col_order].to_csv(O / "epoch_trajectories.csv", index=False)

    if len(records) == 12 * len(ARMS):
        pred_parts = [pd.read_parquet(O / "runs" / r["quarter"] / r["model"] / "pred.parquet") for r in records]
        preds = pd.concat(pred_parts, ignore_index=True).sort_values(["model", "week_start", "geoid"], ignore_index=True)
        assert len(preds) == len(ARMS) * 94671
        preds.to_parquet(O / "validation_predictions.parquet", index=False)
        print(f"\nSaved validation_predictions.parquet: {len(preds):,} rows across {preds.model.nunique()} arms.", flush=True)

        # Print quick overall summary per arm (especially Arm B Bias check)
        print("\n=== Quick 12-Quarter Summary ===", flush=True)
        for arm in ARMS:
            g = preds[preds.model == arm["name"]]
            e = g.predicted_count.values - g.actual_count.values
            y = g.actual_count.values
            u = np.maximum(g.predicted_count.values, 1e-6)
            dev = 2.0 * np.mean(xlogy(y, y / u) - y + u)
            mf = pd.DataFrame(records)
            mf = mf[mf.model == arm["name"]]
            print(
                f"  {arm['name']:16s} | MAE={np.abs(e).mean():.5f} RMSE={np.sqrt(np.mean(e**2)):.5f} "
                f"Dev={dev:.5f} Bias={e.mean():+.5f} Ratio={y.sum()/g.predicted_count.sum():.4f} "
                f"BestEp={mf.best_epoch.mean():.2f} StopEp={mf.stop_epoch.mean():.2f}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run 2017Q1 pilot check only")
    args = parser.parse_args()

    t0 = time.perf_counter()
    d = p8a_train.load()
    env = dict(
        python=sys.version,
        os=platform.platform(),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        total_gpu_mb=torch.cuda.get_device_properties(0).total_memory / 2**20,
        packages={
            m.__name__: m.__version__
            for m in [np, pd, sklearn, scipy, xgboost, torch, pyarrow, joblib, psutil]
        },
    )
    version = "8D-" + sha(
        (
            json.dumps([CFG, env], sort_keys=True)
            + sha(pd.util.hash_pandas_object(d).values.tobytes())
        ).encode()
    )[:16]
    dump(O / "settings.json", dict(config=CFG, environment=env, version=version))

    records = []
    for q, b, a, tr, h in p8a_train.splits(d):
        if args.pilot and q != "2017Q1":
            continue
        for arm in ARMS:
            try:
                records.append(fit_quarter(arm, q, b, a, tr, h, version))
            except Exception:
                traceback.print_exc()
                with (O / "errors.log").open("a", encoding="utf-8") as f:
                    traceback.print_exc(file=f)
                raise
        pd.DataFrame(records).to_csv(O / "training_manifest.csv", index=False)
        if q == "2017Q1":
            verify_pilot_alignment("2017Q1")
            if args.pilot:
                consolidate_outputs(records)
                print(f"\nPilot finished in {time.perf_counter() - t0:.2f}s.", flush=True)
                return

    assert len(records) == 12 * len(ARMS), f"Expected 72 fits, got {len(records)}"
    consolidate_outputs(records)
    print(f"\nAll 72 fits completed in {time.perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
