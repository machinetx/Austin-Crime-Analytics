"""Phase 9 Task 3: Controlled 12-quarter ablation & strong tabular/neural baselines.

Models (all 12 quarters 2017Q1-2019Q4, seed=42, A/180, strict As-of & maturity gating):
  XGBoost (6 new arms, Phase 8A hyperparams):
    - xgb_s1_queen     : S0 + S1(W_queen_1nn)
    - xgb_s1_knn6      : S0 + S1(W_knn6)
    - xgb_s1_dist      : S0 + S1(W_dist_decay)
    - xgb_s1_shuffled  : S0 + S1(W_shuffled) [Negative Control]
    - xgb_m1           : S0 + M1 (Citywide LOO Momentum)
    - xgb_s1_m1        : S0 + S1(primary) + M1
  Poisson GLM (3 new arms, L2=0.1 L-BFGS-B):
    - poisson_s1_queen : S0 + S1(W_queen_1nn)
    - poisson_m1       : S0 + M1
    - poisson_s1_m1    : S0 + S1(primary) + M1
  MLP-Poisson (3 new arms, Phase 8D strict rules: Poisson NLL + Poisson NLL ES, ep20/pat5, float64 centered scaler):
    - mlp_pois_s0_ep20      : S0 (48 cont + emb8), 1-stage (tr -> h ES)
    - mlp_pois_s1_m1_ep20   : S0 + S1(primary) + M1 (70 cont + emb8), 1-stage (tr -> h ES)
    - mlp_pois_s1_m1_2stage : Stage 1 best_epoch from mlp_pois_s1_m1_ep20 -> Stage 2 refit on full mature `a`
"""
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
sys.path.insert(0, str(RE / "phase8d"))
sys.path.insert(0, str(O))

from config import P, SEED, mod, np, pd, spec
import joblib
import psutil
import pyarrow
import scipy
from scipy.optimize import minimize
from scipy.special import xlogy
import sklearn
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
import xgboost

import train as p8a_train
from train_d import EarlyStopper, compute_val_metrics, scale_float64_centered
from weights_p9 import load_p9_weights
from features_p9 import (
    M1_COLS,
    M1_LOG1P_COLS,
    M1_RAW_COLS,
    S1_COLS,
    S1_LOG1P_COLS,
    S1_RAW_COLS,
    build_m1_features,
    build_s1_features,
)

dl = mod("13_train_mlp")
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.set_num_threads(4)
DEVICE = "cuda"

S0_TREE_COLS = list(spec.FEATURES)  # 53
S0_MLP_COLS = list(spec.HISTORY + spec.TEMPORAL)  # 48
LOG1P_SET = set(spec.HISTORY) | set(S1_LOG1P_COLS) | set(M1_LOG1P_COLS)

CFG = dict(
    seed=42,
    alpha=0.1,
    tol=1e-6,
    maxiter=600,
    inner_weeks=13,
    epochs=20,
    patience=5,
    delta=1e-5,
    batch=4096,
    mlp=dict(hidden=[64, 32], embedding=8, dropout=0.1, learning_rate=0.001),
    optimizer="AdamW",
    weight_decay=0.01,
    clip=5.0,
    es_metric="poisson_nll",
    mixed_precision=False,
    scaler="float64_centered",
    xgb=dict(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        objective="count:poisson",
        tree_method="hist",
        n_jobs=6,
        random_state=42,
    ),
    version="9.1",
)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def dump(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, default=str, indent=2), encoding="utf-8")


def build_feature_panels(d: pd.DataFrame, weights: dict, geoids: pd.Index):
    """Precompute S1 (for all 4 spatial weights) and M1 strictly from As-of columns on d (2004-2019)."""
    t0 = time.perf_counter()
    s1_by_w = {wname: build_s1_features(d, W, geoids) for wname, W in weights.items()}
    m1_df = build_m1_features(d, geoids)
    print(f"Precomputed S1 (4 matrices x 13 cols) & M1 (9 cols) on {len(d):,} rows in {time.perf_counter()-t0:.2f}s.", flush=True)
    return s1_by_w, m1_df


def assemble_matrix(df_slice: pd.DataFrame, base_cols: list, s1_df: pd.DataFrame = None, m1_df: pd.DataFrame = None):
    parts = [df_slice[base_cols]]
    if s1_df is not None:
        parts.append(s1_df.loc[df_slice.index])
    if m1_df is not None:
        parts.append(m1_df.loc[df_slice.index])
    out = pd.concat(parts, axis=1)
    return out


def glm_design(df_x: pd.DataFrame) -> np.ndarray:
    cols = []
    for c in df_x.columns:
        v = df_x[c].to_numpy(dtype=np.float64)
        if c in LOG1P_SET:
            assert np.min(v) >= -1e-7, f"Negative value in log1p column {c}: {np.min(v)}"
            v = np.log1p(np.maximum(v, 0.0))
        cols.append(v)
    return np.column_stack(cols)


def fit_poisson_glm(a_df: pd.DataFrame, ax: pd.DataFrame, bx: pd.DataFrame, b_df: pd.DataFrame, alpha: float = 0.1):
    sc = StandardScaler()
    X_tr = np.ascontiguousarray(sc.fit_transform(glm_design(ax)))
    ids = pd.Index(sorted(a_df.geoid.unique()))
    g = ids.get_indexer(a_df.geoid)
    y = a_df.target.to_numpy(float)
    n, p = X_tr.shape

    def fun(w):
        z = X_tr @ w[:p] + w[p + g] + w[-1]
        z_clip = np.clip(z, -20.0, 20.0)
        mu = np.exp(z_clip)
        r = (mu - y) / n
        grad = np.r_[X_tr.T @ r, np.bincount(g, r, minlength=len(ids)), r.sum()]
        grad[:-1] += alpha * w[:-1]
        loss = (mu - y * z_clip).mean() + alpha * (w[:-1] @ w[:-1]) / 2.0
        return float(loss), grad

    w0 = np.r_[np.zeros(p + len(ids)), np.log(y.mean())]
    res = minimize(
        fun, w0, method="L-BFGS-B", jac=True,
        options=dict(gtol=CFG["tol"], ftol=1e-12, maxiter=CFG["maxiter"]),
    )
    assert res.success, f"Poisson GLM L-BFGS-B failed: {res.message}"

    g_te = ids.get_indexer(b_df.geoid)
    assert min(g_te) >= 0
    X_te = sc.transform(glm_design(bx))
    pred = np.exp(X_te @ res.x[:p] + res.x[p + g_te] + res.x[-1])
    info = dict(
        iterations=int(res.nit),
        grad_inf_norm=float(np.max(np.abs(res.jac))),
        max_abs_coef=float(np.max(np.abs(res.x[:-1]))),
        alpha=float(alpha),
    )
    return (sc, ids, res.x, list(ax.columns)), pred, info


def fit_mlp_poisson_1stage(tr_df, h_df, b_df, tr_x, h_x, b_x, path: Path, meta: dict):
    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])

    ids = pd.Index(sorted(tr_df.geoid.unique()))
    sub_geo = pd.concat([tr_df.geoid, h_df.geoid, b_df.geoid], ignore_index=True)
    g = ids.get_indexer(sub_geo)
    assert min(g) >= 0

    geo = torch.tensor(g, device=DEVICE)
    x_raw = torch.tensor(
        np.vstack([tr_x.to_numpy("float32"), h_x.to_numpy("float32"), b_x.to_numpy("float32")]),
        device=DEVICE,
    )
    n = len(tr_df)
    end = n + len(h_df)
    y = torch.tensor(
        np.concatenate([tr_df.target.to_numpy("float32"), h_df.target.to_numpy("float32")]),
        device=DEVICE,
    )

    m, s = scale_float64_centered(x_raw, n)
    x = ((x_raw.to(m.dtype) - m) / s).float()

    net = dl.build(CFG["mlp"], x.shape[1], len(ids)).to(DEVICE)
    meta["init_hash"] = sha(b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["mlp"]["learning_rate"], weight_decay=CFG["weight_decay"])

    stopper = EarlyStopper(patience=CFG["patience"], min_delta=CFG["delta"])
    best_state = None
    trace = []

    for epoch in range(1, CFG["epochs"] + 1):
        net.train()
        total = 0.0
        order = torch.randperm(n, device=DEVICE)
        for idx in order.split(CFG["batch"]):
            opt.zero_grad(set_to_none=True)
            p = net(x[idx], geo[idx])
            loss = torch.nn.functional.poisson_nll_loss(p, y[idx], log_input=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CFG["clip"])
            opt.step()
            total += loss.detach() * len(idx)

        net.eval()
        with torch.no_grad():
            pv = net(x[n:end], geo[n:end])
        vm = compute_val_metrics(pv, y[n:end], eps=1e-6)
        es_val = vm["val_poisson_nll"]
        is_best, just_stopped = stopper.step(epoch, es_val)
        if is_best:
            best_state = copy.deepcopy(net.state_dict())
        trace.append(
            dict(
                epoch=epoch,
                train_loss=float(total.item() / n),
                val_poisson_nll=vm["val_poisson_nll"],
                val_poisson_deviance=vm["val_poisson_deviance"],
                val_mse=vm["val_mse"],
                val_mae=vm["val_mae"],
                val_mean_bias=vm["val_mean_bias"],
            )
        )
        if stopper.stopped:
            break

    stopper.finalize(CFG["epochs"])
    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(x[end:], geo[end:]).cpu().numpy()

    meta.update(
        best_epoch=stopper.best_epoch,
        stop_epoch=stopper.stop_epoch,
        best_val_nll=stopper.best,
        reason=stopper.reason,
        scaler_n_rows=n,
        n_features=int(x.shape[1]),
        inner_start=h_df.week_start.min(),
        inner_end=h_df.week_start.max(),
        trace=json.dumps(trace),
    )
    torch.save(
        dict(state=best_state, mean=m, scale=s, ids=ids.tolist(), cols=list(tr_x.columns), config=CFG, epoch=stopper.best_epoch),
        path / "best.pt",
    )
    return pred


def fit_mlp_poisson_2stage(a_df, b_df, a_x, b_x, stage1_best_epoch: int, path: Path, meta: dict):
    """Stage 2 Refit: strictly mature `a` (usable_from_local <= fit_date), scaler fit ONLY on `a`, exact best_epoch epochs."""
    assert a_df.usable_from_local.max() <= b_df.forecast_origin_local.min(), "Stage 2 maturity leakage!"
    assert stage1_best_epoch >= 1 and stage1_best_epoch <= CFG["epochs"]

    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])

    ids = pd.Index(sorted(a_df.geoid.unique()))
    sub_geo = pd.concat([a_df.geoid, b_df.geoid], ignore_index=True)
    g = ids.get_indexer(sub_geo)
    assert min(g) >= 0

    geo = torch.tensor(g, device=DEVICE)
    x_raw = torch.tensor(
        np.vstack([a_x.to_numpy("float32"), b_x.to_numpy("float32")]),
        device=DEVICE,
    )
    n = len(a_df)
    y = torch.tensor(a_df.target.to_numpy("float32"), device=DEVICE)

    # Strictly fit float64 centered scaler ONLY on `a` (rows 0..n-1)
    m, s = scale_float64_centered(x_raw, n)
    x = ((x_raw.to(m.dtype) - m) / s).float()

    net = dl.build(CFG["mlp"], x.shape[1], len(ids)).to(DEVICE)
    meta["init_hash"] = sha(b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["mlp"]["learning_rate"], weight_decay=CFG["weight_decay"])

    trace = []
    for epoch in range(1, stage1_best_epoch + 1):
        net.train()
        total = 0.0
        order = torch.randperm(n, device=DEVICE)
        for idx in order.split(CFG["batch"]):
            opt.zero_grad(set_to_none=True)
            p = net(x[idx], geo[idx])
            loss = torch.nn.functional.poisson_nll_loss(p, y[idx], log_input=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CFG["clip"])
            opt.step()
            total += loss.detach() * len(idx)
        trace.append(dict(epoch=epoch, train_loss=float(total.item() / n)))

    net.eval()
    with torch.no_grad():
        pred = net(x[n:], geo[n:]).cpu().numpy()

    meta.update(
        best_epoch=int(stage1_best_epoch),
        stop_epoch=int(stage1_best_epoch),
        reason="two_stage_fixed_ep",
        scaler_n_rows=n,
        n_features=int(x.shape[1]),
        trace=json.dumps(trace),
    )
    torch.save(
        dict(
            state=copy.deepcopy(net.state_dict()),
            mean=m,
            scale=s,
            ids=ids.tolist(),
            cols=list(a_x.columns),
            config=CFG,
            epoch=int(stage1_best_epoch),
            scaler_n_rows=n,
        ),
        path / "best.pt",
    )
    return pred


def get_model_specs(primary_w: str):
    return [
        # XGBoost ablation (6 new arms)
        dict(name="xgb_s1_queen", family="xgb", label="XGB + S1 (Queen+1NN)", s1_w="W_queen_1nn", use_m1=False),
        dict(name="xgb_s1_knn6", family="xgb", label="XGB + S1 (KNN-6)", s1_w="W_knn6", use_m1=False),
        dict(name="xgb_s1_dist", family="xgb", label="XGB + S1 (Dist Decay)", s1_w="W_dist_decay", use_m1=False),
        dict(name="xgb_s1_shuffled", family="xgb", label="XGB + S1 (Shuffled NegCtrl)", s1_w="W_shuffled", use_m1=False),
        dict(name="xgb_m1", family="xgb", label="XGB + M1 (City Momentum)", s1_w=None, use_m1=True),
        dict(name="xgb_s1_m1", family="xgb", label=f"XGB + S1({primary_w}) + M1", s1_w=primary_w, use_m1=True),
        # Poisson GLM controls (3 new arms)
        dict(name="poisson_s1_queen", family="poisson", label="Poisson + S1 (Queen+1NN)", s1_w="W_queen_1nn", use_m1=False),
        dict(name="poisson_m1", family="poisson", label="Poisson + M1 (City Momentum)", s1_w=None, use_m1=True),
        dict(name="poisson_s1_m1", family="poisson", label=f"Poisson + S1({primary_w}) + M1", s1_w=primary_w, use_m1=True),
        # MLP-Poisson upgraded + Two-Stage Refit (3 new arms)
        dict(name="mlp_pois_s0_ep20", family="mlp_1stage", label="MLP-Pois (S0, ep20)", s1_w=None, use_m1=False),
        dict(name="mlp_pois_s1_m1_ep20", family="mlp_1stage", label=f"MLP-Pois (S1+M1, ep20)", s1_w=primary_w, use_m1=True),
        dict(
            name="mlp_pois_s1_m1_2stage",
            family="mlp_2stage",
            label=f"MLP-Pois (S1+M1, 2-Stage)",
            s1_w=primary_w,
            use_m1=True,
            stage1_source="mlp_pois_s1_m1_ep20",
        ),
    ]


def fit_one(mspec, q, b, a, tr, h, s1_by_w, m1_df, version):
    name = mspec["name"]
    fam = mspec["family"]
    path = O / "runs" / q / name
    path.mkdir(parents=True, exist_ok=True)
    done = path / "done.json"

    if done.exists():
        record = json.loads(done.read_text(encoding="utf-8"))
        if record.get("version") == version and all(
            (path / k).exists() and sha((path / k).read_bytes()) == v for k, v in record["hashes"].items()
        ):
            return record
        done.unlink()

    start = time.perf_counter()
    t = b.forecast_origin_local.min()
    s1_df = s1_by_w[mspec["s1_w"]] if mspec["s1_w"] else None
    m1_use = m1_df if mspec["use_m1"] else None

    nn = fam in ("mlp_1stage", "mlp_2stage")
    train_df = tr if fam == "mlp_1stage" else a

    meta = dict(
        model=name,
        label=mspec["label"],
        family=fam,
        s1_weight=mspec["s1_w"] or "none",
        use_m1=bool(mspec["use_m1"]),
        quarter=q,
        version=version,
        fit=t,
        n_train=len(train_df),
        last_train=train_df.week_start.max(),
        train_available=train_df.usable_from_local.max(),
        latest_eligible=a.usable_from_local.max(),
        n_test=len(b),
        seed=CFG["seed"],
        device=DEVICE if nn else "cpu",
    )

    if nn:
        torch.cuda.reset_peak_memory_stats()

    with threadpool_limits(6):
        if fam == "xgb":
            ax = assemble_matrix(a, S0_TREE_COLS, s1_df, m1_use)
            bx = assemble_matrix(b, S0_TREE_COLS, s1_df, m1_use)
            model = xgboost.XGBRegressor(**CFG["xgb"]).fit(ax, a.target)
            pred = model.predict(bx)
            model.save_model(path / "model.ubj")
            booster = model.get_booster()
            gain = booster.get_score(importance_type="gain")
            tot_gain = booster.get_score(importance_type="total_gain")
            weight = booster.get_score(importance_type="weight")
            imp_rows = [
                dict(
                    model=name,
                    quarter=q,
                    feature=c,
                    gain=float(gain.get(c, 0.0)),
                    total_gain=float(tot_gain.get(c, 0.0)),
                    weight=float(weight.get(c, 0.0)),
                )
                for c in ax.columns
            ]
            pd.DataFrame(imp_rows).to_csv(path / "importance.csv", index=False)
            meta["n_features"] = int(ax.shape[1])

        elif fam == "poisson":
            ax = assemble_matrix(a, S0_TREE_COLS, s1_df, m1_use)
            bx = assemble_matrix(b, S0_TREE_COLS, s1_df, m1_use)
            obj, pred, info = fit_poisson_glm(a, ax, bx, b, alpha=CFG["alpha"])
            joblib.dump(obj, path / "model.joblib")
            meta.update(info)
            meta["n_features"] = int(ax.shape[1])

        elif fam == "mlp_1stage":
            tr_x = assemble_matrix(tr, S0_MLP_COLS, s1_df, m1_use)
            h_x = assemble_matrix(h, S0_MLP_COLS, s1_df, m1_use)
            b_x = assemble_matrix(b, S0_MLP_COLS, s1_df, m1_use)
            pred = fit_mlp_poisson_1stage(tr, h, b, tr_x, h_x, b_x, path, meta)

        elif fam == "mlp_2stage":
            s1_done_path = O / "runs" / q / mspec["stage1_source"] / "done.json"
            assert s1_done_path.exists(), f"Missing Stage 1 result: {s1_done_path}"
            s1_rec = json.loads(s1_done_path.read_text(encoding="utf-8"))
            s1_ep = int(s1_rec["best_epoch"])
            meta["stage1_source"] = mspec["stage1_source"]
            meta["stage1_best_epoch"] = s1_ep
            a_x = assemble_matrix(a, S0_MLP_COLS, s1_df, m1_use)
            b_x = assemble_matrix(b, S0_MLP_COLS, s1_df, m1_use)
            pred = fit_mlp_poisson_2stage(a, b, a_x, b_x, s1_ep, path, meta)
        else:
            raise ValueError(fam)

    assert np.isfinite(pred).all() and float(np.min(pred)) >= 0.0 and len(pred) == len(b)

    out = b[spec.KEY + ["target", "forecast_origin_local", "usable_from_local"]].copy()
    out = out.rename(columns={"forecast_origin_local": "forecast_origin", "target": "actual_count"})
    out = out.assign(
        model=name,
        model_label=mspec["label"],
        model_version=version,
        refit_quarter=q,
        training_cutoff=t,
        latest_eligible_label_date=a.usable_from_local.max(),
        last_gradient_week=train_df.week_start.max(),
        predicted_count=pred.astype(float),
        scenario="A",
        maturity_days=180,
        seed=CFG["seed"],
    )
    out["residual"] = out.actual_count - out.predicted_count
    out["absolute_error"] = out.residual.abs()
    out["squared_error"] = out.residual ** 2
    out.to_parquet(path / "pred.parquet", index=False)

    meta.update(
        seconds=time.perf_counter() - start,
        gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20 if nn else 0.0,
        rss_mb=psutil.Process().memory_info().rss / 2**20,
        free_gb=shutil.disk_usage(O).free / 2**30,
    )
    meta["hashes"] = {f.name: sha(f.read_bytes()) for f in path.iterdir() if f.is_file() and f != done}
    dump(done, meta)
    extra = f"best_ep={meta.get('best_epoch', '-')}" if nn else f"iter={meta.get('iterations', '-')}"
    print(f"  {q} {name:24s} ({extra:10s}) sec={meta['seconds']:.2f} gpu={meta['gpu_peak_mb']:.1f}MB", flush=True)
    return meta


def quick_summary(names: list):
    print("\n=== Quick Summary (12 Quarters, N=94,671) ===", flush=True)
    for name in names:
        files = sorted((O / "runs").glob(f"*/{name}/pred.parquet"))
        if len(files) != 12:
            continue
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        y = df.actual_count.to_numpy(float)
        p = df.predicted_count.to_numpy(float)
        e = p - y
        u = np.maximum(p, 1e-6)
        dev = 2.0 * np.mean(xlogy(y, y / u) - y + u)
        print(
            f"  {name:24s} | MAE={np.abs(e).mean():.5f} RMSE={np.sqrt(np.mean(e**2)):.5f} "
            f"Dev={dev:.5f} Bias={e.mean():+.5f} Ratio={y.sum()/p.sum():.4f}",
            flush=True,
        )


def consolidate_all(specs_all: list, records: list):
    pd.DataFrame(records).to_csv(O / "training_manifest.csv", index=False)
    names = [s["name"] for s in specs_all]
    pred_parts = []
    for name in names:
        files = sorted((O / "runs").glob(f"*/{name}/pred.parquet"))
        assert len(files) == 12, f"{name}: expected 12 quarters, found {len(files)}"
        pred_parts.append(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
    preds = pd.concat(pred_parts, ignore_index=True).sort_values(["model", "week_start", "geoid"], ignore_index=True)
    assert len(preds) == len(names) * 94671
    preds.to_parquet(O / "validation_predictions.parquet", index=False)

    # Consolidate XGBoost feature importance (12-quarter mean gain & total_gain)
    imp_files = sorted((O / "runs").glob("*/xgb_s1_m1/importance.csv"))
    imp_all = pd.concat([pd.read_csv(f) for f in imp_files], ignore_index=True)
    imp_sum = (
        imp_all.groupby("feature", as_index=False)
        .agg(
            mean_gain=("gain", "mean"),
            sd_gain=("gain", "std"),
            mean_total_gain=("total_gain", "mean"),
            sum_total_gain=("total_gain", "sum"),
            mean_weight=("weight", "mean"),
            quarters_used=("weight", lambda s: int((s > 0).sum())),
        )
        .sort_values("mean_total_gain", ascending=False, ignore_index=True)
    )
    imp_sum["total_gain_share"] = imp_sum["sum_total_gain"] / imp_sum["sum_total_gain"].sum()
    imp_sum["feature_group"] = np.where(
        imp_sum["feature"].isin(S1_COLS),
        "S1 (Spatial Lag)",
        np.where(imp_sum["feature"].isin(M1_COLS), "M1 (City Momentum)", "S0 (Original)"),
    )
    imp_sum.to_csv(O / "xgb_feature_importance.csv", index=False)
    print(f"\nConsolidated validation_predictions.parquet ({len(preds):,} rows across {len(names)} models) and xgb_feature_importance.csv.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "xgb_screen", "full"], required=True)
    parser.add_argument("--primary", default="W_queen_1nn", choices=["W_queen_1nn", "W_knn6", "W_dist_decay"])
    args = parser.parse_args()

    t0 = time.perf_counter()
    d = p8a_train.load()
    weights, geoids, w_meta = load_p9_weights()
    s1_by_w, m1_df = build_feature_panels(d, weights, geoids)

    specs_all = get_model_specs(args.primary)
    env = dict(
        python=sys.version,
        os=platform.platform(),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        primary_spatial_weight=args.primary,
        packages={m.__name__: m.__version__ for m in [np, pd, sklearn, scipy, xgboost, torch, pyarrow, joblib, psutil]},
    )
    version_base = "9-" + sha((json.dumps([CFG, env], sort_keys=True) + str(w_meta["sigma_km"])).encode())[:16]
    dump(O / "settings.json", dict(config=CFG, environment=env, weights_meta=w_meta, primary_w=args.primary, version=version_base))

    if args.stage == "pilot":
        target_specs = specs_all
        quarters_filter = {"2017Q1"}
    elif args.stage == "xgb_screen":
        target_specs = [s for s in specs_all if s["name"] in {"xgb_s1_queen", "xgb_s1_knn6", "xgb_s1_dist", "xgb_s1_shuffled", "xgb_m1"}]
        quarters_filter = None
    else:
        target_specs = specs_all
        quarters_filter = None

    records = []
    for q, b, a, tr, h in p8a_train.splits(d):
        if quarters_filter is not None and q not in quarters_filter:
            continue
        for mspec in target_specs:
            # Stable per-model version hash (so xgb_screen runs are reused cleanly even if primary_w changes for s1_m1)
            m_ver = "9-" + sha(json.dumps([CFG, mspec], sort_keys=True).encode())[:16]
            records.append(fit_one(mspec, q, b, a, tr, h, s1_by_w, m1_df, m_ver))

    if args.stage == "xgb_screen":
        quick_summary([s["name"] for s in target_specs])
    elif args.stage == "full":
        quick_summary([s["name"] for s in specs_all])
        consolidate_all(specs_all, records)
    print(f"\nStage '{args.stage}' completed in {time.perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
