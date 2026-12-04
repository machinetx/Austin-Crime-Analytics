"""Train a CBG-embedding MLP and share the frozen deep-learning protocol."""

import argparse
from importlib import import_module
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance
import torch
from torch import nn

prepare = import_module("12_prepare_dl_data")
spec = prepare.spec
protocol = prepare.protocol
HYPERPARAMETERS = prepare.DL / "frozen_settings"
CHECKPOINTS = spec.MODELS / "deep_learning"
LOSSES = ("mse", "poisson_nll")
BATCH = 4096
MAX_EPOCHS = 8
PATIENCE = 2

MLP_CONFIGS = [
    {"hidden": [48, 24], "embedding": 8, "dropout": 0.10, "learning_rate": 0.002},
    {"hidden": [96, 48], "embedding": 12, "dropout": 0.20, "learning_rate": 0.001},
]


class MLP(nn.Module):
    def __init__(self, n_features, n_cbgs, hidden, embedding, dropout):
        super().__init__()
        self.embedding = nn.Embedding(n_cbgs, embedding)
        layers = []
        incoming = n_features + embedding
        for width in hidden:
            layers.extend([nn.Linear(incoming, width), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(dropout)])
            incoming = width
        self.layers = nn.Sequential(*layers, nn.Linear(incoming, 1))

    def forward(self, inputs, geography):
        raw = self.layers(torch.cat([inputs, self.embedding(geography)], dim=1))
        return nn.functional.softplus(raw.squeeze(1).float()) + 1e-6


def build(config, width, n_cbgs):
    return MLP(width, n_cbgs, config["hidden"], config["embedding"], config["dropout"])


class Dataset:
    def __init__(self, architecture, device, directory=prepare.DL, sequence_path=None):
        manifest = json.loads((directory / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.rows = pd.read_parquet(directory / prepare.TABULAR_PATH.name)
        assert self.rows["sequence_row"].eq(self.rows.index).all()
        assert not self.rows.duplicated(spec.KEY).any()
        self.device = device
        self.n_cbgs = manifest["n_cbgs"]
        if architecture == "mlp":
            array = self.rows[manifest["mlp_continuous"]].to_numpy(dtype=np.float32)
        else:
            counts = np.load(sequence_path or directory / prepare.SEQUENCE_PATH.name, mmap_mode="r")
            assert tuple(counts.shape) == tuple(manifest["sequence_shape"])
            array = np.array(counts, dtype=np.float32)
        self.x = torch.as_tensor(array, device=device)
        self.geo = torch.as_tensor(self.rows["cbg_index"].to_numpy(dtype=np.int64), device=device)
        self.y = torch.as_tensor(self.rows["target"].to_numpy(dtype=np.float32), device=device)
        self.width = self.x.shape[-1]
        self.mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def indexes(self, positions):
        return torch.as_tensor(np.asarray(positions, dtype=np.int64), device=self.device)

    def scaler(self, indexes):
        first = torch.zeros(self.width, device=self.device)
        second = torch.zeros_like(first)
        count = 0
        for batch in indexes.split(16_384):
            values = self.x[batch].reshape(-1, self.width)
            first += values.sum(dim=0)
            second += values.square().sum(dim=0)
            count += len(values)
        center = first / count
        variance = (second / count - center.square()).clamp_min(0)
        scale = torch.where(variance > 1e-9, variance.sqrt(), torch.ones_like(variance))
        return center, scale

    def predict_batch(self, model, indexes, scaler):
        center, width = scaler
        inputs = (self.x[indexes] - center) / width
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            return model(inputs, self.geo[indexes])


def mean_prediction(dataset, model, indexes, scaler):
    model.eval()
    with torch.inference_mode():
        return torch.cat([dataset.predict_batch(model, batch, scaler) for batch in indexes.split(BATCH)])


def train(dataset, builder, config, loss_name, training, date, validation=None, epochs=MAX_EPOCHS):
    torch.manual_seed(spec.SEED)
    model = builder(config, dataset.width, dataset.n_cbgs).to(dataset.device)
    train_idx = dataset.indexes(training.index)
    scaler = dataset.scaler(train_idx)
    optim = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=1e-4,
                              fused=dataset.device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=MAX_EPOCHS, eta_min=1e-5)
    validation_idx = None if validation is None else dataset.indexes(validation.index)
    best, best_epoch, stale = np.inf, epochs, 0
    trace = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_idx), device=dataset.device)
        for indexes in train_idx[order].split(BATCH):
            if len(indexes) == 1:
                continue
            optim.zero_grad(set_to_none=True)
            prediction = dataset.predict_batch(model, indexes, scaler)
            target = dataset.y[indexes]
            if loss_name == "mse":
                loss = nn.functional.mse_loss(prediction, target)
            else:
                loss = nn.functional.poisson_nll_loss(prediction, target, log_input=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optim.step()
        scheduler.step()
        if validation_idx is not None:
            forecast = mean_prediction(dataset, model, validation_idx, scaler)
            mae = (forecast - dataset.y[validation_idx]).abs().mean().item()
            if not np.isfinite(mae):
                raise RuntimeError(f"Nonfinite validation loss at {date}, epoch {epoch}")
            trace.append(mae)
            if mae < best - 1e-5:
                best, best_epoch, stale = mae, epoch, 0
            else:
                stale += 1
                if stale == PATIENCE:
                    break
    return model, scaler, best, best_epoch, trace


def setting_path(architecture, loss):
    return HYPERPARAMETERS / f"{architecture}_{loss}.json"


def finalize():
    source = pd.read_parquet(prepare.TABULAR_PATH, columns=[*spec.KEY, "target"])
    reference = prepare.rows_for_test(source).set_index(spec.KEY)["target"].sort_index()
    traditional = pd.read_parquet(spec.PREDICTIONS / "xgboost_main_A_180.parquet")
    traditional_target = traditional.set_index(spec.KEY)["target"].sort_index()
    assert reference.index.equals(traditional_target.index)
    np.testing.assert_array_equal(reference, traditional_target)
    scores = []
    for architecture in ("mlp", "cnn"):
        for loss in LOSSES:
            model = f"{architecture}_{loss}"
            frame = pd.read_parquet(spec.PREDICTIONS / f"dl_{model}.parquet").set_index(spec.KEY).sort_index()
            assert frame.index.is_unique and frame.index.equals(reference.index)
            np.testing.assert_array_equal(frame["target"], reference)
            actual = reference.to_numpy(dtype=float)
            predicted = frame["prediction"].to_numpy(dtype=float)
            assert np.isfinite(predicted).all() and np.all(predicted >= 0)
            settings = json.loads(setting_path(architecture, loss).read_text(encoding="utf-8"))
            fits = pd.read_csv(prepare.DL / f"{model}_fits.csv")
            assert len(fits) == 16 and fits["fit_date"].is_unique
            latest = pd.to_datetime(fits["latest_label_availability"], utc=True, format="mixed")
            cutoff = pd.to_datetime(fits["fit_date"]).dt.tz_localize(spec.TZ).dt.tz_convert("UTC")
            assert latest.le(cutoff).all()
            scores.append({
                "model": model, "architecture": architecture, "loss": loss, "n": len(actual),
                "mae": np.abs(predicted - actual).mean(), "rmse": np.sqrt(np.mean((predicted - actual) ** 2)),
                "poisson_deviance": mean_poisson_deviance(actual, np.maximum(predicted, 1e-6)),
                "selected_epochs": settings["epochs"], "validation_mae": settings["validation_mae"],
                "fit_seconds": fits["fit_seconds"].sum(), "peak_rss_mib": fits["peak_rss_mib"].max(),
                "peak_cuda_mib": fits["peak_cuda_mib"].max(),
            })
    result = pd.DataFrame(scores).sort_values("mae")
    result.to_csv(spec.METRICS / "dl_model_comparison.csv", index=False)
    conventional = pd.read_csv(spec.METRICS / "traditional_ml_comparison.csv")
    xgb = conventional.loc[conventional["model"].eq("xgboost") & conventional["breakdown"].eq("overall")].iloc[0]
    path = spec.REPORTS / "07_deep_learning_design.md"
    heading = "## Final deep learning test"
    prefix = path.read_text(encoding="utf-8").split(heading, 1)[0].rstrip()
    best = result.iloc[0]
    lines = [heading, prepare.view(result[["model", "n", "mae", "rmse", "poisson_deviance",
                                           "selected_epochs", "validation_mae"]]),
             f"The best deep learning MAE is {best['mae']:.5f} ({best['model']}) on the identical "
             f"primary test observations. The saved traditional XGBoost MAE is {xgb['mae']:.5f}.",
             "MAE selected configurations on validation. All four architecture–loss pairs were fit "
             "quarterly on the same expanding, mature labels. Test metrics report all four frozen "
             "variants. Poisson deviance uses the same 1e-6 floor as the traditional audit.",
             prepare.view(result[["model", "fit_seconds", "peak_rss_mib", "peak_cuda_mib"]]),
             "To reproduce, run script 12 first. Run scripts 13 and 14 with --stage tune, then "
             "run both with --stage test. Run script 13 with --stage summarize to reconcile the "
             "saved forecasts and rebuild the results. Each checkpoint includes the architecture, "
             "frozen settings, weights, and the scaler fitted for that quarter.",
             "[Deep learning comparison](../results/metrics/dl_model_comparison.csv)"]
    path.write_text(prefix + "\n\n" + "\n\n".join(lines) + "\n", encoding="utf-8")
    print(result[["model", "mae", "rmse", "poisson_deviance"]].to_string(index=False), flush=True)



def cli(architecture, builder, candidates):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "test", "summarize"), required=True)
    parser.add_argument("--loss", choices=(*LOSSES, "both"), default="both")
    args = parser.parse_args()
    if args.stage == "summarize":
        finalize()
        return
    seed = spec.SEED
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Dataset(architecture, device)
    HYPERPARAMETERS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    losses = LOSSES if args.loss == "both" else (args.loss,)
    if args.stage == "tune":
        tuning_rows = spec.training_rows(dataset.rows, spec.VALIDATION_START)
        validation = dataset.rows.loc[dataset.rows["week_start"].between(
            spec.VALIDATION_START, spec.VALIDATION_STOP, inclusive="left")]
        assert validation["usable_from_local"].le(spec.TEST_START.tz_localize(spec.TZ)).all()
        for loss in losses:
            logs = []
            for number, option in enumerate(candidates, 1):
                with protocol.ResourceMeasurement() as usage:
                    _, _, score, epoch, trace = train(dataset, builder, option, loss, tuning_rows,
                                                       spec.VALIDATION_START, validation=validation)
                logs.append(dict(candidate=number, validation_mae=score, epochs=epoch,
                                 architecture=architecture, loss=loss, config=json.dumps(option),
                                 validation_trace=json.dumps(trace), seed=seed, device=str(device),
                                 seconds=usage.seconds, peak_rss_mib=usage.peak_mib))
                print(f"{architecture}/{loss} candidate {number}: val MAE {score:.5f}, "
                      f"epoch {epoch}, {usage.seconds:.1f}s", flush=True)
            scores = pd.DataFrame(logs).sort_values(["validation_mae", "candidate"])
            scores.to_csv(prepare.DL / f"{architecture}_{loss}_validation.csv", index=False)
            winner = scores.iloc[0]
            setting_path(architecture, loss).write_text(json.dumps({
                "architecture": architecture, "loss": loss, "seed": seed, "config": json.loads(winner["config"]),
                "epochs": int(winner["epochs"]), "validation_mae": float(winner["validation_mae"]),
                "batch_size": BATCH, "scheduler_epochs": MAX_EPOCHS,
            }, indent=2), encoding="utf-8")
    else:
        assert all(setting_path(kind, loss).exists() for kind in ("mlp", "cnn") for loss in LOSSES)
        for loss in losses:
            frozen = json.loads(setting_path(architecture, loss).read_text(encoding="utf-8"))
            parts, fits = [], []
            folder = CHECKPOINTS / f"{architecture}_{loss}"
            folder.mkdir(exist_ok=True)
            for date, block in spec.test_quarters(dataset.rows):
                training = spec.training_rows(dataset.rows, date)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                with protocol.ResourceMeasurement() as usage:
                    model, scaler, _, _, _ = train(dataset, builder, frozen["config"], loss, training,
                                                   date, epochs=frozen["epochs"])
                    pred = mean_prediction(dataset, model, dataset.indexes(block.index), scaler).cpu().numpy()
                parts.append(protocol.predictions(block, pred, f"{architecture}_{loss}", "A", 180, date, "dl"))
                record = protocol.fit_record(training, date, usage)
                record.update(architecture=architecture, loss=loss, epochs=frozen["epochs"], device=str(device),
                              peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0)
                fits.append(record)
                torch.save({"state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                            "scaler_center": scaler[0].cpu(), "scaler_scale": scaler[1].cpu(),
                            "n_cbgs": dataset.n_cbgs, "width": dataset.width, "frozen": frozen},
                           folder / f"{date.date()}.pt")
                print(f"{architecture}/{loss} {date.date()}: {len(training):,} train rows, "
                      f"{usage.seconds:.1f}s", flush=True)
            protocol.save_predictions(parts, f"dl_{architecture}_{loss}")
            pd.DataFrame(fits).to_csv(prepare.DL / f"{architecture}_{loss}_fits.csv", index=False)


if __name__ == "__main__":
    cli("mlp", build, MLP_CONFIGS)
