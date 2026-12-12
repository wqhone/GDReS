import json
import math
from pathlib import Path
import random
import tempfile
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from tqdm import tqdm
from .calibration import continuous_rank, tail_evidence
from .config import resolve_seed
from .data import ProcessedData, iter_batches, to_device
from .metrics import exact_threshold, paper_metrics
from .model import GDReS


BAR_FORMAT = "{desc} {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"


def resolve_device(name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    return device


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _copy_weights(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


@torch.no_grad()
def _reconstruction_scores(model, data, split, device):
    model.eval()
    scores = np.empty(len(split), dtype=np.float32)
    offset = 0
    for cpu_batch in iter_batches(data, split, model.config, model.config["training"]["evaluation_windows"]):
        batch = to_device(cpu_batch, device)
        residual, _ = model.reconstruct(batch)
        values = residual.square().mean(dim=-1)[batch["valid_mask"]].cpu().numpy()
        scores[offset:offset + len(values)] = values
        offset += len(values)
    return scores


def _fit_reconstruction(model, data, device):
    settings = model.config["training"]
    train, validation = data.split("train"), data.split("validation")
    if np.any(train.labels != 0):
        raise ValueError("Only normal training flows may be used.")
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "weight_decay": settings["encoder_weight_decay"]},
        {"params": model.transformer.parameters(), "weight_decay": settings["transformer_weight_decay"]},
    ], lr=settings["learning_rate"])
    best, stale, best_weights = -math.inf, 0, None
    for _ in tqdm(range(settings["max_epochs"]), desc="Training", bar_format=BAR_FORMAT):
        model.train()
        for cpu_batch in iter_batches(data, train, model.config, settings["batch_windows"]):
            batch = to_device(cpu_batch, device)
            optimizer.zero_grad(set_to_none=True)
            residual, _ = model.reconstruct(batch)
            loss = residual.square().mean(dim=-1)[batch["valid_mask"]].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite reconstruction loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            optimizer.step()
        ap = float(average_precision_score(validation.labels, _reconstruction_scores(model, data, validation, device)))
        if ap > best:
            best, stale, best_weights = ap, 0, _copy_weights(model)
        else:
            stale += 1
        if stale >= settings["patience"]:
            break
    model.load_state_dict(best_weights)
    model.encoder.requires_grad_(False)
    model.transformer.requires_grad_(False)
    model.eval()


class _Workspace:
    def __init__(self, root, data, config):
        self.splits = {}
        self.open_arrays = []
        for name in ("train", "validation"):
            rows = len(data.split(name))
            self.splits[name] = {}
            for field, width in (("values", config["model"]["edge_dim"]), ("context", config["model"]["hidden_dim"]), ("scores", 3)):
                values = np.lib.format.open_memmap(
                    Path(root) / f"{name}_{field}.npy", mode="w+", dtype=np.float32, shape=(rows, width),
                )
                self.splits[name][field] = values
                self.open_arrays.append(values)

    def close(self):
        for values in self.open_arrays:
            values.flush()
            values._mmap.close()
        self.open_arrays.clear()
        self.splits.clear()


@torch.no_grad()
def _prepare_residuals(model, data, work, device):
    model.eval()
    batch_windows = model.config["training"]["evaluation_windows"]
    for name, arrays in work.splits.items():
        split = data.split(name)
        total = math.ceil(len(split) / (batch_windows * model.config["model"]["window_size"]))
        batches = iter_batches(data, split, model.config, batch_windows)
        offset = 0
        for cpu_batch in tqdm(batches, total=total, desc="Processing", bar_format=BAR_FORMAT):
            batch = to_device(cpu_batch, device)
            residual, context = model.reconstruct(batch)
            valid = batch["valid_mask"]
            residual, context = residual[valid], context[valid]
            stop = offset + len(residual)
            arrays["values"][offset:stop] = residual.cpu().numpy()
            arrays["context"][offset:stop] = context.cpu().numpy()
            arrays["scores"][offset:stop, 0] = residual.square().mean(dim=-1).cpu().numpy()
            offset = stop
    model.fit_geometry(work.splits["train"]["values"])
    mean = model.residual_mean.cpu().numpy()
    precision = model.precision.cpu().numpy()
    whitening = model.whitening.cpu().numpy()
    for arrays in work.splits.values():
        for start in range(0, len(arrays["values"]), 65536):
            stop = start + 65536
            centered = np.asarray(arrays["values"][start:stop], dtype=np.float64) - mean
            arrays["scores"][start:stop, 1] = np.einsum("bi,ij,bj->b", centered, precision, centered) / len(mean)
            # Reuse the same temporary space for whitened residuals.
            arrays["values"][start:stop] = (centered @ whitening).astype(np.float32)


def _density_batches(arrays, batch_size, indices=None):
    count = len(arrays["values"]) if indices is None else len(indices)
    for start in range(0, count, batch_size):
        selected = slice(start, start + batch_size) if indices is None else indices[start:start + batch_size]
        yield (
            torch.from_numpy(np.array(arrays["values"][selected], copy=True)),
            torch.from_numpy(np.array(arrays["context"][selected], copy=True)),
        )


def _fit_density(model, data, work, device, seed):
    settings = model.config["density"]
    _seed(seed + 31000)
    model.initialize_density(seed)
    optimizer = torch.optim.AdamW(
        model.density.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
    )
    normal = np.flatnonzero(data.split("validation").labels == 0)
    if not len(normal):
        raise ValueError("Validation must contain normal flows for density selection.")
    best, stale, best_weights = math.inf, 0, None
    for _ in tqdm(range(settings["max_epochs"]), desc="Training", bar_format=BAR_FORMAT):
        model.density.train()
        for residual, context in _density_batches(work.splits["train"], settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = model.density.nll(residual.to(device), context.to(device)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite conditional density loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.density.parameters(), settings["gradient_clip"])
            optimizer.step()
        model.density.eval()
        total, count = 0., 0
        with torch.no_grad():
            for residual, context in _density_batches(work.splits["validation"], settings["batch_size"], normal):
                total += float(model.density.nll(residual.to(device), context.to(device)).sum())
                count += len(residual)
        nll = total / count
        if not math.isfinite(nll):
            raise FloatingPointError("Non-finite normal-validation likelihood.")
        if nll < best:
            best, stale, best_weights = nll, 0, _copy_weights(model.density)
        else:
            stale += 1
        if stale >= settings["patience"]:
            break
    model.density.load_state_dict(best_weights)
    model.eval()


@torch.no_grad()
def _calibrate(model, data, work, device, seed):
    for arrays in work.splits.values():
        offset = 0
        for residual, context in _density_batches(arrays, model.config["density"]["batch_size"]):
            scores = model.density.nll(residual.to(device), context.to(device)).cpu().numpy()
            arrays["scores"][offset:offset + len(scores), 2] = scores
            offset += len(scores)
    reference = np.stack([np.sort(work.splits["train"]["scores"][:, k], kind="mergesort") for k in range(3)])
    validation_scores = work.splits["validation"]["scores"]
    evidence = np.column_stack([tail_evidence(reference[k], validation_scores[:, k]) for k in range(3)])
    labels = data.split("validation").labels
    weights = continuous_rank(evidence, labels, seed=seed)
    threshold = exact_threshold(evidence @ weights, labels)
    model.normal_scores = torch.as_tensor(reference, device=device)
    model.fusion_weights.copy_(torch.as_tensor(weights, device=device))
    model.threshold.fill_(threshold)


@torch.no_grad()
def predict(model, data, device):
    model.eval()
    split = data.split("test")
    scores = np.empty(len(split), dtype=np.float64)
    offset = 0
    for batch in iter_batches(data, split, model.config, model.config["training"]["evaluation_windows"]):
        values = model(to_device(batch, device)).cpu().numpy()
        scores[offset:offset + len(values)] = values
        offset += len(values)
    return paper_metrics(split.labels, scores, float(model.threshold))


def _check_data(data, config):
    metadata = data.metadata
    if metadata["dataset"] != config["dataset"] or len(metadata["features"]) != config["input_dim"]:
        raise ValueError("Processed data do not match the dataset configuration.")
    if metadata["timestamp_column"] != config["data"]["timestamp_column"]:
        raise ValueError("Processed event ordering does not match the configuration.")


def train(config, data_dir, output, seed=None):
    data, output = ProcessedData(data_dir), Path(output)
    _check_data(data, config)
    seed = resolve_seed(data.metadata, seed)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty run directory: {output}")
    _seed(seed)
    device = resolve_device(config["device"])
    model = GDReS(config).to(device)
    output.mkdir(parents=True, exist_ok=True)
    _fit_reconstruction(model, data, device)
    with tempfile.TemporaryDirectory(prefix=".work-", dir=output) as folder:
        work = _Workspace(folder, data, config)
        try:
            _prepare_residuals(model, data, work, device)
            _fit_density(model, data, work, device, seed)
            print("Calibrating...")
            _calibrate(model, data, work, device, seed)
        finally:
            work.close()
    metrics = predict(model, data, device)
    preprocessing = {"metadata": data.metadata, "normalization": data.normalization}
    model.save(output / "model.pt", seed=seed, preprocessing=preprocessing)
    result = {
        "dataset": config["dataset"], "seed": seed, "test": metrics,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return result


def evaluate(checkpoint, data_dir, output):
    data = ProcessedData(data_dir)
    model, payload = GDReS.load(checkpoint)
    device = model.residual_mean.device
    _check_data(data, model.config)
    seed = resolve_seed(data.metadata, payload["seed"])
    reference = payload["preprocessing"]
    if data.metadata["features"] != reference["metadata"]["features"] or any(
        not np.array_equal(data.normalization[name], reference["normalization"][name])
        for name in ("minimum", "scale", "prior_mean")
    ):
        raise ValueError("The processed data use different normalization from the saved model.")
    metrics = predict(model, data, device)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset": model.config["dataset"], "seed": seed, "test": metrics,
    }
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return result
