import json
from pathlib import Path
import numpy as np
import torch
from .state import BehaviorState


class ProcessedData:
    def __init__(self, root):
        self.root = Path(root)
        self.metadata = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
        with np.load(self.root / "normalization.npz", allow_pickle=False) as values:
            self.normalization = {name: values[name].copy() for name in values.files}

    def split(self, name):
        return Split(self.root / name)


class Split:
    def __init__(self, root):
        self.root = Path(root)
        for name in ("flow", "src", "dst", "timestamps", "labels"):
            setattr(self, name, np.load(self.root / f"{name}.npy", mmap_mode="r"))
        if len({len(getattr(self, name)) for name in ("flow", "src", "dst", "timestamps", "labels")}) != 1:
            raise ValueError(f"Misaligned processed data: {root}")
        if not len(self.flow):
            raise ValueError(f"Empty split: {root}")

    def __len__(self):
        return len(self.flow)


def iter_batches(data, split, config, batch_windows):
    window = int(config["model"]["window_size"])
    rows_per_batch = int(batch_windows) * window
    state = BehaviorState(
        int(data.metadata["num_nodes"]), data.normalization["prior_mean"],
        float(config["model"]["alpha"]),
    )
    pending = None
    cursor = 0
    for start in range(0, len(split), rows_per_batch):
        stop = min(start + rows_per_batch, len(split))
        if cursor < stop:
            scan_end = stop
            while scan_end < len(split) and split.timestamps[scan_end] == split.timestamps[scan_end - 1]:
                scan_end += 1
            profiles = state.scan(
                split.flow[cursor:scan_end], split.src[cursor:scan_end],
                split.dst[cursor:scan_end], split.timestamps[cursor:scan_end],
            )
            pending = profiles if pending is None else {
                name: np.concatenate((pending[name], values)) for name, values in profiles.items()
            }
            cursor = scan_end
        count = stop - start
        padded = ((count + window - 1) // window) * window

        def pack(values):
            array = np.zeros((padded, *values.shape[1:]), dtype=values.dtype)
            array[:count] = values
            return torch.from_numpy(array.reshape(-1, window, *values.shape[1:]))

        times = np.empty(padded, dtype=np.int64)
        times[:count] = split.timestamps[start:stop]
        if count < padded:
            times[count:] = int(times[count - 1]) + np.arange(1, padded - count + 1)
        batch = {
            "flow": pack(split.flow[start:stop]),
            "timestamps": torch.from_numpy(times.reshape(-1, window)),
            "valid_mask": torch.from_numpy((np.arange(padded) < count).reshape(-1, window)),
        }
        for name, values in pending.items():
            batch[name] = pack(values[:count])
        pending = {name: values[count:] for name, values in pending.items()}
        yield batch


def to_device(batch, device):
    return {name: value.to(device) for name, value in batch.items()}
