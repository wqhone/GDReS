from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


SPLITS = ("train", "validation", "test")
IDENTITY = ("IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Label", "Attack")


def _rng(seed, value, *, ordering=False):
    token = (
        f"ctgraph-shared-order-v1\0{seed}\0{value}" if ordering else
        f"ctgraph-shared-split-v2\0class_stratified_ordered\0{seed}\0{value}"
    )
    return np.random.default_rng(int.from_bytes(hashlib.sha256(token.encode()).digest()[:16], "little"))


def _binary(series):
    labels = pd.to_numeric(series, errors="raise").to_numpy()
    if not set(np.unique(labels)) <= {0, 1}:
        raise ValueError("Label must contain binary 0/1 values.")
    return labels.astype(np.int8)


def _times(series):
    values = pd.to_numeric(series, errors="raise").to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Event timestamps must be finite integers.")
    result = values.astype(np.int64)
    if not np.array_equal(values, result):
        raise ValueError("Event timestamps must be integers.")
    return result


def _hypergeom(rng, good, bad, draws):
    if draws <= 0 or good <= 0:
        return 0
    return draws if bad <= 0 else int(rng.hypergeometric(good, bad, draws))


def _partition(csv_path, config, seed):
    timestamp = config["data"]["timestamp_column"]
    columns = ["Label", "Attack"] + ([timestamp] if timestamp else [])
    chunk_rows = config["data"]["chunk_rows"]
    counts, class_labels = Counter(), {}
    for chunk in pd.read_csv(csv_path, usecols=columns, chunksize=chunk_rows, low_memory=True):
        labels = _binary(chunk.Label)
        attacks = chunk.Attack.fillna("Unknown").astype(str).to_numpy()
        for name in np.unique(attacks):
            selected = attacks == name
            counts[str(name)] += int(selected.sum())
            class_labels.setdefault(str(name), set()).update(np.unique(labels[selected]).tolist())
    if not counts or any(len(values) != 1 for values in class_labels.values()):
        raise ValueError("Each Attack class must map to a single binary label.")
    states = {}
    for name in sorted(counts):
        train = int(round(counts[name] * 0.8))
        validation = int(round((counts[name] - train) * 0.5))
        test = counts[name] - train - validation
        if min(train, validation, test) <= 0:
            raise ValueError(f"Class {name!r} is too small for 8/1/1 partitioning.")
        states[name] = {
            "train": train, "validation": validation, "test": test,
            "remaining": counts[name], "rng": _rng(seed, name),
        }
    target = {
        split: {"ids": np.empty(sum(state[split] for state in states.values()), np.int64),
                "timestamps": np.empty(sum(state[split] for state in states.values()), np.int64),
                "labels": np.empty(sum(state[split] for state in states.values()), np.int8)}
        for split in SPLITS
    }
    offsets = dict.fromkeys(SPLITS, 0)
    source_start = 0
    for chunk in pd.read_csv(csv_path, usecols=columns, chunksize=chunk_rows, low_memory=True):
        labels = _binary(chunk.Label)
        attacks = chunk.Attack.fillna("Unknown").astype(str).to_numpy()
        times = _times(chunk[timestamp]) if timestamp else np.arange(source_start, source_start + len(chunk))
        for name in np.unique(attacks):
            positions = np.flatnonzero(attacks == name)
            state = states[str(name)]
            count = len(positions)
            n_train = _hypergeom(state["rng"], state["train"], state["remaining"] - state["train"], count)
            n_val = _hypergeom(
                state["rng"], state["validation"],
                state["remaining"] - state["train"] - state["validation"], count - n_train,
            )
            n_test = _hypergeom(
                state["rng"], state["test"],
                state["remaining"] - state["train"] - state["validation"] - state["test"],
                count - n_train - n_val,
            )
            permutation = state["rng"].permutation(count)
            cursor = 0
            for split, take in zip(SPLITS, (n_train, n_val, n_test)):
                selected = positions[permutation[cursor:cursor + take]]
                begin = offsets[split]
                end = begin + take
                target[split]["ids"][begin:end] = source_start + selected
                target[split]["timestamps"][begin:end] = times[selected]
                target[split]["labels"][begin:end] = labels[selected]
                cursor += take
                offsets[split] = end
                state[split] -= take
            state["remaining"] -= count
        source_start += len(chunk)
    if any(state[name] for state in states.values() for name in (*SPLITS, "remaining")):
        raise RuntimeError("Incomplete class partition.")
    for split, arrays in target.items():
        order = np.lexsort((arrays["ids"], arrays["timestamps"])) if timestamp else _rng(
            seed, split, ordering=True,
        ).permutation(len(arrays["ids"]))
        target[split] = {name: values[order] for name, values in arrays.items()}
    normal = target["train"]["labels"] == 0
    target["train"] = {name: values[normal] for name, values in target["train"].items()}
    if not timestamp:
        for arrays in target.values():
            arrays["timestamps"] = np.arange(len(arrays["ids"]), dtype=np.int64)
    return target


def _numeric(frame, features):
    values = frame.loc[:, features].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=np.float64, copy=True)
    values[~np.isfinite(values)] = 0.0
    return values


def prepare(csv_path, output, config, seed):
    csv_path, output = Path(csv_path), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty preprocessing output directory: {output}")
    header = list(pd.read_csv(csv_path, nrows=0).columns)
    timestamp = config["data"]["timestamp_column"]
    required = set(IDENTITY) | ({timestamp} if timestamp else set())
    if required - set(header):
        raise ValueError(f"Missing columns: {sorted(required - set(header))}")
    excluded = set(IDENTITY) | {"FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "_CT_SYNTHETIC_TIMESTAMP"}
    features = [name for name in header if name not in excluded]
    if len(features) != config["input_dim"]:
        raise ValueError(f"Expected {config['input_dim']} flow attributes, found {len(features)}.")
    print("Preparing data...")
    partitions = _partition(csv_path, config, int(seed))
    ids = np.concatenate([partitions[name]["ids"] for name in SPLITS])
    split_codes = np.concatenate([np.full(len(partitions[name]["ids"]), i, np.uint8) for i, name in enumerate(SPLITS)])
    positions = np.concatenate([np.arange(len(partitions[name]["ids"]), dtype=np.int64) for name in SPLITS])
    order = np.argsort(ids, kind="mergesort")
    ids, split_codes, positions = ids[order], split_codes[order], positions[order]
    del order
    if np.any(ids[1:] == ids[:-1]):
        raise RuntimeError("Partition memberships overlap.")
    chunk_rows = config["data"]["chunk_rows"]
    columns = list(IDENTITY) + features
    nodes = {}
    minimum = np.full(len(features), np.inf, dtype=np.float64)
    maximum = np.full(len(features), -np.inf, dtype=np.float64)

    def selected_chunks():
        offset = 0
        for chunk in pd.read_csv(csv_path, usecols=columns, chunksize=chunk_rows, low_memory=True):
            stop = offset + len(chunk)
            left, right = np.searchsorted(ids, [offset, stop])
            if right > left:
                yield chunk.iloc[ids[left:right] - offset], left, right
            offset = stop

    for selected, left, right in selected_chunks():
        for name in IDENTITY[:2]:
            for endpoint in pd.unique(selected[name].astype(str)):
                if endpoint not in nodes:
                    nodes[endpoint] = len(nodes)
        train = split_codes[left:right] == 0
        if train.any():
            values = _numeric(selected.iloc[np.flatnonzero(train)], features)
            minimum = np.minimum(minimum, values.min(axis=0))
            maximum = np.maximum(maximum, values.max(axis=0))
    if not np.isfinite(minimum).all():
        raise ValueError("The normal training set is empty.")
    scale = maximum - minimum
    scale[scale == 0] = 1.0
    output.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for split in SPLITS:
        folder = output / split
        folder.mkdir()
        rows = len(partitions[split]["ids"])
        arrays[split] = {}
        for name, dtype, shape in (
            ("flow", np.float32, (rows, len(features))),
            ("src", np.int64, (rows,)), ("dst", np.int64, (rows,)),
        ):
            arrays[split][name] = np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
        np.save(folder / "timestamps.npy", partitions[split]["timestamps"], allow_pickle=False)
        np.save(folder / "labels.npy", partitions[split]["labels"], allow_pickle=False)
    written = dict.fromkeys(SPLITS, 0)
    for selected, left, right in selected_chunks():
        values = np.clip((_numeric(selected, features) - minimum) / scale, -10, 10).astype(np.float32)
        endpoints = {
            target: np.fromiter((nodes[value] for value in selected[source].astype(str)), dtype=np.int64)
            for target, source in zip(("src", "dst"), IDENTITY[:2])
        }
        for code, split in enumerate(SPLITS):
            mask = split_codes[left:right] == code
            places = positions[left:right][mask]
            arrays[split]["flow"][places] = values[mask]
            for name in endpoints:
                arrays[split][name][places] = endpoints[name][mask]
            written[split] += int(mask.sum())
    if any(written[split] != len(partitions[split]["ids"]) for split in SPLITS):
        raise RuntimeError("Could not recover all partition members from the CSV.")
    train = arrays["train"]["flow"]
    total = np.zeros(len(features), dtype=np.float64)
    for start in range(0, len(train), chunk_rows):
        total += np.asarray(train[start:start + chunk_rows], dtype=np.float64).sum(axis=0)
    prior = (total / len(train)).astype(np.float32)
    for fields in arrays.values():
        for values in fields.values():
            values.flush()
            values._mmap.close()
    np.savez(output / "normalization.npz", minimum=minimum, scale=scale, prior_mean=prior)
    metadata = {
        "dataset": config["dataset"], "seed": int(seed), "num_nodes": len(nodes),
        "features": features, "timestamp_column": timestamp, "rows": written,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Processed data: {output}")
