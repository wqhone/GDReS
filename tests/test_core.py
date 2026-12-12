import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from gdres.calibration import continuous_rank, tail_evidence
from gdres.config import load_config, resolve_seed
from gdres.data import ProcessedData, iter_batches
from gdres.metrics import exact_threshold, paper_metrics
from gdres.model import GDReS
from gdres.preprocessing import prepare
from gdres.reconstruction import CausalTransformer
from gdres.state import BehaviorState
from gdres.training import train, evaluate, resolve_device, predict


torch.set_num_threads(1)


def test_tail_and_exact_threshold():
    reference = np.array([1, 2, 2, 4], dtype=np.float32)
    np.testing.assert_allclose(
        tail_evidence(reference, np.array([0, 1, 2, 4, 5], np.float32)),
        -np.log(np.array([5, 4, 2, 1, 1]) / 5),
    )
    labels = np.array([0, 1, 0, 1, 1, 0])
    scores = np.array([0.1, 0.7, 0.7, 0.9, 0.2, 0.2])
    threshold = exact_threshold(scores, labels)
    candidates = np.r_[np.nextafter(scores.max(), np.inf), np.unique(scores)]
    expected = max(paper_metrics(labels, scores, value)["macro_f1"] for value in candidates)
    assert paper_metrics(labels, scores, threshold)["macro_f1"] == expected
    evidence = np.column_stack((labels * 2.0 + np.arange(6) / 10, scores, scores[::-1]))
    weights = continuous_rank(evidence, labels, seed=24, max_pairs=20)
    assert np.all(weights >= 0) and np.isclose(weights.sum(), 1)


def test_one_shared_seed():
    assert resolve_seed({"seed": 25}) == 25
    assert resolve_seed({"seed": 25}, 25) == 25
    try:
        resolve_seed({"seed": 25}, 24)
    except ValueError as error:
        assert "must match" in str(error)
    else:
        raise AssertionError("Independent initialization seeds must be rejected.")


def test_attention_excludes_peers_and_future():
    torch.manual_seed(5)
    transformer = CausalTransformer(
        input_dim=4, transformer_dim=4, num_heads=2, num_layers=1,
        feedforward_dim=8, dropout=0,
    ).eval()
    times = torch.tensor([[1, 2, 2, 3]])
    expected = torch.tensor([[False, True, True, True], [False, False, True, True],
                             [False, True, False, True], [False, False, False, False]])
    assert torch.equal(transformer.causal_mask(4, torch.device("cpu"), times)[0], expected)
    values = torch.randn(1, 4, 4)
    altered = values.clone()
    altered[:, 2:] += 100
    with torch.no_grad():
        original = transformer(values, timestamps=times)["reconstruction"]
        changed = transformer(altered, timestamps=times)["reconstruction"]
    torch.testing.assert_close(original[:, :2], changed[:, :2])


def _small_config(tmp_path):
    raw = {
        "dataset": "synthetic-v3", "input_dim": 3,
        "data": {"timestamp_column": "FLOW_START_MILLISECONDS", "chunk_rows": 40},
        "model": {"edge_dim": 4, "hidden_dim": 4, "heads": 2, "feedforward_dim": 8,
                  "window_size": 4, "edge_dropout": 0.1, "dropout": 0.0},
        "training": {"batch_windows": 3, "evaluation_windows": 4, "max_epochs": 2, "patience": 1},
        "density": {"condition_dim": 4, "blocks": 2, "hidden_dim": 8, "batch_size": 16,
                    "max_epochs": 2, "patience": 1},
        "device": "cpu",
    }
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ids2018_v3.yaml")
    for name, values in raw.items():
        if isinstance(values, dict):
            config[name].update(values)
        else:
            config[name] = values
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return load_config(path)


def test_full_run_and_reload(tmp_path, capsys):
    rng = np.random.default_rng(18)
    rows = 200
    labels = np.tile([0, 0, 0, 1], rows // 4)
    frame = pd.DataFrame({
        "IPV4_SRC_ADDR": np.where(np.arange(rows) % 3 == 0, "a", "b"),
        "IPV4_DST_ADDR": np.where(np.arange(rows) % 4 == 0, "a", "c"),
        "FLOW_START_MILLISECONDS": np.arange(rows) // 9,
        "FLOW_END_MILLISECONDS": np.arange(rows) // 9 + 10,
        "Label": labels, "Attack": np.where(labels, "Attack", "Benign"),
        "f0": rng.normal(size=rows) + labels * 2,
        "f1": rng.normal(size=rows), "f2": np.ones(rows),
    })
    frame.loc[0, "f1"] = np.inf
    csv = tmp_path / "source.csv"
    frame.to_csv(csv, index=False)
    config = _small_config(tmp_path)
    processed = tmp_path / "processed"
    prepare(csv, processed, config, 24)
    data = ProcessedData(processed)
    assert set(data.metadata["features"]) == {"f0", "f1", "f2"}
    assert np.all(data.split("train").labels == 0)
    validation = data.split("validation")
    state = BehaviorState(data.metadata["num_nodes"], data.normalization["prior_mean"], 8)
    expected = state.scan(validation.flow, validation.src, validation.dst, validation.timestamps)
    for batch_windows in (1, 3):
        batches = list(iter_batches(data, validation, config, batch_windows))
        for name in expected:
            values = np.concatenate([batch[name][batch["valid_mask"]].numpy() for batch in batches])
            np.testing.assert_array_equal(values, expected[name])
    output = tmp_path / "result"
    result = train(config, processed, output, 24)
    assert set(path.name for path in output.iterdir()) == {"model.pt", "metrics.json"}
    assert set(result) == {"dataset", "seed", "test"}
    assert result["seed"] == data.metadata["seed"] == 24
    assert len(result["test"]) == 8
    assert len(list(processed.rglob("*.npy"))) == 15
    assert not any("profile" in str(path) for path in processed.rglob("*"))
    model, payload = GDReS.load(output / "model.pt", torch.device("cpu"))
    assert any(name.startswith("encoder.") for name in payload["model"])
    assert any(name.startswith("transformer.") for name in payload["model"])
    assert any(name.startswith("density.") for name in payload["model"])
    assert model.normal_scores.shape[1] == len(data.split("train"))
    reloaded = evaluate(output / "model.pt", processed, tmp_path / "retest.json")
    assert reloaded["test"] == result["test"]
    assert "val_pr_auc=" not in capsys.readouterr().out


def test_v2_preprocessing_keeps_fixed_event_order(tmp_path):
    config = _small_config(tmp_path)
    config["dataset"] = "synthetic-v2"
    config["data"]["timestamp_column"] = None
    rows = 120
    labels = np.arange(rows) % 3 == 0
    frame = pd.DataFrame({
        "IPV4_SRC_ADDR": ["source"] * rows, "IPV4_DST_ADDR": ["destination"] * rows,
        "Label": labels.astype(int), "Attack": np.where(labels, "Attack", "Benign"),
        "f0": np.arange(rows), "f1": np.arange(rows) ** 2, "f2": np.ones(rows),
    })
    csv = tmp_path / "v2.csv"
    frame.to_csv(csv, index=False)
    for folder in ("first", "second"):
        prepare(csv, tmp_path / folder, config, 25)
    data = ProcessedData(tmp_path / "first")
    original_rows = {}
    for name in ("train", "validation", "test"):
        split = data.split(name)
        other = ProcessedData(tmp_path / "second").split(name)
        np.testing.assert_array_equal(split.flow, other.flow)
        np.testing.assert_array_equal(split.timestamps, np.arange(len(split)))
        source = np.rint(split.flow[:, 0] * data.normalization["scale"][0] + data.normalization["minimum"][0]).astype(int)
        original_rows[name] = set(source.tolist())
    assert not original_rows["train"] & original_rows["validation"]
    assert not original_rows["train"] & original_rows["test"]
    assert not original_rows["validation"] & original_rows["test"]
    assert data.normalization["minimum"][0] == min(original_rows["train"])
    assert data.normalization["scale"][0] == max(original_rows["train"]) - min(original_rows["train"])
