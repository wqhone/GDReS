from pathlib import Path
import yaml


FIELDS = {
    "data": {"chunk_rows", "timestamp_column"},
    "model": {
        "alpha", "effective_count", "edge_dim", "edge_dropout", "hidden_dim",
        "heads", "layers", "feedforward_dim", "dropout", "window_size",
    },
    "training": {
        "learning_rate", "encoder_weight_decay", "transformer_weight_decay",
        "batch_windows", "evaluation_windows", "max_epochs", "patience", "gradient_clip",
    },
    "density": {
        "condition_dim", "blocks", "hidden_dim", "scale_clamp", "learning_rate",
        "weight_decay", "batch_size", "max_epochs", "patience", "gradient_clip",
    },
}


def resolve_seed(metadata, requested=None):
    seed = int(metadata["seed"])
    if requested is not None and int(requested) != seed:
        raise ValueError(
            f"--seed must match the processed data seed ({seed}). "
            "Run preprocess.py with the new seed to create a new partition."
        )
    return seed


def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a YAML mapping.")
    required = set(FIELDS) | {"dataset", "input_dim", "device"}
    missing, unknown = required - set(config), set(config) - required
    if missing or unknown:
        raise ValueError(f"Configuration fields: missing={sorted(missing)}, unknown={sorted(unknown)}")
    for name, fields in FIELDS.items():
        value = config[name]
        if not isinstance(value, dict):
            raise ValueError(f"Invalid configuration section: {name}")
        missing, unknown = fields - set(value), set(value) - fields
        if missing or unknown:
            raise ValueError(f"{name} fields: missing={sorted(missing)}, unknown={sorted(unknown)}")
    config["input_dim"] = int(config["input_dim"])
    model = config["model"]
    if model["hidden_dim"] % model["heads"]:
        raise ValueError("Transformer hidden_dim must be divisible by heads.")
    if model["alpha"] <= 0 or int(model["effective_count"]) != model["effective_count"] or model["effective_count"] <= 0:
        raise ValueError("alpha and effective_count must be positive; effective_count must be integral.")
    for section, fields in {
        "data": ("chunk_rows",),
        "model": ("edge_dim", "hidden_dim", "heads", "layers", "feedforward_dim", "window_size"),
        "training": ("batch_windows", "evaluation_windows", "max_epochs", "patience"),
        "density": ("condition_dim", "blocks", "hidden_dim", "batch_size", "max_epochs", "patience"),
    }.items():
        for name in fields:
            value = config[section][name]
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{section}.{name} must be a positive integer.")
    return config
