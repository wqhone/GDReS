import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys


DATASETS = {
    "nb15_v2": "NF-UNSW-NB15-v2",
    "nb15_v3": "NF-UNSW-NB15-v3",
    "ids2018_v2": "NF-CSE-CIC-IDS2018-v2",
    "ids2018_v3": "NF-CSE-CIC-IDS2018-v3",
}
SEEDS = (24, 25, 26, 27, 28)
METRICS = {
    "acc": "ACC",
    "pr_auc": "PR-AUC",
    "macro_f1": "Macro-F1",
    "roc_auc": "ROC-AUC",
    "precision": "Precision",
    "recall": "Recall",
    "fpr": "FPR (%)",
}


def read_run(root, dataset, seed):
    path = root / f"{dataset}_seed{seed}" / "metrics.json"
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error

    if not isinstance(run, dict):
        raise ValueError(f"{path}: expected a JSON object")
    if run.get("dataset") != DATASETS[dataset]:
        raise ValueError(f"{path}: expected dataset {DATASETS[dataset]}, got {run.get('dataset')!r}")
    if type(run.get("seed")) is not int or run["seed"] != seed:
        raise ValueError(f"{path}: expected seed {seed}, got {run.get('seed')!r}")
    test = run.get("test")
    if not isinstance(test, dict):
        raise ValueError(f"{path}: missing or invalid test object")
    for key in METRICS:
        if key not in test:
            raise ValueError(f"{path}: missing test.{key}")
        value = test[key]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{path}: test.{key} must be a number in [0, 1], got {value!r}")
    return test


def summarize(root, dataset):
    runs = [read_run(root, dataset, seed) for seed in SEEDS]
    row = [DATASETS[dataset]]
    for key in METRICS:
        values = [run[key] for run in runs]
        scale, digits = (100, 3) if key == "fpr" else (1, 4)
        row.append(f"{mean(values) * scale:.{digits}f}±{stdev(values) * scale:.{digits}f}")
    return row


def main():
    parser = argparse.ArgumentParser(description="Summarize five GDReS runs per dataset as CSV.")
    parser.add_argument("--results", type=Path, required=True, help="Root directory of training runs")
    parser.add_argument("--dataset", choices=DATASETS, help="Dataset identifier (default: all four)")
    args = parser.parse_args()
    datasets = [args.dataset] if args.dataset else DATASETS
    try:
        rows = [summarize(args.results, dataset) for dataset in datasets]
    except ValueError as error:
        parser.exit(1, f"Error: {error}\n")

    sys.stdout.reconfigure(encoding="utf-8", newline="")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Dataset", *METRICS.values()])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
