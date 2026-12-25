# GDReS

Implementation of **Self-supervised network intrusion detection via graph-based flow representation and statistical modeling of reconstruction residuals**.

GDReS learns normal communication patterns through direction-aware endpoint aggregation
and causal reconstruction, and detects anomalies by statistically modeling reconstruction residuals.

## Installation

The experiments used Ubuntu 22.04.5 LTS, Python 3.12.8, PyTorch 2.3.1 with
CUDA 11.8, and cuDNN 8.7 on an NVIDIA GeForce RTX 2080 Ti (11 GB).
Run the following commands from the repository root to set up the reference environment.

```bash
conda create -n gdres python=3.12.8 pip -y
conda activate gdres
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt numpy==1.26.4 pandas==2.2.2 scipy==1.14.1 \
  scikit-learn==1.6.0 PyYAML==6.0.2 numba==0.60.0 tqdm==4.67.1
```

## Datasets and configurations

Download the full CSV files from the [University of Queensland](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) and keep the original row order. Use the same YAML configuration for preprocessing and training.

- NF-UNSW-NB15 — [v2](configs/nb15_v2.yaml) · [v3](configs/nb15_v3.yaml)
- NF-CSE-CIC-IDS2018 — [v2](configs/ids2018_v2.yaml) · [v3](configs/ids2018_v3.yaml)

## Usage

The random seed controls both the class-stratified 80/10/10 split and model initialization.
Within each partition, v2 uses a fixed seeded order and v3 uses flow start times.

Prepare NF-UNSW-NB15-v2 with seed 24.

```bash
python preprocess.py \
  --config configs/nb15_v2.yaml \
  --csv /path/to/NF-UNSW-NB15-v2.csv \
  --seed 24 \
  --output processed/nb15_v2_seed24
```

Training uses only benign flows. Validation and test sets contain both benign and attack flows. Check the partition sizes in the `rows` field of `metadata.json` against Table 3 of the paper.

Training inherits the preprocessing seed.

```bash
python train.py \
  --config configs/nb15_v2.yaml \
  --data processed/nb15_v2_seed24 \
  --output results/nb15_v2_seed24
```

Training saves `model.pt` and the test results in `metrics.json`. To re-evaluate a saved checkpoint, use the same preprocessed data.

```bash
python evaluate.py \
  --checkpoint results/nb15_v2_seed24/model.pt \
  --data processed/nb15_v2_seed24 \
  --output results/nb15_v2_seed24/test_metrics.json
```

## Reproducing the main results

For each of the four datasets, repeat preprocessing and training with seeds 24, 25, 26, 27, and 28. Use separate directories for each run, following the example above. Save training outputs in `results/<dataset>_seed<seed>/`, where `<dataset>` is the YAML filename without its extension.

To reproduce the GDReS entries in Tables 6–9, the script reads the five `metrics.json` files per dataset and reports the mean and sample standard deviation of each test metric. PR-AUC is non-interpolated average precision computed with scikit-learn's `average_precision_score`. FPR is reported as a percentage.

After completing all five runs for one dataset, summarize its results as CSV. Omit `--dataset nb15_v2` to summarize all four datasets after all 20 runs are complete.

```bash
python summarize_results.py --results results --dataset nb15_v2
```

## Citation

If you use this code, please cite the accompanying paper.

Hongpo Zhang, Qiaohan Wu, and Feifei Hou. **Self-supervised network intrusion detection via graph-based flow representation and statistical modeling of reconstruction residuals**.

## License

This project is released under the [Apache License 2.0](LICENSE).

For questions or bug reports, please open a [GitHub issue](https://github.com/wqhone/GDReS/issues).
