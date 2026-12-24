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

Download the full CSV files from the [University of Queensland](https://staff.itee.uq.edu.au/marius/NIDS_datasets/).
Keep the original row order and use the configuration linked below for both preprocessing and training.

| Dataset | Configuration | Dimensions | Dropout | Learning rate | Transformer weight decay |
|---|---|---|---|---:|---:|
| NF-UNSW-NB15-v2 | [nb15_v2.yaml](configs/nb15_v2.yaml) | 41 → 72 → 48 | 0.75 / 0.00 | 1.1e-5 | 0.04573 |
| NF-UNSW-NB15-v3 | [nb15_v3.yaml](configs/nb15_v3.yaml) | 49 → 96 → 48 | 0.60 / 0.00 | 1e-4 | 0.04 |
| NF-CSE-CIC-IDS2018-v2 | [ids2018_v2.yaml](configs/ids2018_v2.yaml) | 41 → 64 → 32 | 0.50 / 0.20 | 7.424e-5 | 0.01126 |
| NF-CSE-CIC-IDS2018-v3 | [ids2018_v3.yaml](configs/ids2018_v3.yaml) | 49 → 64 → 32 | 0.50 / 0.20 | 1e-4 | 0.04 |

Dimensions follow the order input features → DEAE output → Transformer hidden state.
Dropout rates are listed for DEAE and the Transformer, respectively. Both use the
same learning rate. The YAML files give the full-precision settings.

All four datasets use α = 8, K<sub>eff</sub> = 64, DEAE weight decay of 0.6,
and 16 windows of 512 flows per reconstruction training batch.

## Usage

The main experiments use five seeds per dataset **(24, 25, 26, 27, 28)**.
Each seed controls both the class-stratified 80/10/10 split and model initialization.
Training uses only normal flows. Within each partition, v2 uses a fixed seeded order
and v3 uses flow start times.

Prepare NF-UNSW-NB15-v2 with seed 24.

```bash
python preprocess.py \
  --config configs/nb15_v2.yaml \
  --csv /path/to/NF-UNSW-NB15-v2.csv \
  --seed 24 \
  --output processed/nb15_v2_seed24
```

Train the model and evaluate it on the test set. Training inherits the preprocessing seed.

```bash
python train.py \
  --config configs/nb15_v2.yaml \
  --data processed/nb15_v2_seed24 \
  --output results/nb15_v2_seed24
```

Repeat these two commands for each dataset and seed, choosing a separate
processed data directory and result directory for each run.

To evaluate a saved model again, use the corresponding processed data.

```bash
python evaluate.py \
  --checkpoint results/nb15_v2_seed24/model.pt \
  --data processed/nb15_v2_seed24 \
  --output results/nb15_v2_seed24/test_metrics.json
```

For the GDReS rows in Tables 6–9, report the mean and sample standard deviation
of each test metric across the five seeds, using one `metrics.json` per run.
PR-AUC denotes non-interpolated average precision (`average_precision_score`).
Express FPR as a percentage.

## Citation

If you use this code, please cite the accompanying paper.

Hongpo Zhang, Qiaohan Wu, and Feifei Hou. **Self-supervised network intrusion detection via graph-based flow representation and statistical modeling of reconstruction residuals**.

## License

This project is released under the [Apache License 2.0](LICENSE).

For questions or bug reports, please open a [GitHub issue](https://github.com/wqhone/GDReS/issues).
