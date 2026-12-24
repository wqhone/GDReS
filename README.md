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

After preprocessing, the generated `metadata.json` records the dataset name, random seed, input features, and partition sizes. The partition sizes can be checked against Table 3 of the paper.

The raw flow counts are from Table 2. Only benign flows are retained in the training partition. The validation and test partitions retain both benign and attack flows.

| Dataset | Raw flows | Benign training flows | Validation flows | Test flows |
| --- | ---: | ---: | ---: | ---: |
| NF-UNSW-NB15-v2 | 2,390,275 | 1,836,178 | 239,027 | 239,028 |
| NF-UNSW-NB15-v3 | 2,365,424 | 1,790,185 | 236,543 | 236,542 |
| NF-CSE-CIC-IDS2018-v2 | 18,893,708 | 13,308,454 | 1,889,372 | 1,889,369 |
| NF-CSE-CIC-IDS2018-v3 | 20,115,529 | 14,011,701 | 2,011,553 | 2,011,553 |

Training inherits the preprocessing seed.

```bash
python train.py \
  --config configs/nb15_v2.yaml \
  --data processed/nb15_v2_seed24 \
  --output results/nb15_v2_seed24
```

Training automatically evaluates the final model and saves the test metrics in `metrics.json`. The following command independently re-evaluates a saved checkpoint. Use the corresponding preprocessed data.

```bash
python evaluate.py \
  --checkpoint results/nb15_v2_seed24/model.pt \
  --data processed/nb15_v2_seed24 \
  --output results/nb15_v2_seed24/test_metrics.json
```

## Reproducing the main results

The main experiments cover four NetFlow datasets, each evaluated with five fixed random seeds (24, 25, 26, 27, and 28). Run preprocessing and training separately for each dataset–seed combination using the corresponding YAML configuration.

Each training run produces a model checkpoint (`model.pt`) and a test result file (`metrics.json`). The GDReS results in Tables 6–9 are obtained by computing the mean and sample standard deviation of each test metric across the five runs.

PR-AUC denotes non-interpolated average precision computed using scikit-learn’s `average_precision_score`. FPR is converted to a percentage for reporting.

Use the YAML filename without its extension as the dataset identifier. Save each run under `results/<dataset>_seed<seed>/`, for example, `results/nb15_v2_seed24/`.

Summarize one dataset:

```bash
python summarize_results.py --results results --dataset nb15_v2
```

Summarize all four datasets:

```bash
python summarize_results.py --results results
```

Export the summary as CSV:

```bash
python summarize_results.py --results results > gdres_summary.csv
```

## Citation

If you use this code, please cite the accompanying paper.

Hongpo Zhang, Qiaohan Wu, and Feifei Hou. **Self-supervised network intrusion detection via graph-based flow representation and statistical modeling of reconstruction residuals**.

## License

This project is released under the [Apache License 2.0](LICENSE).

For questions or bug reports, please open a [GitHub issue](https://github.com/wqhone/GDReS/issues).
