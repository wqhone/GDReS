# GDReS

Implementation of **Self-supervised network intrusion detection via graph-based flow representation and statistical modeling of reconstruction residuals**.

GDReS learns normal communication patterns through direction-aware endpoint aggregation
and causal reconstruction, and detects anomalies by statistically modeling reconstruction residuals.

## Installation

The experiments used Ubuntu 22.04, Python 3.12 and PyTorch 2.3.1 with CUDA 11.8.
Install PyTorch for your environment, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Datasets

Download the CSV files from the [NetFlow dataset provider](https://staff.itee.uq.edu.au/marius/NIDS_datasets/).
Each dataset has a complete configuration file:

| Dataset | Configuration |
|---|---|
| NF-UNSW-NB15-v2 | [nb15_v2.yaml](configs/nb15_v2.yaml) |
| NF-UNSW-NB15-v3 | [nb15_v3.yaml](configs/nb15_v3.yaml) |
| NF-CSE-CIC-IDS2018-v2 | [ids2018_v2.yaml](configs/ids2018_v2.yaml) |
| NF-CSE-CIC-IDS2018-v3 | [ids2018_v3.yaml](configs/ids2018_v3.yaml) |

The experiments use the full datasets with class-stratified 80/10/10 partitions.
Training uses normal flows only.

## Usage

For example, prepare NF-UNSW-NB15-v2:

```bash
python preprocess.py \
  --config configs/nb15_v2.yaml \
  --csv /path/to/NF-UNSW-NB15-v2.csv \
  --seed 24 \
  --output processed/nb15_v2_seed24
```

Run the complete training and evaluation procedure:

```bash
python train.py \
  --config configs/nb15_v2.yaml \
  --data processed/nb15_v2_seed24 \
  --output results/nb15_v2_seed24
```

The same seed controls partitioning and model initialization. Training automatically
uses the seed of the prepared data. For other datasets, use the corresponding configuration
and replace the data paths. Hyperparameters can be changed in the YAML file.

To evaluate a trained model:

```bash
python evaluate.py \
  --checkpoint results/nb15_v2_seed24/model.pt \
  --data processed/nb15_v2_seed24 \
  --output results/nb15_v2_seed24/test_metrics.json
```

## Citation

If you use this code, please cite the accompanying paper:

Hongpo Zhang, Qiaohan Wu, and Feifei Hou. **Self-supervised network intrusion detection via graph-based flow representation and statistical modeling of reconstruction residuals**.

## License

This project is released under the [Apache License 2.0](LICENSE).

For questions or bug reports, please open a [GitHub issue](https://github.com/wqhone/GDReS/issues).
