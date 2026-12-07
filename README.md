# CAPE (Contrastive Acquisition-Plan Embeddings)

This repository contains the official code for the NeurIPS 2026 paper [Contrastive Nonmyopic Objective Cost-Tradeoff Acquisition for Longitudinal Data](https://arxiv.org/abs/2507.12412).

![Offline, CAPE embeds partial histories and caches acquisition plans. At deployment, it retrieves the nearest centroid’s plan, observes the next measurements, and reassesses.](figures/method.png)

CAPE is a partitioning acquisition policy for longitudinal active feature acquisition. It defines NOCT, an oracle-based objective that scores a plan for acquiring features at future timepoints by combining expected predictive loss with acquisition cost. Using NOCT, CAPE learns a contrastive embedding that groups masked partial observations by the expected utility of future acquisitions. Offline, CAPE partitions the embedded training states at each timepoint, scores candidate plans within each partition using a plug-in estimate of NOCT, and caches the lowest-scoring plan. At inference, CAPE retrieves a plan by nearest-centroid lookup, takes the earliest scheduled measurements, and replans using their observed values.

## Repository Structure

```text
cape/            Data generation, training, acquisition policies, and plotting
configs/         Dataset settings, acquisition costs, and experiment seeds
checkpoints/     Local model checkpoints
figures/         Method overview from the poster and Figure 6 from the paper
tests/           Tests for data preparation, training, and acquisition behavior
DATA.md          Local data preparation commands
quickstart.sh    Short synthetic training and evaluation run
requirements.txt Pinned Python dependencies
```

## Quickstart

With Python 3.10, install the dependencies and run the five-seed synthetic smoke test.

```bash
git clone https://github.com/dzungdinhh/CAPE.git
cd CAPE
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash quickstart.sh
```

## Synthetic data and training

Generate 8,000 length-10 sequences with digits sampled uniformly from {0, 1, 2}. Each countdown starts uniformly at 1 or 2 and ends at 0. The label accumulates digits at counter zeros. The split is 70% training, 15% validation, and 15% test. Each split contains the raw integer features (`x_raw`), training-standardized inputs (`x`), and labels (`y`).

```bash
python -m cape.synthetic
python -m cape.curve
```

Each of the five run seeds (0–4) trains its own masked predictor. Within a seed, all α values use that predictor, with a separate embedding and plan cache for each α. It reports mean accuracy and realized acquisition cost with standard errors across the five seeds.

## Data preparation and configuration

For clinical data, use the prepared training, validation, and test splits, or create them locally from authorized harmonized inputs with `python -m cape.prepare`. [Preparation commands](DATA.md)

When adapting an experiment, update the dataset JSON in `configs/` so the class count and acquisition costs match your data. List costs in feature order. Set the cost weights (α) in the dataset JSON and the five clinical run seeds in `configs/clinical_runs.csv`. Lower α generally leads CAPE to acquire more features, while higher α leads it to acquire fewer. CAPE searches for the initial measurements for each α and seed.

## Clinical experiments

Contact the corresponding author for access to the clinical data. Each command pretrains one predictor per seed, runs all configured α values with that seed’s predictor, and reports mean AUROC and realized acquisition cost with their standard errors.

```bash
python -m cape.clinical adni
python -m cape.clinical womac --data data/oai
python -m cape.clinical klg --data data/oai
python -m cape.clinical iliadd
```

## Results

![Figure 6. Accuracy on Synthetic and AUROC on ADNI, WOMAC, KLG, and ILIADD versus average realized acquisition cost.](figures/figure6.png)

Across the five datasets, CAPE generally predicts more accurately than competing methods at similar or lower acquisition cost.

## Citation

```bibtex
@inproceedings{dinh2026cape,
  title = {Contrastive Nonmyopic Objective Cost-Tradeoff Acquisition for Longitudinal Data},
  author = {Dinh, Dzung and Chen, Boqi and Qu, Yunni and Niethammer, Marc and Oliva, Junier},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026},
  url = {https://arxiv.org/abs/2507.12412}
}
```
