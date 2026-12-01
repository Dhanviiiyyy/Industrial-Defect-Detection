# Visual Quality Control: Benchmarking Vision Foundation Models for Low-Latency Industrial Defect Detection

A modular computer vision benchmarking framework for evaluating the trade-offs between traditional CNNs and Vision Foundation Models (VFMs) under industrial deployment constraints.

The project targets visual inspection settings (e.g. semiconductor and electronics manufacturing), emphasizing:

- Few-shot and supervised defect classification
- Parameter-efficient fine-tuning through a custom LoRA implementation
- Inference latency and memory profiling
- Industrial anomaly detection on the MVTec AD benchmark

---

## Overview

This benchmark compares conventional convolutional architectures against Vision Transformers with and without manually implemented Low-Rank Adaptation (LoRA). Beyond predictive performance, the framework measures deployment-oriented metrics such as latency, memory usage, model size, and parameter efficiency.

The repository is designed as a modular experimentation framework, allowing rapid evaluation of different backbones, adaptation methods, and visualization techniques.

---

## Features

- **Manual LoRA** on the query and value projections of each attention block (fused `qkv` in DINOv2), written from scratch without PEFT libraries. Adapters are zero-initialised, so training starts from the exact frozen model.
- **End-to-end LoRA fine-tuning** of the adapters plus a linear head, with class-balanced loss and early stopping on validation AUROC. Only parameters named `lora_*` and the head are trained.
- **Leak-free evaluation protocol**: seeded train / validation / test split stratified by defect type (see below). Test images are used only for the final numbers.
- **Few-shot ablation**: linear probes trained on N labelled images per class.
- **Layer-selection ablation**: final CLS token vs. concatenated CLS tokens of the last two blocks.
- **Deployment profiling**: per-image latency at batch sizes 1 and 16, peak VRAM, model size and trainable-parameter counts.
- **Visualisation**: PCA / t-SNE embedding projections and patch-level anomaly heatmaps.
- **Synthetic defect generator** so the whole pipeline runs without downloading data.

---

## Evaluation Protocol

MVTec AD provides only defect-free images in `train/`; defective images appear only in `test/`. A supervised classifier therefore cannot be trained on `train/` alone. For the chosen category this benchmark:

1. pools `train/good` with every `test/<type>` folder;
2. splits the pool **per defect type** (seeded) into 60% train / 40% test, then holds out 20% of the train part as validation;
3. trains linear probes and LoRA adapters on the train split, early-stops on validation AUROC, and reports metrics **once** on the test split.

Because defects are rare, results report **balanced accuracy** and **AUROC** alongside plain accuracy. Note that this is a supervised setting (some labelled defects are available for training), which is different from the standard unsupervised MVTec AD protocol used by methods such as PatchCore.

---

## Benchmark Results

MVTec AD **grid** category, seed 42, single run. Held-out test split: 136 images (114 normal / 22 defective); train 167, validation 39. Latency measured on an NVIDIA T4 (fp32).

| Model | Adaptation | Accuracy | Balanced Acc. | F1 (macro) | AUROC | Latency@16 (ms/img) | Trainable / Total Params |
|---|---|---|---|---|---|---|---|
| ResNet-50 | frozen + linear probe | 0.794 | 0.767 | 0.701 | 0.835 | 2.68 | 4,098 / 23.5M |
| DINOv2 ViT-S/14 | frozen + linear probe | 0.993 | 0.977 | 0.986 | 0.997 | 4.37 | 770 / 22.1M |
| DINOv2 ViT-S/14 | LoRA r=8, α=16 (fine-tuned) | 0.993 | 0.996 | 0.987 | 1.000 | 4.54 | 148,226 / 22.2M (0.67%) |

Few-shot linear probes (N labelled images per class, frozen features), test AUROC:

| Model | N = 5 | N = 20 |
|---|---|---|
| ResNet-50 | 0.399 | 0.798 |
| DINOv2 ViT-S/14 | 0.873 | 0.999 |

### Findings

- **Self-supervised ViT features transfer far better than ImageNet CNN features.** A linear probe on frozen DINOv2 reaches 0.997 AUROC versus 0.835 for ResNet-50, and DINOv2 with only 20 labelled images per class (0.999) beats ResNet-50 trained on the full split.
- **LoRA fine-tuning works but has little headroom on this category.** Training 0.67% of the parameters reached 1.000 AUROC and 0.996 balanced accuracy, but frozen and LoRA models each misclassify a single test image, so the difference is not meaningful on grid. Harder categories are needed to measure LoRA's benefit.
- **Cost of adaptation:** unmerged LoRA adapters add about 4% inference latency at batch size 16; ResNet-50 remains about 1.6× faster per image.
- Single split and seed; with 22 defective test images, one image changes balanced accuracy by about 2 points. Batch-size-1 latencies were too noisy on Colab to report.

---

## Repository Structure

```text
├── config/
│   └── baseline_config.yaml      # Experiment configuration
├── src/
│   ├── data_loader.py            # MVTec loader, synthetic generator, stratified splits
│   ├── splits.py                 # Seeded stratified train / val / test indices
│   ├── models.py                 # Backbones + manual LoRA injection
│   ├── engine.py                 # Linear probes, ablations, LoRA fine-tuning
│   ├── metrics.py                # Metrics, latency and hardware profiling
│   └── visualizer.py             # PCA / t-SNE projections, anomaly heatmaps
├── tests/                        # Split and LoRA unit tests
└── main.py                       # End-to-end benchmark runner
```

---

## Installation

```bash
pip install -r requirements.txt
```

## Running

Run the unit tests:

```bash
python -m pytest -q tests
```

Smoke test on synthetic data (no download needed; useful before a long run):

```bash
python main.py --models dinov2_vits14
```

### MVTec AD

Download MVTec AD (https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract it so that `./data/mvtec-ad/grid/train/good` exists, or change `data.root_dir` / `data.category` in `config/baseline_config.yaml`. Then run:

```bash
python main.py --models resnet50 dinov2_vits14
```

The leaderboard is printed and saved to `runs/leaderboard.md`, with plots and `benchmark.log` alongside it. A GPU is recommended for LoRA fine-tuning.

### Known limitation

`vit_b_16` (torchvision) packs Q/K/V into `nn.MultiheadAttention.in_proj_weight`, which LoRA injection does not support. It is benchmarked as a frozen backbone only, and a warning is logged.
