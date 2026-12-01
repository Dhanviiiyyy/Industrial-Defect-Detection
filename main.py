"""
main.py
================================================================================
System orchestration pipeline for the Industrial Defect Detection Benchmark.

Parses config/baseline_config.yaml, builds seeded stratified train / val /
test splits (real MVTec-AD or the automatic synthetic fallback), and for each
backbone:
  1. trains a linear probe on frozen features (the "frozen" row),
  2. runs few-shot and layer-selection ablations on those frozen features,
  3. for transformers with LoRA adapters, fine-tunes the adapters and a head
     end to end with early stopping on validation AUROC (the "LoRA" row),
  4. profiles latency, VRAM and parameter footprint.
Prints and saves a Markdown leaderboard. Test-split images are used only for
the final metrics.

Usage:
    python main.py --config config/baseline_config.yaml [--models dinov2_vits14 resnet50]
================================================================================
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml

# Ensure correct repository tracking imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import build_dataloaders
from src.engine import (
    DualLayerFeatureExtractionEngine,
    finetune_lora,
    run_baseline,
    run_few_shot_ablation,
    run_layer_selection_ablation,
)
from src.metrics import HardwareProfiler, LatencyProfiler
from src.models import build_model, count_lora_parameters
from src.visualizer import AnomalyHeatmapVisualizer, EmbeddingProjector, PatchFeatureExtractor


# Logging setup
def setup_logging(cfg: Dict) -> logging.Logger:
    log_cfg = cfg["logging"]
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    handlers: List[logging.Handler] = []

    if log_cfg.get("console", True):
        handlers.append(logging.StreamHandler(sys.stdout))

    out_dir = cfg["experiment"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, log_cfg.get("log_file", "benchmark.log"))
    handlers.append(logging.FileHandler(log_path))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("defect_bench.main")


def resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_cfg)


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# Layer-name resolution for hook-based dual-layer extraction (per model)
TRANSFORMER_LAYER_HOOKS = {
    "vit_b_16": {
        "penultimate": "encoder.layers.encoder_layer_10",
        "final": "encoder.layers.encoder_layer_11",
    },
    "dinov2_vits14": {
        "penultimate": "blocks.10",
        "final": "blocks.11",
    },
}


@dataclass
class LeaderboardRow:
    model_name: str
    adaptation: str
    accuracy: float
    balanced_accuracy: float
    f1_macro: float
    auroc: Optional[float]
    latency_bs1_ms: float
    latency_bs16_ms: float
    peak_vram_mb: Optional[float]
    model_size_mb: float
    trainable_params: int
    total_params: int


def format_markdown_leaderboard(rows: List[LeaderboardRow]) -> str:
    header = (
        "| Model | Adaptation | Accuracy | Balanced Acc. | F1 (macro) | AUROC | "
        "Latency@1 (ms/img) | Latency@16 (ms/img) | Peak VRAM (MB) | Size (MB) | "
        "Trainable / Total Params |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        auroc_str = f"{r.auroc:.4f}" if r.auroc is not None else "N/A"
        vram_str = f"{r.peak_vram_mb:.1f}" if r.peak_vram_mb is not None else "N/A (CPU)"
        lines.append(
            f"| {r.model_name} | {r.adaptation} | {r.accuracy:.4f} | {r.balanced_accuracy:.4f} | "
            f"{r.f1_macro:.4f} | {auroc_str} | {r.latency_bs1_ms:.3f} | {r.latency_bs16_ms:.3f} | "
            f"{vram_str} | {r.model_size_mb:.2f} | {r.trainable_params:,} / {r.total_params:,} |"
        )
    return header + "\n".join(lines)


def make_row(model_name, adaptation, metrics, latency, hw_profile, trainable, total) -> LeaderboardRow:
    return LeaderboardRow(
        model_name=model_name,
        adaptation=adaptation,
        accuracy=metrics.accuracy,
        balanced_accuracy=metrics.balanced_accuracy,
        f1_macro=metrics.f1_macro,
        auroc=metrics.auroc,
        latency_bs1_ms=latency[1].ms_per_image if 1 in latency else float("nan"),
        latency_bs16_ms=latency[16].ms_per_image if 16 in latency else float("nan"),
        peak_vram_mb=hw_profile.peak_vram_mb,
        model_size_mb=total * 4 / (1024 ** 2),
        trainable_params=trainable,
        total_params=total,
    )


def generate_heatmap(model_name, backbone, splits, train_feats, image_size, output_dir, device, logger) -> None:
    """Patch-level anomaly heatmap for the first anomalous test image (transformers only)."""
    hooks = TRANSFORMER_LAYER_HOOKS.get(model_name)
    if not hooks:
        logger.warning("No transformer layer hooks defined for model variant: %s", model_name)
        return
    raw_dataset = splits.test_loader.dataset
    anom_idx = next((i for i in range(len(raw_dataset)) if raw_dataset[i][1] > 0), 0)
    img_tensor, _ = raw_dataset[anom_idx]

    hook_extractor = PatchFeatureExtractor(backbone, hooks["final"])
    with torch.no_grad():
        _ = backbone(img_tensor.unsqueeze(0).to(device))
    features_raw = hook_extractor.get_features()
    hook_extractor.remove()
    if features_raw is None:
        logger.warning("Hook returned empty features for heatmap generation.")
        return

    if features_raw.dim() == 3:  # drop CLS token
        features_raw = features_raw[:, 1:, :]
    B, N, D = features_raw.shape
    grid_side = int(N ** 0.5)
    spatial_patches = features_raw.reshape(B, grid_side, grid_side, D).permute(0, 3, 1, 2).squeeze(0)

    # Memory bank of NORMAL images from the train split only (never test images).
    normal_vectors = train_feats.embeddings[train_feats.labels == 0]
    heatmap_viz = AnomalyHeatmapVisualizer()
    heatmap_viz.feature_bank = torch.nn.functional.normalize(normal_vectors, dim=-1).to(device)
    heatmap_map = heatmap_viz.compute_heatmap(spatial_patches.to(device), output_size=(image_size, image_size))

    rgb = img_tensor.permute(1, 2, 0).cpu().numpy()
    rgb = ((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8) * 255).astype(np.uint8)
    heatmap_viz.overlay_heatmap(
        rgb, heatmap_map, alpha=0.4, save_path=os.path.join(output_dir, f"{model_name}_defect_heatmap.png")
    )


# Per-model benchmark run
def benchmark_model(
    model_name: str,
    cfg: Dict,
    device: torch.device,
    logger: logging.Logger,
) -> List[LeaderboardRow]:
    model_cfg = cfg["models"][model_name]
    adaptation_cfg = cfg["adaptation"]
    profiling_cfg = cfg["profiling"]
    training_cfg = cfg["training"]
    image_size = cfg["data"]["image_size"]
    output_dir = cfg["experiment"]["output_dir"]
    input_shape = (3, image_size, image_size)

    logger.info("=" * 88)
    logger.info("Benchmarking model: %s", model_name)
    logger.info("=" * 88)

    backbone, feature_dim, model_type = build_model(model_name, model_cfg, adaptation_cfg, pretrained=True)
    backbone = backbone.to(device)

    lora_params = count_lora_parameters(backbone) if model_type == "transformer" else 0
    base_params = sum(p.numel() for n, p in backbone.named_parameters() if "lora_" not in n)
    head_params = feature_dim * 2 + 2

    splits = build_dataloaders(cfg)
    if splits.used_synthetic:
        logger.info("Using SyntheticIndustrialDataset fallback for '%s' benchmark.", model_name)

    # ---- 1. Frozen-backbone linear probe ----
    # LoRA B matrices are zero-initialised, so before fine-tuning the adapted
    # backbone computes exactly the frozen backbone's features.
    frozen_metrics, train_feats, test_feats = run_baseline(
        backbone, model_type, splits.train_loader, splits.test_loader, device,
        epochs=training_cfg["linear_probe_epochs"], lr=training_cfg["learning_rate"],
    )
    logger.info(
        "Frozen probe: acc=%.4f bal_acc=%.4f auroc=%s", frozen_metrics.accuracy,
        frozen_metrics.balanced_accuracy,
        f"{frozen_metrics.auroc:.4f}" if frozen_metrics.auroc is not None else "N/A",
    )

    # ---- Visualisations (frozen features) ----
    proj_method = cfg["evaluation"]["visualize"].get("embedding_projection")
    if proj_method:
        projector = EmbeddingProjector(method=proj_method, random_state=cfg["experiment"]["seed"])
        projector.plot(
            embeddings=test_feats.embeddings.numpy(),
            labels=test_feats.labels.numpy(),
            title=f"{model_name} Latent Embedding Space (frozen)",
            save_path=os.path.join(output_dir, f"{model_name}_latent_projection.png"),
        )
    if cfg["evaluation"]["visualize"].get("heatmap") and model_type == "transformer":
        try:
            generate_heatmap(model_name, backbone, splits, train_feats, image_size, output_dir, device, logger)
        except Exception:
            logger.exception("Spatial heatmap visualization failed for %s", model_name)

    # ---- 2. Few-shot ablation (frozen features, N labelled images per class) ----
    few_shot_results = run_few_shot_ablation(
        train_feats, test_feats, training_cfg["few_shot_shots"], device,
        epochs=training_cfg["linear_probe_epochs"], lr=training_cfg["learning_rate"],
        seed=cfg["experiment"]["seed"],
    )
    for shots, m in few_shot_results.items():
        logger.info("  [few-shot N=%d] bal_acc=%.4f f1_macro=%.4f auroc=%s", shots, m.balanced_accuracy,
                    m.f1_macro, f"{m.auroc:.4f}" if m.auroc is not None else "N/A")

    # ---- Layer-selection ablation (transformers only, frozen) ----
    if model_type == "transformer" and model_name in TRANSFORMER_LAYER_HOOKS:
        hooks = TRANSFORMER_LAYER_HOOKS[model_name]
        try:
            dual_engine = DualLayerFeatureExtractionEngine(
                backbone, device, hooks["penultimate"], hooks["final"]
            )
            layer_results = run_layer_selection_ablation(
                dual_engine, splits.train_loader, splits.test_loader, device,
                epochs=training_cfg["linear_probe_epochs"], lr=training_cfg["learning_rate"],
            )
            dual_engine.close()
            for mode, m in layer_results.items():
                logger.info("  [layer-select %s] bal_acc=%.4f f1_macro=%.4f", mode, m.balanced_accuracy, m.f1_macro)
        except Exception as exc:
            logger.warning("  Layer-selection ablation skipped for %s: %s", model_name, exc)

    # ---- Profiling helpers ----
    latency_profiler = LatencyProfiler(
        device, warmup_iters=profiling_cfg["warmup_iters"], measured_iters=profiling_cfg["measured_iters"]
    )
    hw_profiler = HardwareProfiler(device)

    frozen_latency = latency_profiler.profile(backbone, input_shape, profiling_cfg["batch_sizes"])
    frozen_hw = hw_profiler.profile(backbone, input_shape, batch_size=16)
    rows = [
        make_row(model_name, "frozen + linear probe", frozen_metrics, frozen_latency, frozen_hw,
                 trainable=head_params, total=base_params + head_params)
    ]

    # ---- 3. LoRA fine-tuning (transformers with injected adapters) ----
    if lora_params > 0:
        result = finetune_lora(
            backbone, feature_dim,
            splits.train_loader, splits.val_loader, splits.test_loader, splits.train_labels, device,
            epochs=training_cfg["epochs"],
            head_lr=training_cfg["learning_rate"],
            lora_lr=training_cfg["lora_learning_rate"],
            weight_decay=training_cfg["weight_decay"],
            patience=training_cfg["early_stopping_patience"],
            seed=cfg["experiment"]["seed"],
        )
        logger.info(
            "LoRA fine-tune: best epoch %d (val AUROC %.4f) -> test acc=%.4f bal_acc=%.4f auroc=%s",
            result.best_epoch, result.best_val_score, result.metrics.accuracy, result.metrics.balanced_accuracy,
            f"{result.metrics.auroc:.4f}" if result.metrics.auroc is not None else "N/A",
        )
        lora_latency = latency_profiler.profile(backbone, input_shape, profiling_cfg["batch_sizes"])
        lora_hw = hw_profiler.profile(backbone, input_shape, batch_size=16)
        label = f"LoRA r={adaptation_cfg['lora_rank']}, a={adaptation_cfg['lora_alpha']} (fine-tuned)"
        rows.append(
            make_row(model_name, label, result.metrics, lora_latency, lora_hw,
                     trainable=result.trainable_params, total=base_params + lora_params + head_params)
        )

    return rows


# Entry point
def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial Defect Detection Benchmark Suite")
    parser.add_argument("--config", type=str, default="config/baseline_config.yaml")
    parser.add_argument(
        "--models", type=str, nargs="+", default=None,
        help="Subset of model names to benchmark (default: all in config).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logging(cfg)

    torch.manual_seed(cfg["experiment"]["seed"])
    device = resolve_device(cfg["experiment"]["device"])
    logger.info("Resolved device: %s", device)

    model_names = args.models or list(cfg["models"].keys())
    rows: List[LeaderboardRow] = []

    for model_name in model_names:
        try:
            rows.extend(benchmark_model(model_name, cfg, device, logger))
        except Exception as exc:
            logger.exception("Benchmark failed for model '%s': %s", model_name, exc)

    leaderboard_md = format_markdown_leaderboard(rows)
    logger.info("\n" + "=" * 40 + " FINAL LEADERBOARD " + "=" * 40)
    print("\n" + leaderboard_md + "\n")

    out_path = os.path.join(cfg["experiment"]["output_dir"], "leaderboard.md")
    os.makedirs(cfg["experiment"]["output_dir"], exist_ok=True)
    with open(out_path, "w") as f:
        f.write(leaderboard_md)
    logger.info("Leaderboard written to %s", out_path)


if __name__ == "__main__":
    main()