"""Experiment configuration for local RTX 4060 and future DGX Spark scaling."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "experiments" / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

CLASS_NAMES: Tuple[str, str, str] = ("Happy", "Neutral", "Unhappy")
TAIL_CLASS_INDEX: int = 2


@dataclass
class TrainConfig:
    """Unified configuration supporting single-GPU laptop MVP and DGX multi-GPU scaling."""

    dataset: str = "ecomreviews"
    modality: str = "text"  # "text", "visual", "audio", "multimodal"
    imbalance_ratio: float = 0.0  # 0.0 means natural dataset distribution; >0 downsamples Unhappy in train
    text_backbone: str = str(MODELS_DIR / "all-MiniLM-L6-v2")
    visual_backbone: str = str(MODELS_DIR / "r3d_18-b3b3357e.pth")
    max_length: int = 128
    hidden_dim: int = 256
    dropout: float = 0.2
    cosine_scale: float = 20.0

    # Stage 1: End-to-end representation learning
    epochs: int = 6
    batch_size: int = 64
    encoder_lr: float = 3e-5
    head_lr: float = 5e-4
    weight_decay: float = 0.01
    unfreeze_layers: int = 4  # Number of top transformer layers to fine-tune (-1 for all)
    gradient_accumulation: int = 1
    selection_metric: str = "composite_score"
    length_bucketing: bool = False

    # Stage 2: Classifier retraining (H2T / VG-H2T)
    stage2_epochs: int = 15
    stage2_lr: float = 1e-3
    h2t_replace_ratio: float = 0.30
    vgh2t_protect_ratio: float = 0.40  # Top affective dimensions protected from replacement
    tail_target_ratio: float = 0.75  # Synthesize tail up to 75% of median/second class to preserve precision

    # Precision & Hardware (auto-adapts to RTX 4060 fp16 or DGX Spark bf16)
    precision: str = "fp16"  # "fp16", "bf16", "fp32"
    device: str = "cuda"
    seeds: Tuple[int, ...] = field(default_factory=lambda: (42, 52, 62))
