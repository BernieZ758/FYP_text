"""Shared project paths and three-class label order."""
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "experiments" / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CLASS_NAMES: Tuple[str, str, str] = ("Happy", "Neutral", "Unhappy")
TAIL_CLASS_INDEX = 2
