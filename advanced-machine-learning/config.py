from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, List

if TYPE_CHECKING:
    import torch

# Percorsi del progetto
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
RAW_LABELS_CSV: Path = RAW_DATA_DIR / "labels.csv"
MANIFEST_PATH: Path = DATA_DIR / "manifest.csv"
FEATURES_DIR: Path = PROJECT_ROOT / "extracted_features"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

# Riproducibilità e dispositivo di calcolo
SEED: int = 42


# Restituisce il dispositivo PyTorch preferito (MPS su Apple Silicon, altrimenti CPU).
def get_device() -> torch.device:
    import torch

    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# Fase 1: curazione dati e manifest anti-leakage
RAW_CSV_COLUMNS: List[str] = ["image_path", "label", "split", "lesion_id"]
TARGET_CLASSES: List[str] = ["MEL", "NV"]
LABEL_MAP: Dict[str, int] = {"MEL": 1, "NV": 0}
SPLIT_SAMPLES_PER_CLASS: Dict[str, int] = {"train": 1500, "val": 250, "test": 250}
MANIFEST_COLUMNS: List[str] = ["filepath", "label", "split"]

# Fase 2: Stable Diffusion v1.5 ed estrazione feature dai layer della U-Net
SD_MODEL_ID: str = "runwayml/stable-diffusion-v1-5"
IMAGE_SIZE: int = 256
VAE_SCALE_FACTOR: float = 0.18215
TIMESTEPS: List[int] = [50, 250, 500]
DEFAULT_BATCH_SIZE: int = 8

UNET_LAYER_ORDER: List[str] = ["down0", "down2", "mid", "up1", "up3"]
UNET_LAYERS: Dict[str, str] = {
    "down0": "down_blocks.0",
    "down2": "down_blocks.2",
    "mid": "mid_block",
    "up1": "up_blocks.1",
    "up3": "up_blocks.3",
}
UNET_LAYER_METADATA: Dict[str, Dict[str, object]] = {
    "down0": {
        "module_path": UNET_LAYERS["down0"],
        "role": "Encoder superficiale",
        "spatial_res": "32x32",
        "channels": 320,
    },
    "down2": {
        "module_path": UNET_LAYERS["down2"],
        "role": "Encoder profondo",
        "spatial_res": "8x8",
        "channels": 1280,
    },
    "mid": {
        "module_path": UNET_LAYERS["mid"],
        "role": "Bottleneck",
        "spatial_res": "4x4",
        "channels": 1280,
    },
    "up1": {
        "module_path": UNET_LAYERS["up1"],
        "role": "Decoder intermedio",
        "spatial_res": "8x8",
        "channels": 1280,
    },
    "up3": {
        "module_path": UNET_LAYERS["up3"],
        "role": "Decoder finale",
        "spatial_res": "32x32",
        "channels": 320,
    },
}

# Fasi 3 e 4: MLP downstream e valutazione statistica
MLP_ARCHITECTURES: Dict[int, Dict[str, List[int] | List[float]]] = {
    320: {"hidden_dims": [128], "dropouts": [0.4]},
    1280: {"hidden_dims": [128, 32], "dropouts": [0.5, 0.3]},
}
MLP_LR: float = 3e-4
MLP_WEIGHT_DECAY: float = 1e-2
MLP_BATCH_SIZE: int = 64
MLP_EPOCHS: int = 50
MLP_PATIENCE: int = 12

BOOTSTRAP_N_RESAMPLES: int = 1000
BOOTSTRAP_CI_LEVEL: float = 0.95
CLASSIFICATION_THRESHOLD: float = 0.5
PLOT_DPI: int = 300
