"""Centralized configuration for the Derm7pt SD 3.5 Medium regression pipeline."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
META_DIR = DATA_DIR / "meta"
IMAGES_DIR = DATA_DIR / "images"

META_CSV = META_DIR / "meta.csv"
TRAIN_INDEXES_CSV = META_DIR / "train_indexes.csv"
VALID_INDEXES_CSV = META_DIR / "valid_indexes.csv"
TEST_INDEXES_CSV = META_DIR / "test_indexes.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FEATURES_DIR = ARTIFACTS_DIR / "features"
DRY_RUN_DIR = ARTIFACTS_DIR / "dry_run"
FEATURES_DRY_RUN_DIR = DRY_RUN_DIR / "features"
MANIFEST_CSV = ARTIFACTS_DIR / "manifest.csv"
TEXT_EMBEDDINGS_PT = ARTIFACTS_DIR / "text_embeddings.pt"
TEXT_EMBEDDINGS_DRY_RUN_PT = ARTIFACTS_DIR / "text_embeddings_dry_run.pt"
VAE_LATENTS_PT = ARTIFACTS_DIR / "vae_latents.pt"
VAE_LATENTS_DRY_RUN_PT = DRY_RUN_DIR / "vae_latents.pt"

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DRY_RUN_DIR = MODELS_DIR / "dry_run"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DRY_RUN_DIR = RESULTS_DIR / "dry_run"

# ---------------------------------------------------------------------------
# Reproducibility & Global Flags
# ---------------------------------------------------------------------------
SEED = 42
RUN_SANITY_CHECKS = True

# ---------------------------------------------------------------------------
# Dataset & Anti-Leakage Metadata Specification
# ---------------------------------------------------------------------------
EXPECTED_NUM_SAMPLES = 1011
SPLIT_NAMES = ("train", "val", "test")
EXPECTED_SPLIT_COUNTS = {
    "train": 413,
    "val": 203,
    "test": 395,
}

TARGET_COL = "seven_point_score"
IMAGE_COL = "derm"
ALLOWED_PROMPT_COLS = ("elevation", "location", "sex")
FORBIDDEN_LEAKAGE_COLS = (
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
    "diagnosis",
    "management",
    "level_of_diagnostic_difficulty",
)

PROMPT_TEMPLATE = (
    "Dermoscopic image of a {elevation} skin lesion on the {location} "
    "of a {sex} patient."
)

# ---------------------------------------------------------------------------
# Model & Feature Extraction Hyperparameters (SD 3.5 Medium / MMDiT-X)
# ---------------------------------------------------------------------------
MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
TRANSFORMER_BLOCKS = [5, 12, 23]
IMAGE_SIZE = 512
FEATURE_DIM = 1536
VAE_LATENT_CHANNELS = 16
VAE_LATENT_SIZE = 64
TEXT_SEQ_LEN = 77
CLIP_EMBED_DIM = 2048  # CLIP-L (768) + CLIP-G (1280)
JOINT_ATTENTION_DIM = 4096  # CLIP (2048) + zero-padded T5 channels (2048)
POOLED_EMBED_DIM = 2048  # CLIP-L (768) + CLIP-G (1280)
TEXT_BATCH_SIZE = 16
VAE_BATCH_SIZE_CUDA = 8
TRANSFORMER_BATCH_SIZE_CUDA = 4
CHECKPOINT_EVERY_SAMPLES = 50
DRY_RUN_SAMPLES = 8

# ---------------------------------------------------------------------------
# MLP Regressor & Evaluation Hyperparameters
# ---------------------------------------------------------------------------
MLP_HIDDEN_DIM = 128
MLP_DROPOUT = 0.5
LOSS_NAME = "smooth_l1"  # "smooth_l1" or "mse"
HUBER_BETA = 1.0
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 32
MAX_EPOCHS = 150
DRY_RUN_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 20
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 8
SCHEDULER_MIN_LR = 1e-6

BOOTSTRAP_RESAMPLES = 2000
CLINICAL_SCORE_THRESHOLD = 3.0
PLOT_DPI = 300


def feature_path(block_idx: int, dry_run: bool = False) -> Path:
    """Return the artifact path for pooled visual features of a Transformer block."""
    base_dir = FEATURES_DRY_RUN_DIR if dry_run else FEATURES_DIR
    return base_dir / f"block_{block_idx}.pt"


def model_checkpoint_path(block_idx: int, dry_run: bool = False) -> Path:
    """Return the checkpoint path for the trained MLP regressor of a Transformer block."""
    base_dir = MODELS_DRY_RUN_DIR if dry_run else MODELS_DIR
    return base_dir / f"mlp_block_{block_idx}.pth"


def history_csv_path(block_idx: int, dry_run: bool = False) -> Path:
    """Return the training/validation history CSV path for a Transformer block."""
    base_dir = RESULTS_DRY_RUN_DIR if dry_run else RESULTS_DIR
    return base_dir / f"history_block_{block_idx}.csv"


def predictions_csv_path(block_idx: int, dry_run: bool = False) -> Path:
    """Return the out-of-sample predictions CSV path (val + test) for a Transformer block."""
    base_dir = RESULTS_DRY_RUN_DIR if dry_run else RESULTS_DIR
    return base_dir / f"predictions_block_{block_idx}.csv"


def training_summary_csv_path(dry_run: bool = False) -> Path:
    """Return the training summary CSV path across blocks and mean baseline."""
    base_dir = RESULTS_DRY_RUN_DIR if dry_run else RESULTS_DIR
    return base_dir / "training_summary.csv"


def metrics_summary_csv_path() -> Path:
    return RESULTS_DIR / "metrics_summary.csv"


def paired_bootstrap_csv_path() -> Path:
    return RESULTS_DIR / "paired_bootstrap_tests.csv"


def subgroup_metrics_csv_path() -> Path:
    return RESULTS_DIR / "subgroup_metrics.csv"


def evaluation_report_md_path() -> Path:
    return RESULTS_DIR / "evaluation_report.md"


def plot_paths() -> dict[str, Path]:
    """Return output paths for all Step 5 publication-ready PNG figures."""
    return {
        "learning_curves": RESULTS_DIR / "learning_curves.png",
        "depth_comparison": RESULTS_DIR / "depth_comparison.png",
        "pred_vs_true": RESULTS_DIR / "pred_vs_true.png",
        "residuals_analysis": RESULTS_DIR / "residuals_analysis.png",
    }


def ensure_output_dirs() -> None:
    """Create all output directories if they do not already exist."""
    for directory in (
        ARTIFACTS_DIR,
        FEATURES_DIR,
        DRY_RUN_DIR,
        FEATURES_DRY_RUN_DIR,
        MODELS_DIR,
        MODELS_DRY_RUN_DIR,
        RESULTS_DIR,
        RESULTS_DRY_RUN_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def get_device():
    """Detect the best available PyTorch device with priority: cuda -> mps -> cpu."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dtype(device, use_bfloat16_on_cpu: bool = False):
    """Select a safe inference dtype for the given PyTorch device."""
    import torch

    device_type = device.type if hasattr(device, "type") else str(device)
    if device_type in ("cuda", "mps"):
        return torch.float16
    if use_bfloat16_on_cpu:
        return torch.bfloat16
    return torch.float32
