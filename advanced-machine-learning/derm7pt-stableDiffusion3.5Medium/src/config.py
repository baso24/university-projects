# Configurazione centralizzata per la pipeline di regressione Derm7pt con SD 3.5 Medium.

from pathlib import Path

# ---------------------------------------------------------------------------
# Percorsi di progetto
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
MANIFEST_CSV = ARTIFACTS_DIR / "manifest.csv"
TEXT_EMBEDDINGS_PT = ARTIFACTS_DIR / "text_embeddings.pt"
VAE_LATENTS_PT = ARTIFACTS_DIR / "vae_latents.pt"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Riproducibilità
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Specifiche del dataset e metadati anti-leakage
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
# Iperparametri modello ed estrazione feature (SD 3.5 Medium / MMDiT-X)
# ---------------------------------------------------------------------------
MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
TRANSFORMER_BLOCKS = [5, 12, 23]
IMAGE_SIZE = 512
FEATURE_DIM = 1536
VAE_LATENT_CHANNELS = 16
VAE_LATENT_SIZE = 64
TEXT_SEQ_LEN = 77
CLIP_EMBED_DIM = 2048  # CLIP-L (768) + CLIP-G (1280)
JOINT_ATTENTION_DIM = 4096  # CLIP (2048) + canali T5 con zero-padding (2048)
POOLED_EMBED_DIM = 2048  # CLIP-L (768) + CLIP-G (1280)
TEXT_BATCH_SIZE = 32
VAE_BATCH_SIZE_CUDA = 8
TRANSFORMER_BATCH_SIZE_CUDA = 4
CHECKPOINT_EVERY_SAMPLES = 50

# ---------------------------------------------------------------------------
# Iperparametri regressore MLP e valutazione
# ---------------------------------------------------------------------------
MLP_HIDDEN_DIM = 128
MLP_DROPOUT = 0.5
LOSS_NAME = "mse"
HUBER_BETA = 1.0
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 32
MAX_EPOCHS = 150
EARLY_STOPPING_PATIENCE = 20
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 8
SCHEDULER_MIN_LR = 1e-6

BOOTSTRAP_RESAMPLES = 2000
CLINICAL_SCORE_THRESHOLD = 3.0
PLOT_DPI = 300


# Restituisce il percorso dell'artefatto delle feature visive per un blocco Transformer.
def feature_path(block_idx: int) -> Path:
    return FEATURES_DIR / f"block_{block_idx}.pt"


# Restituisce il percorso del checkpoint del regressore MLP per un blocco Transformer.
def model_checkpoint_path(block_idx: int) -> Path:
    return MODELS_DIR / f"mlp_block_{block_idx}.pth"


# Restituisce il percorso del CSV con la storia di training/validation di un blocco.
def history_csv_path(block_idx: int) -> Path:
    return RESULTS_DIR / f"history_block_{block_idx}.csv"


# Restituisce il percorso del CSV con le predizioni out-of-sample (val + test) di un blocco.
def predictions_csv_path(block_idx: int) -> Path:
    return RESULTS_DIR / f"predictions_block_{block_idx}.csv"


# Restituisce il percorso del CSV riepilogativo di training per blocchi e baseline.
def training_summary_csv_path() -> Path:
    return RESULTS_DIR / "training_summary.csv"


def metrics_summary_csv_path() -> Path:
    return RESULTS_DIR / "metrics_summary.csv"


def paired_bootstrap_csv_path() -> Path:
    return RESULTS_DIR / "paired_bootstrap_tests.csv"


def subgroup_metrics_csv_path() -> Path:
    return RESULTS_DIR / "subgroup_metrics.csv"


def evaluation_report_md_path() -> Path:
    return RESULTS_DIR / "evaluation_report.md"


# Restituisce i percorsi di output per tutti i grafici PNG dello Step 5.
def plot_paths() -> dict[str, Path]:
    return {
        "learning_curves": RESULTS_DIR / "learning_curves.png",
        "depth_comparison": RESULTS_DIR / "depth_comparison.png",
        "pred_vs_true": RESULTS_DIR / "pred_vs_true.png",
        "residuals_analysis": RESULTS_DIR / "residuals_analysis.png",
    }


# Crea tutte le directory di output se non esistono già.
def ensure_output_dirs() -> None:
    for directory in (
        ARTIFACTS_DIR,
        FEATURES_DIR,
        MODELS_DIR,
        RESULTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# Rileva automaticamente il miglior device PyTorch con priorità: cuda -> mps -> cpu.
def get_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Seleziona un dtype sicuro per l'inferenza in base al device PyTorch.
def get_dtype(device, use_bfloat16_on_cpu: bool = False):
    import torch

    device_type = device.type if hasattr(device, "type") else str(device)
    if device_type in ("cuda", "mps"):
        return torch.float16
    if use_bfloat16_on_cpu:
        return torch.bfloat16
    return torch.float32
