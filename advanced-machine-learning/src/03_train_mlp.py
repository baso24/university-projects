"""Phase 3: Downstream MLP classifier training on extracted diffusion features.

Trains 15 binary melanoma-vs-nevus (MEL vs NV) MLPs across
all U-Net layer-timestep pairs defined by ``TIMESTEPS`` and
``UNET_LAYER_ORDER``. Fits ``StandardScaler`` strictly on the training split per
experiment to guarantee zero data leakage, resets random seeds before every
model initialization, monitors validation ROC-AUC with early stopping, and
saves self-contained checkpoints to ``checkpoints/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CHECKPOINTS_DIR,
    FEATURES_DIR,
    MLP_ARCHITECTURES,
    MLP_BATCH_SIZE,
    MLP_EPOCHS,
    MLP_ETA_MIN,
    MLP_LR,
    MLP_PATIENCE,
    MLP_WEIGHT_DECAY,
    SEED,
    TIMESTEPS,
    UNET_LAYER_ORDER,
    get_device,
)


def get_mlp_architecture(in_features: int) -> tuple[list[int], list[float]]:
    """Return channel-specific hidden layer widths and dropout rates.

    Args:
        in_features: Input feature dimensionality ``C``.

    Returns:
        Tuple ``(hidden_dims, dropouts)`` for ``MLPClassifier``.
    """
    if in_features not in MLP_ARCHITECTURES:
        raise ValueError(
            f"Unsupported feature dimensionality in_features={in_features}. "
            f"Available architectures: {sorted(MLP_ARCHITECTURES)}."
        )
    cfg = MLP_ARCHITECTURES[in_features]
    return [int(d) for d in cfg["hidden_dims"]], [float(p) for p in cfg["dropouts"]]


class MLPClassifier(nn.Module):
    """Configurable MLP binary classifier over pooled latent features."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int],
        dropouts: list[float],
    ) -> None:
        """Initialize sequential Linear-LayerNorm-GELU-Dropout blocks and head.

        Args:
            in_features: Dimensionality ``C`` of the input GAP feature vector.
            hidden_dims: Widths of each hidden layer.
            dropouts: Dropout probabilities paired with ``hidden_dims``.
        """
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must be non-empty.")
        if len(hidden_dims) != len(dropouts):
            raise ValueError(
                f"hidden_dims and dropouts must have equal length, got "
                f"{len(hidden_dims)} and {len(dropouts)}."
            )

        layers: list[nn.Module] = []
        prev_dim = in_features
        for hidden_dim, dropout in zip(hidden_dims, dropouts):
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = hidden_dim
        layers.append(nn.Linear(hidden_dims[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute scalar logits of shape ``(batch_size,)``."""
        return self.net(x).squeeze(-1)


def get_feature_path(split: str, layer: str, timestep: int) -> Path:
    """Return the ``.pt`` feature file path for a split, layer, and timestep.

    Args:
        split: Dataset partition name (e.g., ``"train"``, ``"val"``, ``"test"``).
        layer: U-Net layer identifier from ``UNET_LAYER_ORDER``.
        timestep: Diffusion timestep from ``TIMESTEPS``.
    """
    return FEATURES_DIR / f"t_{timestep}" / f"{split}_{layer}.pt"


def get_checkpoint_path(layer: str, timestep: int) -> Path:
    """Return the ``.pth`` checkpoint file path for a layer and timestep.

    Args:
        layer: U-Net layer identifier from ``UNET_LAYER_ORDER``.
        timestep: Diffusion timestep from ``TIMESTEPS``.
    """
    return CHECKPOINTS_DIR / f"mlp_t{timestep}_{layer}.pth"


def reset_seeds(seed: int, device: torch.device) -> None:
    """Reset PyTorch, NumPy, and MPS random number generators deterministically."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.manual_seed(seed)


def _load_split_arrays(
    split: str,
    layer: str,
    timestep: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load extracted ``X`` and ``y`` tensors as NumPy arrays for one split."""
    feature_path = get_feature_path(split, layer, timestep)
    if not feature_path.exists():
        raise FileNotFoundError(
            f"Missing feature file for split='{split}', layer='{layer}', "
            f"timestep={timestep}: {feature_path}"
        )

    payload = torch.load(feature_path, map_location="cpu", weights_only=False)
    x_tensor = payload["X"]
    y_tensor = payload["y"]

    x_np = np.asarray(x_tensor.detach().cpu().numpy(), dtype=np.float32)
    y_np = np.asarray(y_tensor.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
    return x_np, y_np


def train_single_experiment(
    layer: str,
    timestep: int,
    device: torch.device,
) -> dict[str, object]:
    """Train and early-stop one MLP experiment and persist its best checkpoint.

    Args:
        layer: U-Net layer name from ``UNET_LAYER_ORDER``.
        timestep: Diffusion timestep from ``TIMESTEPS``.
        device: PyTorch compute device used for training and validation.

    Returns:
        Summary dictionary containing experiment metadata, best validation
        ROC-AUC, best epoch, and checkpoint path.
    """
    x_train_np, y_train_np = _load_split_arrays("train", layer, timestep)
    x_val_np, y_val_np = _load_split_arrays("val", layer, timestep)

    if x_train_np.ndim != 2 or x_val_np.ndim != 2:
        raise ValueError(
            f"Expected 2D feature matrices for {layer} t={timestep}, got "
            f"train={x_train_np.shape}, val={x_val_np.shape}."
        )
    if x_train_np.shape[1] != x_val_np.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch between train ({x_train_np.shape[1]}) "
            f"and val ({x_val_np.shape[1]}) for {layer} t={timestep}."
        )

    in_features = int(x_train_np.shape[1])
    hidden_dims, dropouts = get_mlp_architecture(in_features)

    # Fit StandardScaler exclusively on training features to prevent leakage.
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_np).astype(np.float32, copy=False)
    x_val_scaled = scaler.transform(x_val_np).astype(np.float32, copy=False)

    # Reset seeds immediately before model creation and DataLoader construction.
    reset_seeds(SEED, device)

    train_dataset = TensorDataset(
        torch.from_numpy(x_train_scaled).to(dtype=torch.float32),
        torch.from_numpy(y_train_np.astype(np.float32, copy=False)),
    )
    loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=MLP_BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )

    x_val_tensor = torch.from_numpy(x_val_scaled).to(device=device, dtype=torch.float32)

    model = MLPClassifier(
        in_features=in_features,
        hidden_dims=hidden_dims,
        dropouts=dropouts,
    ).to(device=device, dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=MLP_LR,
        weight_decay=MLP_WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=MLP_EPOCHS,
        eta_min=MLP_ETA_MIN,
    )

    best_auc = -1.0
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    patience_counter = 0

    for epoch in range(1, MLP_EPOCHS + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device=device, dtype=torch.float32)
            batch_y = batch_y.to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_tensor)
            val_probs = torch.sigmoid(val_logits).detach().cpu().numpy()

        val_auc = float(roc_auc_score(y_val_np, val_probs))
        scheduler.step()

        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= MLP_PATIENCE:
            break

    if best_state_dict is None:
        raise RuntimeError(
            f"Training failed to record a valid checkpoint for {layer} t={timestep}."
        )

    checkpoint_path = get_checkpoint_path(layer, timestep)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": best_state_dict,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "in_features": int(in_features),
        "hidden_dims": [int(d) for d in hidden_dims],
        "dropouts": [float(p) for p in dropouts],
        "layer": layer,
        "timestep": int(timestep),
        "best_val_roc_auc": float(best_auc),
        "best_epoch": int(best_epoch),
    }
    torch.save(checkpoint, checkpoint_path)

    return {
        "layer": layer,
        "timestep": int(timestep),
        "in_features": int(in_features),
        "best_epoch": int(best_epoch),
        "best_val_roc_auc": float(best_auc),
        "checkpoint_path": str(checkpoint_path),
    }


def main() -> None:
    """Run all 15 MLP training experiments sequentially and print a summary."""
    device = get_device()
    experiments: list[tuple[str, int]] = [
        (layer, t) for t in TIMESTEPS for layer in UNET_LAYER_ORDER
    ]

    print(
        f"Starting Phase 3 MLP training on device='{device}' "
        f"({len(experiments)} experiments, seed={SEED})."
    )

    results: list[dict[str, object]] = []
    for idx, (layer, timestep) in enumerate(experiments, start=1):
        summary = train_single_experiment(layer=layer, timestep=timestep, device=device)
        results.append(summary)

        print(
            f"[{idx:02d}/{len(experiments):02d}] "
            f"layer={summary['layer']:<6} | "
            f"t={int(summary['timestep']):<3} | "
            f"C={int(summary['in_features']):<4} | "
            f"best_epoch={int(summary['best_epoch']):<2} | "
            f"val_roc_auc={float(summary['best_val_roc_auc']):.4f} | "
            f"ckpt={summary['checkpoint_path']}"
        )

        if device.type == "mps":
            torch.mps.empty_cache()

    sorted_results = sorted(
        results,
        key=lambda row: float(row["best_val_roc_auc"]),
        reverse=True,
    )

    print("\n=== Validation ROC-AUC Summary (Sorted Descending) ===")
    print(f"{'Rank':<4} {'Layer':<8} {'t':<4} {'Dim':<5} {'Epoch':<6} {'Val ROC-AUC':<11}")
    print("-" * 44)
    for rank, row in enumerate(sorted_results, start=1):
        print(
            f"{rank:<4} "
            f"{str(row['layer']):<8} "
            f"{int(row['timestep']):<4} "
            f"{int(row['in_features']):<5} "
            f"{int(row['best_epoch']):<6} "
            f"{float(row['best_val_roc_auc']):.4f}"
        )


if __name__ == "__main__":
    main()
