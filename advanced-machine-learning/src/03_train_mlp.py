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
    FEATURES_DIR,
    MLP_ARCHITECTURES,
    MLP_BATCH_SIZE,
    MLP_EPOCHS,
    MLP_LR,
    MLP_PATIENCE,
    MLP_WEIGHT_DECAY,
    MODELS_DIR,
    SEED,
    TIMESTEPS,
    UNET_LAYER_ORDER,
    get_device,
)


# Restituisce le dimensioni dei layer nascosti e i tassi di dropout per la dimensione in ingresso.
def get_mlp_architecture(in_features: int) -> tuple[list[int], list[float]]:
    cfg = MLP_ARCHITECTURES[in_features]
    return [int(d) for d in cfg["hidden_dims"]], [float(p) for p in cfg["dropouts"]]


# Classificatore MLP binario sulle feature latenti di diffusione.
class MLPClassifier(nn.Module):
    # Inizializza i blocchi Linear-LayerNorm-GELU-Dropout e il layer lineare finale.
    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int],
        dropouts: list[float],
    ) -> None:
        super().__init__()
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

    # Calcola i logit scalari di forma (batch_size,).
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# Restituisce il percorso del file .pt per uno split, un layer e un timestep.
def get_feature_path(split: str, layer: str, timestep: int) -> Path:
    return FEATURES_DIR / f"t_{timestep}" / f"{split}_{layer}.pt"


# Restituisce il percorso del file .pth del modello salvato in models/.
def get_model_path(layer: str, timestep: int) -> Path:
    return MODELS_DIR / f"mlp_t{timestep}_{layer}.pth"


# Reimposta in modo deterministico i seed di PyTorch, NumPy e MPS.
def reset_seeds(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.manual_seed(seed)


# Carica i tensori X e y di uno split come array NumPy.
def load_split_arrays(
    split: str,
    layer: str,
    timestep: int,
) -> tuple[np.ndarray, np.ndarray]:
    payload = torch.load(
        get_feature_path(split, layer, timestep),
        map_location="cpu",
        weights_only=False,
    )
    x_np = np.asarray(payload["X"].detach().cpu().numpy(), dtype=np.float32)
    y_np = np.asarray(payload["y"].detach().cpu().numpy(), dtype=np.int64).reshape(-1)
    return x_np, y_np


# Addestra un MLP con early stopping su val_roc_auc e salva il modello migliore.
def train_single_experiment(
    layer: str,
    timestep: int,
    device: torch.device,
) -> dict[str, object]:
    x_train_np, y_train_np = load_split_arrays("train", layer, timestep)
    x_val_np, y_val_np = load_split_arrays("val", layer, timestep)

    in_features = int(x_train_np.shape[1])
    hidden_dims, dropouts = get_mlp_architecture(in_features)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_np).astype(np.float32, copy=False)
    x_val_scaled = scaler.transform(x_val_np).astype(np.float32, copy=False)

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

    best_auc = -1.0
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] = {}
    patience_counter = 0

    for epoch in range(1, MLP_EPOCHS + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device=device, dtype=torch.float32)
            batch_y = batch_y.to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(x_val_tensor)).detach().cpu().numpy()

        val_auc = float(roc_auc_score(y_val_np, val_probs))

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

    model_path = get_model_path(layer, timestep)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state_dict,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "in_features": in_features,
            "hidden_dims": hidden_dims,
            "dropouts": dropouts,
            "layer": layer,
            "timestep": timestep,
            "best_val_roc_auc": best_auc,
            "best_epoch": best_epoch,
        },
        model_path,
    )

    return {
        "layer": layer,
        "timestep": timestep,
        "in_features": in_features,
        "best_epoch": best_epoch,
        "val_roc_auc": best_auc,
        "model_path": str(model_path),
    }


# Esegue tutti i 15 esperimenti in sequenza e stampa la tabella riassuntiva ordinata.
def main() -> None:
    device = get_device()
    experiments = [(layer, t) for t in TIMESTEPS for layer in UNET_LAYER_ORDER]

    print(f"Avvio training MLP su device='{device}' ({len(experiments)} esperimenti, seed={SEED}).")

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
            f"val_roc_auc={float(summary['val_roc_auc']):.4f} | "
            f"saved={Path(str(summary['model_path'])).name}"
        )

        if device.type == "mps":
            torch.mps.empty_cache()

    sorted_results = sorted(
        results,
        key=lambda row: float(row["val_roc_auc"]),
        reverse=True,
    )

    print("\n=== Riepilogo Validation ROC-AUC (Ordine Decrescente) ===")
    print(f"{'Rank':<4} {'Layer':<8} {'t':<4} {'Dim':<5} {'Epoch':<6} {'Val ROC-AUC':<11}")
    print("-" * 44)
    for rank, row in enumerate(sorted_results, start=1):
        print(
            f"{rank:<4} "
            f"{str(row['layer']):<8} "
            f"{int(row['timestep']):<4} "
            f"{int(row['in_features']):<5} "
            f"{int(row['best_epoch']):<6} "
            f"{float(row['val_roc_auc']):.4f}"
        )


if __name__ == "__main__":
    main()
