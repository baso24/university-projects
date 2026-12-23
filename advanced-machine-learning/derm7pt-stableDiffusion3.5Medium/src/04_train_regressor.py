"""Step 4 (Stadio 3): Addestra 3 regressori MLP indipendenti sui blocchi MMDiT-X 5, 12 e 23.

Protocollo rigoroso anti-leakage:
  - Usa gli split ufficiali di Derm7pt da artifacts/manifest.csv (train=413, val=203, test=395).
  - Fitta StandardScaler esclusivamente su X_train, poi trasforma X_val e X_test.
  - Seleziona il best checkpoint esclusivamente tramite val_mae (early stopping patience=20);
    il test set non viene mai usato per training, scaling o model selection.
  - Reimposta SEED = 42 prima dell'addestramento di ciascuno dei 3 modelli indipendenti.
"""

from __future__ import annotations

import argparse
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

import config


# Reimposta i seed di Python, NumPy e PyTorch per garantire riproducibilità.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Risolve l'opzione CLI --device con priorità cuda -> mps -> cpu.
def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return config.get_device()
    return torch.device(device_arg)


# Regressore MLP compatto definito in SPECS.md (Sezione 5.1).
class MLPRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int = config.FEATURE_DIM,
        hidden_dim: int = config.MLP_HIDDEN_DIM,
        dropout: float = config.MLP_DROPOUT,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# Costruisce la funzione di loss configurata in config.py.
def build_criterion(loss_name: str) -> nn.Module:
    if loss_name == "smooth_l1":
        return nn.SmoothL1Loss(beta=config.HUBER_BETA)
    if loss_name == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unsupported LOSS_NAME='{loss_name}'. Expected 'smooth_l1' or 'mse'.")


# Calcola MAE, RMSE, R^2, Spearman rho e Pearson r.
def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    if np.std(y_pred) == 0.0:
        spearman_rho = float("nan")
        pearson_r = float("nan")
    else:
        spearman_rho = float(spearmanr(y_true, y_pred).statistic)
        pearson_r = float(pearsonr(y_true, y_pred).statistic)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "spearman": spearman_rho,
        "pearson": pearson_r,
    }


# Carica block_{b}.pt, allinea 1-a-1 gli ID con il manifest e divide negli split ufficiali.
def load_aligned_block_data(
    block_idx: int,
    manifest_df: pd.DataFrame,
) -> dict[str, dict[str, np.ndarray]]:
    fpath = config.feature_path(block_idx)
    if not fpath.is_file():
        raise FileNotFoundError(
            f"Feature artifact not found: {fpath}. Run Step 3 (03_extract_visual_features.py) first."
        )

    payload = torch.load(fpath, map_location="cpu", weights_only=False)
    features = payload["features"].to(dtype=torch.float32).numpy()
    feat_row_indices = [int(x) for x in payload["row_index"]]
    feat_case_nums = [int(x) for x in payload["case_num"]]

    manifest_row_indices = manifest_df["row_index"].astype(int).tolist()
    manifest_case_nums = manifest_df["case_num"].astype(int).tolist()

    if feat_row_indices == manifest_row_indices and feat_case_nums == manifest_case_nums:
        aligned_features = features
    else:
        # Allineamento esplicito tramite case_num se l'ordinamento differisce
        if len(set(feat_case_nums)) != len(feat_case_nums):
            raise ValueError(f"Block {block_idx}: duplicate case_num in {fpath}.")
        case_to_pos = {cn: i for i, cn in enumerate(feat_case_nums)}
        missing = [cn for cn in manifest_case_nums if cn not in case_to_pos]
        if missing:
            raise ValueError(
                f"Block {block_idx}: {len(missing)} manifest case_num missing in {fpath}: {missing[:5]}"
            )
        order = [case_to_pos[cn] for cn in manifest_case_nums]
        aligned_features = features[order]

    y_all = manifest_df[config.TARGET_COL].astype(np.float32).to_numpy()
    splits = manifest_df["split"].astype(str).to_numpy()
    row_indices_arr = manifest_df["row_index"].astype(int).to_numpy()
    case_nums_arr = manifest_df["case_num"].astype(int).to_numpy()

    split_data: dict[str, dict[str, np.ndarray]] = {}
    for split_name in config.SPLIT_NAMES:
        mask = splits == split_name
        split_data[split_name] = {
            "X": aligned_features[mask],
            "y": y_all[mask],
            "row_index": row_indices_arr[mask],
            "case_num": case_nums_arr[mask],
        }
        expected_n = config.EXPECTED_SPLIT_COUNTS[split_name]
        if len(split_data[split_name]["y"]) != expected_n:
            raise ValueError(
                f"Block {block_idx}: split '{split_name}' has {len(split_data[split_name]['y'])} "
                f"samples, expected {expected_n}."
            )

    return split_data


# Esegue inferenza deterministica su un array NumPy di feature.
@torch.no_grad()
def predict_array(
    model: nn.Module,
    X_np: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for start in range(0, len(X_np), batch_size):
        xb = torch.from_numpy(X_np[start : start + batch_size]).to(device=device, dtype=torch.float32)
        out = model(xb).detach().cpu().numpy()
        preds.append(out)
    return np.concatenate(preds, axis=0).astype(np.float32)


# Addestra, valida, salva e valuta un regressore MLP indipendente per un singolo blocco.
def train_single_block(
    block_idx: int,
    manifest_df: pd.DataFrame,
    device: torch.device,
    max_epochs: int,
) -> dict[str, object]:
    # Reimposta il seed prima di ciascun modello indipendente (SPECS.md Sezione 5.1)
    set_seed(config.SEED)

    split_data = load_aligned_block_data(block_idx, manifest_df)

    # StandardScaler anti-leakage fittato ESCLUSIVAMENTE su train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(split_data["train"]["X"]).astype(np.float32)
    X_val_scaled = scaler.transform(split_data["val"]["X"]).astype(np.float32)
    X_test_scaled = scaler.transform(split_data["test"]["X"]).astype(np.float32)

    y_train = split_data["train"]["y"].astype(np.float32)
    y_val = split_data["val"]["y"].astype(np.float32)
    y_test = split_data["test"]["y"].astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_train_scaled), torch.from_numpy(y_train))
    generator = torch.Generator()
    generator.manual_seed(config.SEED)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    input_dim = int(X_train_scaled.shape[1])
    model = MLPRegressor(
        input_dim=input_dim,
        hidden_dim=config.MLP_HIDDEN_DIM,
        dropout=config.MLP_DROPOUT,
    ).to(device)

    criterion = build_criterion(config.LOSS_NAME)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.SCHEDULER_FACTOR,
        patience=config.SCHEDULER_PATIENCE,
        min_lr=config.SCHEDULER_MIN_LR,
    )

    X_val_tensor = torch.from_numpy(X_val_scaled).to(device=device, dtype=torch.float32)
    y_val_tensor = torch.from_numpy(y_val).to(device=device, dtype=torch.float32)

    best_val_mae = float("inf")
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history_rows: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_train = 0

        for xb, yb in train_loader:
            xb = xb.to(device=device, dtype=torch.float32)
            yb = yb.to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

            bs = len(yb)
            train_loss_sum += float(loss.item()) * bs
            n_train += bs

        train_loss = train_loss_sum / max(1, n_train)

        # Valutazione su validation set
        model.eval()
        with torch.no_grad():
            val_preds_t = model(X_val_tensor)
            val_loss = float(criterion(val_preds_t, y_val_tensor).item())
            val_preds_np = val_preds_t.detach().cpu().numpy()

        val_mae = float(mean_absolute_error(y_val, val_preds_np))
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_preds_np)))
        current_lr = float(optimizer.param_groups[0]["lr"])

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "lr": current_lr,
            }
        )

        scheduler.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                break

    # Ripristina i pesi del miglior modello selezionati esclusivamente su val_mae
    model.load_state_dict(best_state_dict)

    val_pred_raw = predict_array(model, X_val_scaled, device=device)
    test_pred_raw = predict_array(model, X_test_scaled, device=device)
    val_pred_clipped = np.clip(val_pred_raw, 0.0, 10.0)
    test_pred_clipped = np.clip(test_pred_raw, 0.0, 10.0)

    val_metrics = compute_regression_metrics(y_val, val_pred_raw)
    test_metrics = compute_regression_metrics(y_test, test_pred_raw)

    # Salva il checkpoint (pesi + parametri scaler fittato su train + iperparametri + best epoch)
    ckpt_path = config.model_checkpoint_path(block_idx)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state_dict = {k: v.detach().cpu() for k, v in best_state_dict.items()}
    torch.save(
        {
            "block_idx": block_idx,
            "model_state_dict": cpu_state_dict,
            "scaler_mean": scaler.mean_.astype(np.float32),
            "scaler_scale": scaler.scale_.astype(np.float32),
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
            "epochs_ran": len(history_rows),
            "seed": config.SEED,
            "hyperparams": {
                "input_dim": input_dim,
                "hidden_dim": config.MLP_HIDDEN_DIM,
                "dropout": config.MLP_DROPOUT,
                "loss_name": config.LOSS_NAME,
                "huber_beta": config.HUBER_BETA,
                "learning_rate": config.LEARNING_RATE,
                "weight_decay": config.WEIGHT_DECAY,
                "batch_size": config.BATCH_SIZE,
                "max_epochs": max_epochs,
                "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
                "scheduler": "ReduceLROnPlateau",
                "scheduler_factor": config.SCHEDULER_FACTOR,
                "scheduler_patience": config.SCHEDULER_PATIENCE,
            },
        },
        ckpt_path,
    )

    # Salva la storia delle curve di apprendimento
    history_path = config.history_csv_path(block_idx)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history_rows).to_csv(history_path, index=False)

    # Salva le predizioni out-of-sample (val + test)
    preds_path = config.predictions_csv_path(block_idx)
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    val_preds_df = pd.DataFrame(
        {
            "row_index": split_data["val"]["row_index"],
            "case_num": split_data["val"]["case_num"],
            "split": "val",
            "y_true": y_val,
            "y_pred_raw": val_pred_raw,
            "y_pred_clipped": val_pred_clipped,
        }
    )
    test_preds_df = pd.DataFrame(
        {
            "row_index": split_data["test"]["row_index"],
            "case_num": split_data["test"]["case_num"],
            "split": "test",
            "y_true": y_test,
            "y_pred_raw": test_pred_raw,
            "y_pred_clipped": test_pred_clipped,
        }
    )
    pd.concat([val_preds_df, test_preds_df], ignore_index=True).to_csv(preds_path, index=False)

    return {
        "model": f"MLP_block_{block_idx}",
        "block_idx": block_idx,
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


# Calcola la baseline di riferimento che predice la media costante di y_train.
def evaluate_mean_baseline(manifest_df: pd.DataFrame) -> dict[str, object]:
    y_train = manifest_df.loc[manifest_df["split"] == "train", config.TARGET_COL].to_numpy(dtype=np.float32)
    y_val = manifest_df.loc[manifest_df["split"] == "val", config.TARGET_COL].to_numpy(dtype=np.float32)
    y_test = manifest_df.loc[manifest_df["split"] == "test", config.TARGET_COL].to_numpy(dtype=np.float32)

    train_mean = float(np.mean(y_train))
    val_pred = np.full_like(y_val, fill_value=train_mean)
    test_pred = np.full_like(y_test, fill_value=train_mean)

    return {
        "model": "MeanBaseline",
        "block_idx": -1,
        "best_epoch": 0,
        "epochs_ran": 0,
        "val_metrics": compute_regression_metrics(y_val, val_pred),
        "test_metrics": compute_regression_metrics(y_test, test_pred),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3: Train 3 independent MLP regressors on SD 3.5 MMDiT-X blocks."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Target device (default: auto -> cuda -> mps -> cpu).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=config.MAX_EPOCHS,
        help=f"Max training epochs (default: {config.MAX_EPOCHS}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    t_total = time.perf_counter()
    args = parse_args()

    config.ensure_output_dirs()
    device = resolve_device(args.device)
    max_epochs = int(args.max_epochs)

    if not config.MANIFEST_CSV.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {config.MANIFEST_CSV}. Run src/01_prepare_dataset.py first."
        )
    manifest_df = pd.read_csv(config.MANIFEST_CSV)

    baseline = evaluate_mean_baseline(manifest_df)
    results = [
        train_single_block(
            block_idx=block_idx,
            manifest_df=manifest_df,
            device=device,
            max_epochs=max_epochs,
        )
        for block_idx in config.TRANSFORMER_BLOCKS
    ]

    # Salva il CSV riepilogativo di training (intestazioni in inglese)
    summary_rows = []
    for r in [baseline, *results]:
        vm = r["val_metrics"]
        tm = r["test_metrics"]
        summary_rows.append(
            {
                "model": r["model"],
                "block_idx": r["block_idx"],
                "best_epoch": r["best_epoch"],
                "epochs_ran": r["epochs_ran"],
                "val_mae": vm["mae"],
                "val_rmse": vm["rmse"],
                "val_r2": vm["r2"],
                "val_spearman": vm["spearman"],
                "val_pearson": vm["pearson"],
                "test_mae": tm["mae"],
                "test_rmse": tm["rmse"],
                "test_r2": tm["r2"],
                "test_spearman": tm["spearman"],
                "test_pearson": tm["pearson"],
            }
        )
    summary_path = config.training_summary_csv_path()
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    print(
        f"Step 4 completato in {time.perf_counter() - t_total:.2f}s: "
        f"salvati modelli in {config.MODELS_DIR} e riepilogo in {summary_path}."
    )
