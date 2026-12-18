import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    BOOTSTRAP_N_RESAMPLES,
    CLASSIFICATION_THRESHOLD,
    PLOT_DPI,
    RESULTS_DIR,
    SEED,
    TIMESTEPS,
    UNET_LAYER_METADATA,
    UNET_LAYER_ORDER,
    get_device,
)
from train_mlp import MLPClassifier, get_model_path, load_split_arrays

SUMMARY_COLUMNS: list[str] = [
    "layer",
    "timestep",
    "in_features",
    "best_epoch",
    "val_roc_auc",
    "test_roc_auc",
    "roc_auc_ci_low",
    "roc_auc_ci_high",
    "balanced_accuracy",
    "f1_score",
]

# Palette colorblind-safe coerente con plot_encoder_vs_decoder (blu=encoder, verde=mid, arancio=decoder).
LAYER_COLORS: dict[str, str] = {
    "down0": "#56B4E9",
    "down2": "#0072B2",
    "mid": "#009E73",
    "up1": "#E69F00",
    "up3": "#D55E00",
}


# Calcola l'intervallo di confidenza al 95% del ROC-AUC tramite bootstrap stratificato.
def stratified_bootstrap_roc_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = SEED,
):
    y_true_arr = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).reshape(-1)

    idx_neg = np.where(y_true_arr == 0)[0]
    idx_pos = np.where(y_true_arr == 1)[0]
    rng = np.random.default_rng(seed)
    scores = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        boot_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        boot_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        boot_idx = np.concatenate([boot_neg, boot_pos])
        scores[i] = roc_auc_score(y_true_arr[boot_idx], y_prob_arr[boot_idx])

    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


# Carica un modello MLP salvato e ne valuta le metriche sul test set senza leakage.
def evaluate_model(layer: str, timestep: int, device: torch.device):
    saved = torch.load(
        get_model_path(layer, timestep),
        map_location="cpu",
        weights_only=False,
    )
    x_test_np, y_test_np = load_split_arrays("test", layer, timestep)

    # Standardizza il test set esclusivamente con i parametri dello scaler salvato.
    scaler_mean = np.asarray(saved["scaler_mean"], dtype=np.float32)
    scaler_scale = np.asarray(saved["scaler_scale"], dtype=np.float32)
    safe_scale = np.where(scaler_scale == 0.0, 1.0, scaler_scale)
    x_test_scaled = ((x_test_np - scaler_mean) / safe_scale).astype(
        np.float32, copy=False
    )

    model = MLPClassifier(
        in_features=int(saved["in_features"]),
        hidden_dims=list(saved["hidden_dims"]),
        dropouts=list(saved["dropouts"]),
    )
    model.load_state_dict(saved["model_state_dict"])
    model = model.to(device=device, dtype=torch.float32)
    model.eval()

    x_tensor = torch.from_numpy(x_test_scaled).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        probs = model(x_tensor).reshape(-1).cpu().numpy()

    test_roc_auc = float(roc_auc_score(y_test_np, probs))
    fpr, tpr, _ = roc_curve(y_test_np, probs)
    ci_low, ci_high = stratified_bootstrap_roc_auc(y_test_np, probs)
    y_pred = (probs >= CLASSIFICATION_THRESHOLD).astype(int)

    if device.type == "mps":
        torch.mps.empty_cache()

    metrics = {
        "layer": layer,
        "timestep": int(timestep),
        "in_features": int(saved["in_features"]),
        "best_epoch": int(saved["best_epoch"]),
        "val_roc_auc": float(saved["best_val_roc_auc"]),
        "test_roc_auc": test_roc_auc,
        "roc_auc_ci_low": ci_low,
        "roc_auc_ci_high": ci_high,
        "balanced_accuracy": float(balanced_accuracy_score(y_test_np, y_pred)),
        "f1_score": float(f1_score(y_test_np, y_pred)),
    }
    roc_info = {"fpr": fpr, "tpr": tpr, "auc": test_roc_auc}
    return metrics, roc_info


# Genera la heatmap 5x3 del Test ROC-AUC per blocco U-Net e timestep.
def plot_heatmap_roc_auc(df: pd.DataFrame, output_path: Path):
    matrix = df.pivot(
        index="layer", columns="timestep", values="test_roc_auc"
    ).reindex(index=UNET_LAYER_ORDER, columns=TIMESTEPS)

    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    heatmap = sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        linewidths=0.8,
        linecolor="white",
        annot_kws={"size": 12, "weight": "bold"},
        cbar_kws={"label": "Test ROC-AUC"},
        ax=ax,
    )

    colorbar = heatmap.collections[0].colorbar
    colorbar.ax.set_ylabel("Test ROC-AUC", fontsize=12, labelpad=10)
    colorbar.ax.tick_params(labelsize=11)

    y_labels = []
    for layer in UNET_LAYER_ORDER:
        meta = UNET_LAYER_METADATA[layer]
        role = str(meta["role"])
        spatial_res = str(meta["spatial_res"]).replace("x", "×")
        y_labels.append(f"{layer} ({role}, {spatial_res})")

    x_labels = []
    for t in TIMESTEPS:
        x_labels.append(f"t = {t}")

    ax.set_title(
        "Test ROC-AUC Across U-Net Layers and Diffusion Timesteps",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Diffusion Timestep", fontsize=12, labelpad=8)
    ax.set_ylabel("U-Net Block (Role, Spatial Res)", fontsize=12, labelpad=10)
    ax.set_xticklabels(x_labels, fontsize=11.5)
    ax.set_yticklabels(y_labels, rotation=0, fontsize=11)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


# Genera la heatmap 5x3 della Test Balanced Accuracy (%) per blocco U-Net e timestep.
def plot_heatmap_accuracy(df: pd.DataFrame, output_path: Path):
    matrix = df.pivot(
        index="layer", columns="timestep", values="balanced_accuracy"
    ).reindex(index=UNET_LAYER_ORDER, columns=TIMESTEPS) * 100.0

    # Formatta le annotazioni di ciascuna cella in percentuale (es. 78.8%).
    annot_matrix = matrix.copy().astype(str)
    for row_label in matrix.index:
        for col_label in matrix.columns:
            value = float(matrix.loc[row_label, col_label])
            annot_matrix.loc[row_label, col_label] = f"{value:.1f}%"

    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    heatmap = sns.heatmap(
        matrix,
        annot=annot_matrix,
        fmt="",
        cmap="YlGnBu",
        linewidths=0.8,
        linecolor="white",
        annot_kws={"size": 12, "weight": "bold"},
        cbar_kws={"label": "Test Balanced Accuracy (%)"},
        ax=ax,
    )

    colorbar = heatmap.collections[0].colorbar
    colorbar.ax.set_ylabel("Test Balanced Accuracy (%)", fontsize=12, labelpad=10)
    colorbar.ax.tick_params(labelsize=11)

    y_labels = []
    for layer in UNET_LAYER_ORDER:
        meta = UNET_LAYER_METADATA[layer]
        role = str(meta["role"])
        spatial_res = str(meta["spatial_res"]).replace("x", "×")
        y_labels.append(f"{layer} ({role}, {spatial_res})")

    x_labels = []
    for t in TIMESTEPS:
        x_labels.append(f"t = {t}")

    ax.set_title(
        "Test Balanced Accuracy (%) Across U-Net Layers and Diffusion Timesteps",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Diffusion Timestep", fontsize=12, labelpad=8)
    ax.set_ylabel("U-Net Block (Role, Spatial Res)", fontsize=12, labelpad=10)
    ax.set_xticklabels(x_labels, fontsize=11.5)
    ax.set_yticklabels(y_labels, rotation=0, fontsize=11)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


# Confronta con barre raggruppate encoder, decoder e bottleneck al timestep migliore.
def plot_encoder_vs_decoder(df: pd.DataFrame, output_path: Path):
    best_t = TIMESTEPS[0]
    best_score = (-1.0, -1.0)
    for t in TIMESTEPS:
        t_scores = df.loc[df["timestep"] == t, "test_roc_auc"]
        candidate = (float(t_scores.max()), float(t_scores.mean()))
        if candidate > best_score:
            best_score = candidate
            best_t = t

    t_df = df[df["timestep"] == best_t].set_index("layer")

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.2, 5.8))

    group_centers = np.array([0.0, 1.0, 2.0])
    bar_width = 0.30
    groups = [
        (group_centers[:2] - bar_width / 2.0, ["down0", "down2"], "#0072B2", "Encoder (down0, down2)"),
        (group_centers[:2] + bar_width / 2.0, ["up3", "up1"], "#D55E00", "Decoder (up3, up1)"),
        (np.array([group_centers[2]]), ["mid"], "#009E73", "Bottleneck (mid)"),
    ]
    error_kw = {"elinewidth": 1.6, "ecolor": "#222222", "capthick": 1.6}

    all_x, all_scores, all_err_low, all_err_high = [], [], [], []
    for x_pos, layers, color, label in groups:
        scores = []
        err_low = []
        err_high = []
        for layer in layers:
            score = float(t_df.loc[layer, "test_roc_auc"])
            ci_low = float(t_df.loc[layer, "roc_auc_ci_low"])
            ci_high = float(t_df.loc[layer, "roc_auc_ci_high"])
            scores.append(score)
            err_low.append(max(0.0, score - ci_low))
            err_high.append(max(0.0, ci_high - score))

        ax.bar(
            x_pos,
            scores,
            width=bar_width,
            color=color,
            edgecolor="#1A1A1A",
            linewidth=0.7,
            yerr=[err_low, err_high],
            capsize=5,
            error_kw=error_kw,
            label=label,
            zorder=3,
        )
        all_x.extend(x_pos)
        all_scores.extend(scores)
        all_err_low.extend(err_low)
        all_err_high.extend(err_high)

    lower_bounds = []
    upper_bounds = []
    for score, el, eh in zip(all_scores, all_err_low, all_err_high):
        lower_bounds.append(score - el)
        upper_bounds.append(score + eh)
    min_val = min(lower_bounds)
    max_val = max(upper_bounds)
    y_bottom = max(0.0, min(0.5, float(np.floor((min_val - 0.05) * 20.0) / 20.0)))
    span = max(max_val - y_bottom, 0.15)

    for x_pos, score, eh in zip(all_x, all_scores, all_err_high):
        ax.text(
            x_pos,
            score + eh + 0.025 * span,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#1A1A1A",
        )

    ax.set_ylim(y_bottom, max_val + 0.18 * span)
    ax.set_xticks(group_centers)
    ax.set_xticklabels(
        ["32×32\n(down0 vs up3)", "8×8\n(down2 vs up1)", "4×4\n(mid)"],
        fontsize=11.5,
    )
    ax.tick_params(axis="y", labelsize=11)
    ax.set_xlabel("Spatial Resolution & Symmetric U-Net Blocks", fontsize=12, labelpad=8)
    ax.set_ylabel("Test ROC-AUC (with 95% Bootstrap CI)", fontsize=12, labelpad=8)
    ax.set_title(
        f"Encoder vs Decoder Feature Quality at Best Timestep t* = {best_t}",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        frameon=True,
        fontsize=10.5,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


# Genera una figura 1x3 con le curve ROC dei 5 layer U-Net per ciascun timestep.
def plot_roc_curves(roc_data: dict[tuple[int, str], dict], output_path: Path):
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(
        1,
        len(TIMESTEPS),
        figsize=(5.2 * len(TIMESTEPS), 5.3),
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    for idx, t in enumerate(TIMESTEPS):
        ax = axes[idx]
        # Ordina i layer per AUC decrescente per leggere subito la classifica in legenda.
        ranked_layers = sorted(
            UNET_LAYER_ORDER,
            key=lambda layer: roc_data[(t, layer)]["auc"],
            reverse=True,
        )
        best_layer = ranked_layers[0]

        for layer in ranked_layers:
            entry = roc_data[(t, layer)]
            fpr = entry["fpr"]
            tpr = entry["tpr"]
            auc_val = entry["auc"]
            color = LAYER_COLORS[layer]
            is_best = layer == best_layer

            if is_best:
                ax.fill_between(fpr, tpr, alpha=0.08, color=color, zorder=1)

            ax.plot(
                fpr,
                tpr,
                color=color,
                linewidth=2.6 if is_best else 1.7,
                alpha=1.0 if is_best else 0.80,
                label=f"{layer} (AUC = {auc_val:.3f})",
                zorder=4 if is_best else 3,
            )

        ax.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            linestyle="--",
            color="#888888",
            linewidth=1.1,
            alpha=0.8,
            label="Random (0.50)",
            zorder=2,
        )

        ax.set_title(f"t = {t}", fontsize=13.5, fontweight="bold", pad=10)
        ax.set_xlabel("False Positive Rate", fontsize=11.5, labelpad=6)
        if idx == 0:
            ax.set_ylabel("True Positive Rate", fontsize=11.5, labelpad=6)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelsize=10.5)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(linestyle=":", alpha=0.55, zorder=0)
        sns.despine(ax=ax)

        legend = ax.legend(
            loc="lower right",
            frameon=True,
            framealpha=0.92,
            edgecolor="#CCCCCC",
            fontsize=9.5,
        )
        # Evidenzia in grassetto il layer con AUC migliore nel pannello.
        legend.get_texts()[0].set_fontweight("bold")

    fig.suptitle(
        "Test ROC Curves Across U-Net Layers and Timesteps",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


# Valuta i 15 modelli salvati, salva il riepilogo CSV ed esporta i grafici.
if __name__ == "__main__":
    device = get_device()
    rows = []
    roc_data = {}
    for t in TIMESTEPS:
        for layer in UNET_LAYER_ORDER:
            row, roc_info = evaluate_model(layer=layer, timestep=t, device=device)
            rows.append(row)
            roc_data[(t, layer)] = roc_info

    df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    df = df.sort_values(by="test_roc_auc", ascending=False).reset_index(drop=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "metrics_summary.csv"
    df.to_csv(csv_path, index=False)

    print("\n=== Phase 4 Test Set Evaluation Summary ===")
    print(df.to_string(index=False, float_format="%.4f"))
    print(f"\nSaved metrics summary to: {csv_path}")

    heatmap_path = RESULTS_DIR / "heatmap_roc_auc.png"
    plot_heatmap_roc_auc(df, heatmap_path)
    print(f"Saved heatmap plot to: {heatmap_path}")

    acc_heatmap_path = RESULTS_DIR / "heatmap_accuracy.png"
    plot_heatmap_accuracy(df, acc_heatmap_path)
    print(f"Saved accuracy heatmap plot to: {acc_heatmap_path}")

    enc_dec_path = RESULTS_DIR / "encoder_vs_decoder.png"
    plot_encoder_vs_decoder(df, enc_dec_path)
    print(f"Saved encoder vs decoder plot to: {enc_dec_path}")

    roc_curves_path = RESULTS_DIR / "roc_curves.png"
    plot_roc_curves(roc_data, roc_curves_path)
    print(f"Saved ROC curves plot to: {roc_curves_path}")
