"""Phase 4: Test-set statistical evaluation and slide-ready visualization.

Loads all 15 trained U-Net ``(layer, timestep)`` MLP checkpoints, reconstructs
feature standardization strictly from each checkpoint's training statistics,
evaluates test-set ROC-AUC (with 1,000-resample stratified bootstrap 95% CIs),
balanced accuracy, and F1 score, and exports ``results/metrics_summary.csv``,
``results/heatmap_roc_auc.png``, and ``results/encoder_vs_decoder.png``.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
for _path in (PROJECT_ROOT, SRC_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from config import (  # noqa: E402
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

_train_mlp_module = importlib.import_module("03_train_mlp")
MLPClassifier = _train_mlp_module.MLPClassifier
get_checkpoint_path = _train_mlp_module.get_checkpoint_path
get_feature_path = _train_mlp_module.get_feature_path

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


def stratified_bootstrap_roc_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float]:
    """Compute a 95% confidence interval for ROC-AUC via stratified bootstrap.

    Resamples negative (``0``) and positive (``1``) indices separately with
    replacement to preserve the exact test-set class balance in every bootstrap
    replicate.
    """
    y_true_arr = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).reshape(-1)

    idx_neg = np.where(y_true_arr == 0)[0]
    idx_pos = np.where(y_true_arr == 1)[0]
    if len(idx_neg) == 0 or len(idx_pos) == 0:
        raise ValueError(
            "Both negative (0) and positive (1) samples are required for "
            "stratified bootstrap ROC-AUC computation."
        )

    rng = np.random.default_rng(seed)
    n_neg = len(idx_neg)
    n_pos = len(idx_pos)
    scores = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        boot_neg = rng.choice(idx_neg, size=n_neg, replace=True)
        boot_pos = rng.choice(idx_pos, size=n_pos, replace=True)
        boot_idx = np.concatenate([boot_neg, boot_pos])
        scores[i] = roc_auc_score(y_true_arr[boot_idx], y_prob_arr[boot_idx])

    ci_low = float(np.percentile(scores, 2.5))
    ci_high = float(np.percentile(scores, 97.5))
    return (ci_low, ci_high)


def evaluate_checkpoint(
    layer: str,
    timestep: int,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate a single trained MLP checkpoint on the held-out test split.

    Standardization parameters (``scaler_mean`` and ``scaler_scale``) are
    loaded exclusively from the checkpoint so no statistics are ever fit on the
    test set.
    """
    ckpt_path = Path(get_checkpoint_path(layer, timestep))
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found for layer='{layer}', timestep={timestep}: {ckpt_path}"
        )

    feat_path = Path(get_feature_path("test", layer, timestep))
    if not feat_path.is_file():
        raise FileNotFoundError(
            f"Test feature file not found for layer='{layer}', timestep={timestep}: {feat_path}"
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feat_data = torch.load(feat_path, map_location="cpu", weights_only=False)

    X_test_np = feat_data["X"].detach().cpu().numpy()
    y_test_np = feat_data["y"].detach().cpu().numpy().astype(int).reshape(-1)

    scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
    scaler_scale = np.asarray(ckpt["scaler_scale"], dtype=np.float64)
    safe_scale = np.where(scaler_scale == 0.0, 1.0, scaler_scale)
    X_test_scaled = (
        (X_test_np.astype(np.float64) - scaler_mean) / safe_scale
    ).astype(np.float32)

    in_features = int(ckpt["in_features"])
    hidden_dims = [int(d) for d in ckpt["hidden_dims"]]
    dropouts = [float(p) for p in ckpt["dropouts"]]
    model = MLPClassifier(
        in_features=in_features,
        hidden_dims=hidden_dims,
        dropouts=dropouts,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    X_tensor = torch.from_numpy(X_test_scaled).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        logits = model(X_tensor).reshape(-1)
        probs = torch.sigmoid(logits).cpu().numpy()

    test_roc_auc = float(roc_auc_score(y_test_np, probs))
    roc_auc_ci_low, roc_auc_ci_high = stratified_bootstrap_roc_auc(
        y_test_np,
        probs,
        n_resamples=BOOTSTRAP_N_RESAMPLES,
        seed=SEED,
    )
    y_pred = (probs >= CLASSIFICATION_THRESHOLD).astype(int)
    balanced_accuracy = float(balanced_accuracy_score(y_test_np, y_pred))
    f1 = float(f1_score(y_test_np, y_pred))

    return {
        "layer": str(ckpt.get("layer", layer)),
        "timestep": int(ckpt.get("timestep", timestep)),
        "in_features": in_features,
        "best_epoch": int(ckpt["best_epoch"]),
        "val_roc_auc": float(ckpt["best_val_roc_auc"]),
        "test_roc_auc": test_roc_auc,
        "roc_auc_ci_low": roc_auc_ci_low,
        "roc_auc_ci_high": roc_auc_ci_high,
        "balanced_accuracy": balanced_accuracy,
        "f1_score": f1,
    }


def _format_layer_label(layer: str) -> str:
    """Format a readable y-axis label using ``UNET_LAYER_METADATA``."""
    meta = UNET_LAYER_METADATA[layer]
    role = str(meta["role"])
    spatial_res = str(meta["spatial_res"]).replace("x", "×")
    return f"{layer} ({role}, {spatial_res})"


def plot_heatmap_roc_auc(df: pd.DataFrame, output_path: Path) -> None:
    """Plot a 5x3 U-Net layer-by-timestep Test ROC-AUC heatmap."""
    matrix = (
        df.pivot(index="layer", columns="timestep", values="test_roc_auc")
        .reindex(index=UNET_LAYER_ORDER, columns=TIMESTEPS)
    )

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
    if colorbar is not None:
        colorbar.ax.set_ylabel("Test ROC-AUC", fontsize=12, labelpad=10)
        colorbar.ax.tick_params(labelsize=11)

    y_labels = [_format_layer_label(layer) for layer in UNET_LAYER_ORDER]
    x_labels = [f"t = {t}" for t in TIMESTEPS]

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


def plot_encoder_vs_decoder(df: pd.DataFrame, output_path: Path) -> None:
    """Plot grouped bars comparing symmetric Encoder vs Decoder pairs at best ``t*``."""
    best_t = max(
        TIMESTEPS,
        key=lambda t: (
            float(df.loc[df["timestep"] == t, "test_roc_auc"].max()),
            float(df.loc[df["timestep"] == t, "test_roc_auc"].mean()),
        ),
    )

    t_df = df[df["timestep"] == best_t].set_index("layer")

    def _stats(layer: str) -> tuple[float, float, float]:
        row = t_df.loc[layer]
        score = float(row["test_roc_auc"])
        ci_low = float(row["roc_auc_ci_low"])
        ci_high = float(row["roc_auc_ci_high"])
        err_low = max(0.0, score - ci_low)
        err_high = max(0.0, ci_high - score)
        return score, err_low, err_high

    enc_layers = ["down0", "down2"]
    dec_layers = ["up3", "up1"]
    mid_layer = "mid"

    enc_scores, enc_err_low, enc_err_high = zip(*[_stats(l) for l in enc_layers])
    dec_scores, dec_err_low, dec_err_high = zip(*[_stats(l) for l in dec_layers])
    mid_score, mid_err_low, mid_err_high = _stats(mid_layer)

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.2, 5.8))

    group_centers = np.array([0.0, 1.0, 2.0])
    bar_width = 0.30

    enc_x = group_centers[:2] - bar_width / 2.0
    dec_x = group_centers[:2] + bar_width / 2.0
    mid_x = np.array([group_centers[2]])

    error_kw = {"elinewidth": 1.6, "ecolor": "#222222", "capthick": 1.6}

    ax.bar(
        enc_x,
        enc_scores,
        width=bar_width,
        color="#0072B2",
        edgecolor="#1A1A1A",
        linewidth=0.7,
        yerr=[enc_err_low, enc_err_high],
        capsize=5,
        error_kw=error_kw,
        label="Encoder (down0, down2)",
        zorder=3,
    )
    ax.bar(
        dec_x,
        dec_scores,
        width=bar_width,
        color="#D55E00",
        edgecolor="#1A1A1A",
        linewidth=0.7,
        yerr=[dec_err_low, dec_err_high],
        capsize=5,
        error_kw=error_kw,
        label="Decoder (up3, up1)",
        zorder=3,
    )
    ax.bar(
        mid_x,
        [mid_score],
        width=bar_width,
        color="#009E73",
        edgecolor="#1A1A1A",
        linewidth=0.7,
        yerr=[[mid_err_low], [mid_err_high]],
        capsize=5,
        error_kw=error_kw,
        label="Bottleneck (mid)",
        zorder=3,
    )

    all_scores = list(enc_scores) + list(dec_scores) + [mid_score]
    all_err_low = list(enc_err_low) + list(dec_err_low) + [mid_err_low]
    all_err_high = list(enc_err_high) + list(dec_err_high) + [mid_err_high]
    all_x = list(enc_x) + list(dec_x) + list(mid_x)

    min_val = min(s - el for s, el in zip(all_scores, all_err_low))
    max_val = max(s + eh for s, eh in zip(all_scores, all_err_high))

    y_bottom = max(0.0, min(0.5, float(np.floor((min_val - 0.05) * 20.0) / 20.0)))
    span = max(max_val - y_bottom, 0.15)
    text_offset = 0.025 * span
    y_top = max_val + 0.18 * span

    for x_pos, score, eh in zip(all_x, all_scores, all_err_high):
        ax.text(
            x_pos,
            score + eh + text_offset,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#1A1A1A",
        )

    ax.set_ylim(y_bottom, y_top)
    ax.set_xticks(group_centers)
    ax.set_xticklabels(
        [
            "32×32\n(down0 vs up3)",
            "8×8\n(down2 vs up1)",
            "4×4\n(mid)",
        ],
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


def main() -> None:
    """Evaluate all 15 trained U-Net probes on the test set and generate summary outputs."""
    device = get_device()
    experiments: list[tuple[str, int]] = [
        (layer, t) for t in TIMESTEPS for layer in UNET_LAYER_ORDER
    ]

    rows: list[dict[str, object]] = [
        evaluate_checkpoint(layer=layer, timestep=timestep, device=device)
        for layer, timestep in experiments
    ]

    df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    df = df.sort_values(by="test_roc_auc", ascending=False).reset_index(drop=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "metrics_summary.csv"
    df.to_csv(csv_path, index=False)

    print("\n=== Phase 4 Test Set Evaluation Summary ===")
    print(df.to_string(index=False, float_format=lambda val: f"{val:.4f}"))
    print(f"\nSaved metrics summary to: {csv_path}")

    heatmap_path = RESULTS_DIR / "heatmap_roc_auc.png"
    plot_heatmap_roc_auc(df, heatmap_path)
    print(f"Saved heatmap plot to: {heatmap_path}")

    enc_dec_path = RESULTS_DIR / "encoder_vs_decoder.png"
    plot_encoder_vs_decoder(df, enc_dec_path)
    print(f"Saved encoder vs decoder plot to: {enc_dec_path}")


if __name__ == "__main__":
    main()
