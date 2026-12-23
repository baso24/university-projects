"""Step 5 (Stage 4): Test evaluation, 95% Bootstrap CIs, paired tests, and publication plots.

Loads Step 4 predictions (`results/predictions_block_{5,12,23}.csv`), training
histories (`results/history_block_{5,12,23}.csv`), and `artifacts/manifest.csv`.
All plot titles, axis labels, legends, and CSV/Markdown tables are strictly in English.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import sanity_checks

# Publication-ready matplotlib styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

MODEL_COLORS = {
    "MeanBaseline": "#7F8C8D",
    "Block 5": "#1F77B4",
    "Block 12": "#FF7F0E",
    "Block 23": "#2CA02C",
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute point estimates for MAE, RMSE, R^2, Spearman rho, and Pearson r."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    if np.std(y_pred) == 0.0 or np.std(y_true) == 0.0:
        rho = float("nan")
        r = float("nan")
    else:
        rho = float(spearmanr(y_true, y_pred).statistic)
        r = float(pearsonr(y_true, y_pred).statistic)

    return {"mae": mae, "rmse": rmse, "r2": r2, "spearman": rho, "pearson": r}


def bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    boot_indices: np.ndarray,
) -> dict[str, tuple[float, float, float]]:
    """Compute point estimate and 95% percentile Bootstrap CI using shared indices."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    point = compute_metrics(y_true, y_pred)

    is_constant = np.std(y_pred) == 0.0
    n_boot = boot_indices.shape[0]
    boot_arrays = {k: np.empty(n_boot, dtype=np.float64) for k in point}

    for b in range(n_boot):
        idx = boot_indices[b]
        yt = y_true[idx]
        yp = y_pred[idx]
        err = yp - yt
        boot_arrays["mae"][b] = np.mean(np.abs(err))
        boot_arrays["rmse"][b] = np.sqrt(np.mean(err * err))
        ss_res = np.sum(err * err)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        boot_arrays["r2"][b] = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

        if is_constant or np.std(yp) == 0.0 or np.std(yt) == 0.0:
            boot_arrays["spearman"][b] = float("nan")
            boot_arrays["pearson"][b] = float("nan")
        else:
            boot_arrays["spearman"][b] = spearmanr(yt, yp).statistic
            boot_arrays["pearson"][b] = pearsonr(yt, yp).statistic

    results: dict[str, tuple[float, float, float]] = {}
    for k, est in point.items():
        if np.isnan(est):
            results[k] = (float("nan"), float("nan"), float("nan"))
        else:
            valid_vals = boot_arrays[k][np.isfinite(boot_arrays[k])]
            lo, hi = np.percentile(valid_vals, [2.5, 97.5])
            results[k] = (est, float(lo), float(hi))
    return results


def paired_bootstrap_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    boot_indices: np.ndarray,
    metric: str,
) -> dict[str, float | bool]:
    """Paired bootstrap test for metric(A) - metric(B) on identical resamples."""
    y_true = np.asarray(y_true, dtype=np.float64)
    pred_a = np.asarray(pred_a, dtype=np.float64)
    pred_b = np.asarray(pred_b, dtype=np.float64)

    def _eval(yt: np.ndarray, yp: np.ndarray) -> float:
        err = yp - yt
        if metric == "mae":
            return float(np.mean(np.abs(err)))
        if metric == "rmse":
            return float(np.sqrt(np.mean(err * err)))
        raise ValueError(f"Unsupported paired bootstrap metric: {metric}")

    val_a = _eval(y_true, pred_a)
    val_b = _eval(y_true, pred_b)
    point_diff = val_a - val_b

    n_boot = boot_indices.shape[0]
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = boot_indices[b]
        yt = y_true[idx]
        diffs[b] = _eval(yt, pred_a[idx]) - _eval(yt, pred_b[idx])

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # Finite-sample empirical two-sided p-value
    n_le = int(np.sum(diffs <= 0.0))
    n_ge = int(np.sum(diffs >= 0.0))
    p_two_sided = min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (n_boot + 1))
    significant_95 = bool((ci_high < 0.0) or (ci_low > 0.0))

    return {
        "val_a": val_a,
        "val_b": val_b,
        "diff": point_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value_two_sided": float(p_two_sided),
        "significant_95": significant_95,
    }


def load_step4_artifacts() -> tuple[pd.DataFrame, dict[int, pd.DataFrame], dict[int, pd.DataFrame]]:
    """Load manifest, Step 4 prediction CSVs, and Step 4 training histories."""
    if not config.MANIFEST_CSV.is_file():
        raise FileNotFoundError(f"Manifest not found: {config.MANIFEST_CSV}")
    manifest_df = pd.read_csv(config.MANIFEST_CSV)

    preds_by_block: dict[int, pd.DataFrame] = {}
    history_by_block: dict[int, pd.DataFrame] = {}

    for b in config.TRANSFORMER_BLOCKS:
        p_path = config.predictions_csv_path(b, dry_run=False)
        h_path = config.history_csv_path(b, dry_run=False)
        if not p_path.is_file():
            raise FileNotFoundError(f"Missing predictions file: {p_path}. Run Step 4 first.")
        if not h_path.is_file():
            raise FileNotFoundError(f"Missing history file: {h_path}. Run Step 4 first.")
        preds_by_block[b] = pd.read_csv(p_path)
        history_by_block[b] = pd.read_csv(h_path)

    return manifest_df, preds_by_block, history_by_block


def plot_learning_curves(history_by_block: dict[int, pd.DataFrame], out_path: Path) -> None:
    """Plot Train vs Validation loss and Validation MAE with best_epoch marker for all 3 blocks."""
    blocks = list(config.TRANSFORMER_BLOCKS)
    fig, axes = plt.subplots(2, len(blocks), figsize=(13.5, 6.8), sharex=False, sharey="row")

    for col_idx, b in enumerate(blocks):
        hist = history_by_block[b]
        epochs = hist["epoch"].to_numpy()
        best_idx = int(hist["val_mae"].idxmin())
        best_epoch = int(hist.loc[best_idx, "epoch"])
        best_val_mae = float(hist.loc[best_idx, "val_mae"])
        label_name = f"Block {b}"
        color = MODEL_COLORS[label_name]

        # Top row: Train vs Val Loss
        ax_loss = axes[0, col_idx]
        ax_loss.plot(epochs, hist["train_loss"], label="Train Loss", color="#34495E", linewidth=1.8)
        ax_loss.plot(epochs, hist["val_loss"], label="Validation Loss", color=color, linewidth=2.0)
        ax_loss.axvline(best_epoch, color="#C0392B", linestyle="--", linewidth=1.3, label=f"Best Epoch ({best_epoch})")
        ax_loss.set_title(f"MMDiT-X {label_name} — Huber Loss")
        ax_loss.set_xlabel("Epoch")
        if col_idx == 0:
            ax_loss.set_ylabel("Smooth L1 Loss")
        ax_loss.legend(frameon=True, facecolor="white", framealpha=0.9)

        # Bottom row: Validation MAE
        ax_mae = axes[1, col_idx]
        ax_mae.plot(epochs, hist["val_mae"], label="Validation MAE", color=color, linewidth=2.0)
        ax_mae.axvline(best_epoch, color="#C0392B", linestyle="--", linewidth=1.3)
        ax_mae.scatter([best_epoch], [best_val_mae], color="#C0392B", zorder=5, s=36)
        ax_mae.annotate(
            f"Best: {best_val_mae:.3f}\n(ep {best_epoch})",
            xy=(best_epoch, best_val_mae),
            xytext=(8, 12),
            textcoords="offset points",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#C0392B", alpha=0.9),
        )
        ax_mae.set_title(f"MMDiT-X {label_name} — Validation MAE")
        ax_mae.set_xlabel("Epoch")
        if col_idx == 0:
            ax_mae.set_ylabel("MAE (7-Point Score)")

    fig.suptitle("Training & Validation Learning Curves Across SD 3.5 MMDiT-X Depths", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_depth_comparison(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Test Set comparison (MAE, RMSE, R^2, Spearman/Pearson) with 95% Bootstrap CIs."""
    test_raw = metrics_df[
        (metrics_df["split"] == "test") & (metrics_df["prediction_mode"] == "raw")
    ].copy()
    model_order = ["MeanBaseline", "Block 5", "Block 12", "Block 23"]
    test_raw["model"] = pd.Categorical(test_raw["model"], categories=model_order, ordered=True)
    test_raw = test_raw.sort_values("model")

    x = np.arange(len(model_order))
    colors = [MODEL_COLORS[m] for m in model_order]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))

    # Helper for single-metric bar chart with 95% CI
    def _bar_panel(ax, metric: str, title: str, ylabel: str, y_zero_line: bool = False):
        vals = test_raw[metric].to_numpy(dtype=np.float64)
        lo = test_raw[f"{metric}_ci_low"].to_numpy(dtype=np.float64)
        hi = test_raw[f"{metric}_ci_high"].to_numpy(dtype=np.float64)
        yerr = np.vstack([vals - lo, hi - vals])

        bars = ax.bar(x, vals, width=0.58, color=colors, edgecolor="black", linewidth=0.7, alpha=0.9)
        ax.errorbar(x, vals, yerr=yerr, fmt="none", ecolor="black", elinewidth=1.4, capsize=5, zorder=5)
        ax.set_xticks(x)
        ax.set_xticklabels(model_order)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if y_zero_line:
            ax.axhline(0.0, color="black", linewidth=0.9, linestyle="-")

        span = max(0.25, float(np.max(hi) - np.min(lo)))
        for bar, v, h in zip(bars, vals, hi):
            offset = 0.04 * span
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + offset,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_ylim(min(0.0, float(np.min(lo)) - 0.12 * span), float(np.max(hi)) + 0.18 * span)

    _bar_panel(axes[0, 0], "mae", "Test Set MAE (Lower is Better)", "MAE (7-Point Score)")
    _bar_panel(axes[0, 1], "rmse", "Test Set RMSE (Lower is Better)", "RMSE (7-Point Score)")
    _bar_panel(axes[1, 0], "r2", "Test Set $R^2$ (Higher is Better)", "$R^2$", y_zero_line=True)

    # Panel D: Spearman rho & Pearson r for the 3 MLP blocks
    ax_corr = axes[1, 1]
    mlp_df = test_raw[test_raw["model"] != "MeanBaseline"].copy()
    mlp_names = mlp_df["model"].astype(str).tolist()
    xm = np.arange(len(mlp_names))
    w = 0.34

    rho_v = mlp_df["spearman"].to_numpy(dtype=np.float64)
    rho_lo = mlp_df["spearman_ci_low"].to_numpy(dtype=np.float64)
    rho_hi = mlp_df["spearman_ci_high"].to_numpy(dtype=np.float64)

    r_v = mlp_df["pearson"].to_numpy(dtype=np.float64)
    r_lo = mlp_df["pearson_ci_low"].to_numpy(dtype=np.float64)
    r_hi = mlp_df["pearson_ci_high"].to_numpy(dtype=np.float64)

    b1 = ax_corr.bar(xm - w / 2, rho_v, width=w, color="#2980B9", edgecolor="black", linewidth=0.7, label="Spearman $\\rho$")
    ax_corr.errorbar(
        xm - w / 2, rho_v, yerr=np.vstack([rho_v - rho_lo, rho_hi - rho_v]),
        fmt="none", ecolor="black", elinewidth=1.3, capsize=4, zorder=5,
    )
    b2 = ax_corr.bar(xm + w / 2, r_v, width=w, color="#16A085", edgecolor="black", linewidth=0.7, label="Pearson $r$")
    ax_corr.errorbar(
        xm + w / 2, r_v, yerr=np.vstack([r_v - r_lo, r_hi - r_v]),
        fmt="none", ecolor="black", elinewidth=1.3, capsize=4, zorder=5,
    )

    for bar, v, h in zip(b1, rho_v, rho_hi):
        ax_corr.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, v, h in zip(b2, r_v, r_hi):
        ax_corr.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_corr.set_xticks(xm)
    ax_corr.set_xticklabels(mlp_names)
    ax_corr.set_ylim(0.0, min(1.0, float(max(rho_hi.max(), r_hi.max())) + 0.14))
    ax_corr.set_title("Test Set Rank & Linear Correlations (Higher is Better)")
    ax_corr.set_ylabel("Correlation Coefficient")
    ax_corr.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle(
        f"Test Set Performance Comparison with 95% Bootstrap CI (n={config.BOOTSTRAP_RESAMPLES})",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_pred_vs_true(
    preds_by_block: dict[int, pd.DataFrame],
    metrics_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot 3-panel Predicted vs. True scatter plots on Test Set with horizontal jitter."""
    blocks = list(config.TRANSFORMER_BLOCKS)
    rng = np.random.default_rng(config.SEED)
    fig, axes = plt.subplots(1, len(blocks), figsize=(14.0, 4.7), sharex=True, sharey=True)

    for idx, b in enumerate(blocks):
        ax = axes[idx]
        sub = preds_by_block[b]
        test_sub = sub[sub["split"] == "test"]
        y_true = test_sub["y_true"].to_numpy(dtype=np.float64)
        y_pred = test_sub["y_pred_raw"].to_numpy(dtype=np.float64)

        jitter = rng.uniform(-0.16, 0.16, size=len(y_true))
        label_name = f"Block {b}"
        color = MODEL_COLORS[label_name]

        ax.scatter(
            y_true + jitter,
            y_pred,
            alpha=0.52,
            s=22,
            color=color,
            edgecolors="white",
            linewidths=0.35,
            label="Test lesions (n=395)",
        )
        ax.plot([0, 10], [0, 10], color="#2C3E50", linestyle="--", linewidth=1.4, label="Ideal ($y = x$)")
        ax.axvline(
            config.CLINICAL_SCORE_THRESHOLD,
            color="#C0392B",
            linestyle=":",
            linewidth=1.5,
            label="Clinical Threshold ($x = 3$)",
        )

        m_row = metrics_df[
            (metrics_df["model"] == label_name)
            & (metrics_df["split"] == "test")
            & (metrics_df["prediction_mode"] == "raw")
        ].iloc[0]

        box_text = (
            f"MAE = {m_row['mae']:.3f}\n"
            f"RMSE = {m_row['rmse']:.3f}\n"
            f"$R^2$ = {m_row['r2']:.3f}\n"
            f"Pearson $r$ = {m_row['pearson']:.3f}\n"
            f"Spearman $\\rho$ = {m_row['spearman']:.3f}"
        )
        ax.text(
            0.04,
            0.96,
            box_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BDC3C7", alpha=0.92),
        )

        ax.set_title(f"MMDiT-X {label_name}")
        ax.set_xlabel("True Seven-Point Score (jittered)")
        if idx == 0:
            ax.set_ylabel("Predicted Seven-Point Score (Raw)")
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-0.5, 10.5)
        ax.set_xticks(range(0, 11, 2))
        ax.set_yticks(range(0, 11, 2))
        ax.set_aspect("equal", adjustable="box")
        if idx == 2:
            ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2)

    fig.suptitle("Predicted vs. True Seven-Point Score on Test Set (n=395)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_residuals_analysis(
    preds_by_block: dict[int, pd.DataFrame],
    subgroup_df: pd.DataFrame,
    best_block: int,
    out_path: Path,
) -> None:
    """Plot residual distributions, clinical subgroup MAE, and residuals by true score."""
    fig = plt.figure(figsize=(13.0, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.34, wspace=0.26)

    ax_hist = fig.add_subplot(gs[0, 0])
    ax_sub = fig.add_subplot(gs[0, 1])
    ax_box = fig.add_subplot(gs[1, :])

    # Panel A: Residual distribution (y_pred - y_true) across blocks
    bins = np.linspace(-7.5, 5.5, 27)
    for b in config.TRANSFORMER_BLOCKS:
        sub = preds_by_block[b]
        test_sub = sub[sub["split"] == "test"]
        res = test_sub["y_pred_raw"].to_numpy() - test_sub["y_true"].to_numpy()
        label_name = f"Block {b}"
        ax_hist.hist(
            res,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.0,
            color=MODEL_COLORS[label_name],
            label=f"{label_name} (mean={res.mean():+.2f}, std={res.std():.2f})",
        )
    ax_hist.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax_hist.set_title("Test Residual Distribution ($\\hat{y} - y$)")
    ax_hist.set_xlabel("Residual ($\\hat{y} - y$)")
    ax_hist.set_ylabel("Density")
    ax_hist.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.3)

    # Panel B: Clinical subgroup MAE (score < 3 vs score >= 3)
    sub_raw = subgroup_df[subgroup_df["prediction_mode"] == "raw"].copy()
    model_order = ["MeanBaseline", "Block 5", "Block 12", "Block 23"]
    low_vals = [
        float(sub_raw[(sub_raw["model"] == m) & (sub_raw["subgroup"] == "Low Risk (score < 3)")]["mae"].iloc[0])
        for m in model_order
    ]
    high_vals = [
        float(sub_raw[(sub_raw["model"] == m) & (sub_raw["subgroup"] == "High Risk (score >= 3)")]["mae"].iloc[0])
        for m in model_order
    ]
    x = np.arange(len(model_order))
    w = 0.36
    b_low = ax_sub.bar(x - w / 2, low_vals, width=w, color="#3498DB", edgecolor="black", linewidth=0.7, label="Low Risk (score < 3, n=246)")
    b_high = ax_sub.bar(x + w / 2, high_vals, width=w, color="#E74C3C", edgecolor="black", linewidth=0.7, label="High Risk (score >= 3, n=149)")
    for bar, v in zip(b_low, low_vals):
        ax_sub.text(bar.get_x() + bar.get_width() / 2.0, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, v in zip(b_high, high_vals):
        ax_sub.text(bar.get_x() + bar.get_width() / 2.0, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_sub.set_xticks(x)
    ax_sub.set_xticklabels(model_order)
    ax_sub.set_ylim(0.0, max(high_vals) + 0.55)
    ax_sub.set_title("Test MAE by Clinical Risk Subgroup")
    ax_sub.set_ylabel("MAE (7-Point Score)")
    ax_sub.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.3)

    # Panel C: Boxplot of residuals by true score for Best Block + mean residual curves for all 3 blocks
    best_test = preds_by_block[best_block]
    best_test = best_test[best_test["split"] == "test"]
    unique_scores = sorted(best_test["y_true"].astype(int).unique().tolist())

    grouped_res = [
        (
            best_test.loc[best_test["y_true"].astype(int) == s, "y_pred_raw"].to_numpy()
            - best_test.loc[best_test["y_true"].astype(int) == s, "y_true"].to_numpy()
        )
        for s in unique_scores
    ]
    bp = ax_box.boxplot(
        grouped_res,
        positions=unique_scores,
        widths=0.48,
        patch_artist=True,
        showfliers=True,
        flierprops=dict(marker="o", markersize=3.5, alpha=0.45, markerfacecolor="#7F8C8D"),
        medianprops=dict(color="black", linewidth=1.4),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(MODEL_COLORS[f"Block {best_block}"])
        patch.set_alpha(0.32)

    for b in config.TRANSFORMER_BLOCKS:
        ts = preds_by_block[b]
        ts = ts[ts["split"] == "test"]
        means = [
            float(
                (
                    ts.loc[ts["y_true"].astype(int) == s, "y_pred_raw"].to_numpy()
                    - ts.loc[ts["y_true"].astype(int) == s, "y_true"].to_numpy()
                ).mean()
            )
            for s in unique_scores
        ]
        label_name = f"Block {b}"
        ax_box.plot(
            unique_scores,
            means,
            marker="o",
            linewidth=2.0,
            markersize=5,
            color=MODEL_COLORS[label_name],
            label=f"{label_name} Mean Residual",
        )

    ax_box.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Zero Error ($\\hat{y} = y$)")
    ax_box.axvline(
        config.CLINICAL_SCORE_THRESHOLD - 0.5,
        color="#C0392B",
        linestyle=":",
        linewidth=1.5,
        label="Clinical Threshold ($\\geq 3$)",
    )
    counts = [int((best_test["y_true"].astype(int) == s).sum()) for s in unique_scores]
    ax_box.set_xticks(unique_scores)
    ax_box.set_xticklabels([f"{s}\n(n={c})" for s, c in zip(unique_scores, counts)])
    ax_box.set_title(
        f"Residuals ($\\hat{{y}} - y$) by True Seven-Point Score "
        f"(Boxplots: Best Model Block {best_block}; Lines: All Blocks Mean)"
    )
    ax_box.set_xlabel("True Seven-Point Score (Test Set sample count)")
    ax_box.set_ylabel("Residual ($\\hat{y} - y$)")
    ax_box.legend(loc="lower left", ncol=3, frameon=True, facecolor="white", framealpha=0.9, fontsize=8.3)

    fig.suptitle("Residual & Clinical Error Analysis on Test Set (n=395)", y=0.99)
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    metrics_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    best_block: int,
    out_path: Path,
) -> None:
    """Write a clean English Markdown summary report ready for academic reporting."""

    def _fmt_ci(est: float, lo: float, hi: float) -> str:
        if np.isnan(est):
            return "n/a"
        return f"{est:.4f} [{lo:.4f}, {hi:.4f}]"

    lines = [
        "# Evaluation Report — Derm7pt 7-Point Score Regression (SD 3.5 Medium)",
        "",
        f"- **Bootstrap Resamples:** {config.BOOTSTRAP_RESAMPLES} (95% percentile CI, seed={config.SEED})",
        f"- **Best Model on Test Set (lowest raw MAE):** `Block {best_block}`",
        "",
        "## 1. Test Set Performance (Raw Predictions, 95% Bootstrap CI)",
        "",
        "| Model | MAE (95% CI) | RMSE (95% CI) | $R^2$ (95% CI) | Spearman $\\rho$ (95% CI) | Pearson $r$ (95% CI) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    test_raw = metrics_df[(metrics_df["split"] == "test") & (metrics_df["prediction_mode"] == "raw")]
    for row in test_raw.itertuples(index=False):
        lines.append(
            f"| {row.model} | "
            f"{_fmt_ci(row.mae, row.mae_ci_low, row.mae_ci_high)} | "
            f"{_fmt_ci(row.rmse, row.rmse_ci_low, row.rmse_ci_high)} | "
            f"{_fmt_ci(row.r2, row.r2_ci_low, row.r2_ci_high)} | "
            f"{_fmt_ci(row.spearman, row.spearman_ci_low, row.spearman_ci_high)} | "
            f"{_fmt_ci(row.pearson, row.pearson_ci_low, row.pearson_ci_high)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Test Set Performance (Clipped to [0, 10], 95% Bootstrap CI)",
            "",
            "| Model | MAE (95% CI) | RMSE (95% CI) | $R^2$ (95% CI) | Spearman $\\rho$ (95% CI) | Pearson $r$ (95% CI) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    test_clip = metrics_df[(metrics_df["split"] == "test") & (metrics_df["prediction_mode"] == "clipped")]
    for row in test_clip.itertuples(index=False):
        lines.append(
            f"| {row.model} | "
            f"{_fmt_ci(row.mae, row.mae_ci_low, row.mae_ci_high)} | "
            f"{_fmt_ci(row.rmse, row.rmse_ci_low, row.rmse_ci_high)} | "
            f"{_fmt_ci(row.r2, row.r2_ci_low, row.r2_ci_high)} | "
            f"{_fmt_ci(row.spearman, row.spearman_ci_low, row.spearman_ci_high)} | "
            f"{_fmt_ci(row.pearson, row.pearson_ci_low, row.pearson_ci_high)} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Paired Bootstrap Significance Tests (Test Set, Raw: Block {best_block} vs. Others)",
            "",
            "| Comparison | Metric | Diff (A - B) | 95% CI of Diff | Two-sided p-value | Significant (95%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    paired_raw = paired_df[paired_df["prediction_mode"] == "raw"]
    for row in paired_raw.itertuples(index=False):
        sig = "Yes" if bool(row.significant_95) else "No"
        lines.append(
            f"| {row.model_a} vs {row.model_b} | {row.metric.upper()} | "
            f"{row.diff:+.4f} | [{row.ci_low:+.4f}, {row.ci_high:+.4f}] | "
            f"{row.p_value_two_sided:.4f} | {sig} |"
        )

    lines.extend(
        [
            "",
            "## 4. Clinical Risk Subgroup Analysis (Test Set, Raw Predictions)",
            "",
            "| Model | Subgroup | N | MAE | RMSE | Mean Residual ($\\hat{y} - y$) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    sub_raw = subgroup_df[subgroup_df["prediction_mode"] == "raw"]
    for row in sub_raw.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.subgroup} | {int(row.n)} | "
            f"{row.mae:.4f} | {row.rmse:.4f} | {row.mean_residual:+.4f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_terminal_summary(
    metrics_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
) -> None:
    """Print complete evaluation tables with 95% Bootstrap CIs and paired tests."""

    def _fmt(est: float, lo: float, hi: float) -> str:
        if np.isnan(est):
            return "          n/a          "
        return f"{est:.4f} [{lo:.4f},{hi:.4f}]"

    for mode in ("raw", "clipped"):
        print(f"\n=== Test Set Evaluation ({mode.upper()} predictions, 95% Bootstrap CI, n={config.BOOTSTRAP_RESAMPLES}) ===")
        sub = metrics_df[(metrics_df["split"] == "test") & (metrics_df["prediction_mode"] == mode)]
        header = (
            f"{'Model':<13} | {'MAE (95% CI)':<23} | {'RMSE (95% CI)':<23} | "
            f"{'R2 (95% CI)':<23} | {'Spearman (95% CI)':<23} | {'Pearson (95% CI)':<23}"
        )
        print(header)
        print("-" * len(header))
        for r in sub.itertuples(index=False):
            print(
                f"{r.model:<13} | {_fmt(r.mae, r.mae_ci_low, r.mae_ci_high):<23} | "
                f"{_fmt(r.rmse, r.rmse_ci_low, r.rmse_ci_high):<23} | "
                f"{_fmt(r.r2, r.r2_ci_low, r.r2_ci_high):<23} | "
                f"{_fmt(r.spearman, r.spearman_ci_low, r.spearman_ci_high):<23} | "
                f"{_fmt(r.pearson, r.pearson_ci_low, r.pearson_ci_high):<23}"
            )

    print("\n=== Validation vs. Test Point Comparison (RAW predictions) ===")
    val_raw = metrics_df[(metrics_df["split"] == "val") & (metrics_df["prediction_mode"] == "raw")].set_index("model")
    tst_raw = metrics_df[(metrics_df["split"] == "test") & (metrics_df["prediction_mode"] == "raw")].set_index("model")
    for m in ("MeanBaseline", "Block 5", "Block 12", "Block 23"):
        print(
            f"  {m:<13} | Val MAE={val_raw.loc[m, 'mae']:.4f}, RMSE={val_raw.loc[m, 'rmse']:.4f}, R2={val_raw.loc[m, 'r2']:.4f} | "
            f"Test MAE={tst_raw.loc[m, 'mae']:.4f}, RMSE={tst_raw.loc[m, 'rmse']:.4f}, R2={tst_raw.loc[m, 'r2']:.4f}"
        )

    print("\n=== Paired Bootstrap Significance Tests (Test Set, RAW predictions) ===")
    p_raw = paired_df[paired_df["prediction_mode"] == "raw"]
    for r in p_raw.itertuples(index=False):
        sig = "SIGNIFICANT (95%)" if bool(r.significant_95) else "not significant"
        print(
            f"  {r.model_a} vs {r.model_b:<12} | {r.metric.upper():<4} | "
            f"diff={r.diff:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}] | "
            f"p={r.p_value_two_sided:.4f} ({sig})"
        )

    print("\n=== Clinical Risk Subgroup Analysis (Test Set, RAW predictions) ===")
    s_raw = subgroup_df[subgroup_df["prediction_mode"] == "raw"]
    for r in s_raw.itertuples(index=False):
        print(
            f"  {r.model:<13} | {r.subgroup:<24} (n={int(r.n):3d}) | "
            f"MAE={r.mae:.4f}, RMSE={r.rmse:.4f}, mean_res={r.mean_residual:+.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 4: Evaluate Step 4 MLP regressors with 95% Bootstrap CIs and generate plots."
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=config.BOOTSTRAP_RESAMPLES,
        help=f"Number of bootstrap resamples (default: {config.BOOTSTRAP_RESAMPLES}).",
    )
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    n_boot = int(args.n_bootstrap)

    config.ensure_output_dirs()
    manifest_df, preds_by_block, history_by_block = load_step4_artifacts()

    # Reference MeanBaseline prediction computed strictly from y_train
    y_train_mean = float(
        manifest_df.loc[manifest_df["split"] == "train", config.TARGET_COL].astype(np.float64).mean()
    )

    # Build aligned prediction dicts per split and mode
    ref_df = preds_by_block[config.TRANSFORMER_BLOCKS[0]]
    split_targets: dict[str, np.ndarray] = {}
    split_preds: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for split_name in ("val", "test"):
        y_true = ref_df.loc[ref_df["split"] == split_name, "y_true"].to_numpy(dtype=np.float64)
        split_targets[split_name] = y_true
        baseline_arr = np.full_like(y_true, fill_value=y_train_mean)
        baseline_clipped = np.clip(baseline_arr, 0.0, 10.0)

        split_preds[split_name] = {
            "raw": {"MeanBaseline": baseline_arr},
            "clipped": {"MeanBaseline": baseline_clipped},
        }
        for b in config.TRANSFORMER_BLOCKS:
            sub = preds_by_block[b]
            sub_split = sub[sub["split"] == split_name]
            split_preds[split_name]["raw"][f"Block {b}"] = sub_split["y_pred_raw"].to_numpy(dtype=np.float64)
            split_preds[split_name]["clipped"][f"Block {b}"] = sub_split["y_pred_clipped"].to_numpy(dtype=np.float64)

    # Generate shared bootstrap index matrices (fixed seed) for exact paired comparisons
    rng = np.random.default_rng(config.SEED)
    boot_indices_by_split = {
        split_name: rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
        for split_name, y_true in split_targets.items()
    }

    # 1. Compute full metrics + 95% Bootstrap CIs for val and test (raw and clipped)
    model_order = [("MeanBaseline", -1)] + [(f"Block {b}", b) for b in config.TRANSFORMER_BLOCKS]
    metrics_rows: list[dict[str, object]] = []

    for split_name in ("val", "test"):
        y_true = split_targets[split_name]
        b_idx_mat = boot_indices_by_split[split_name]
        for mode in ("raw", "clipped"):
            for model_name, b_id in model_order:
                y_pred = split_preds[split_name][mode][model_name]
                boot_res = bootstrap_metrics(y_true, y_pred, b_idx_mat)
                row: dict[str, object] = {
                    "model": model_name,
                    "block_idx": b_id,
                    "split": split_name,
                    "prediction_mode": mode,
                    "n_samples": len(y_true),
                    "n_bootstrap": n_boot,
                }
                for m_name, (est, lo, hi) in boot_res.items():
                    row[m_name] = est
                    row[f"{m_name}_ci_low"] = lo
                    row[f"{m_name}_ci_high"] = hi
                metrics_rows.append(row)

    metrics_df = pd.DataFrame(metrics_rows)

    # Identify best MLP block on Test Set (lowest raw MAE)
    test_mlp_raw = metrics_df[
        (metrics_df["split"] == "test")
        & (metrics_df["prediction_mode"] == "raw")
        & (metrics_df["model"] != "MeanBaseline")
    ]
    best_row = test_mlp_raw.loc[test_mlp_raw["mae"].idxmin()]
    best_block = int(best_row["block_idx"])
    best_model_name = str(best_row["model"])

    # 2. Paired bootstrap significance tests on Test Set (best block vs every other model)
    paired_rows: list[dict[str, object]] = []
    y_test = split_targets["test"]
    test_boot_idx = boot_indices_by_split["test"]
    other_models = [m for m, _ in model_order if m != best_model_name]

    for mode in ("raw", "clipped"):
        pred_best = split_preds["test"][mode][best_model_name]
        for other in other_models:
            pred_other = split_preds["test"][mode][other]
            for metric in ("mae", "rmse"):
                res = paired_bootstrap_diff(
                    y_true=y_test,
                    pred_a=pred_best,
                    pred_b=pred_other,
                    boot_indices=test_boot_idx,
                    metric=metric,
                )
                paired_rows.append(
                    {
                        "model_a": best_model_name,
                        "model_b": other,
                        "prediction_mode": mode,
                        "metric": metric,
                        "n_bootstrap": n_boot,
                        **res,
                    }
                )
    paired_df = pd.DataFrame(paired_rows)

    # 3. Clinical risk subgroup analysis on Test Set (score < 3 vs score >= 3)
    subgroup_rows: list[dict[str, object]] = []
    low_mask = y_test < config.CLINICAL_SCORE_THRESHOLD
    high_mask = y_test >= config.CLINICAL_SCORE_THRESHOLD
    subgroups = [
        ("Low Risk (score < 3)", low_mask),
        ("High Risk (score >= 3)", high_mask),
    ]
    for mode in ("raw", "clipped"):
        for model_name, b_id in model_order:
            y_pred = split_preds["test"][mode][model_name]
            for sg_label, mask in subgroups:
                yt_sg = y_test[mask]
                yp_sg = y_pred[mask]
                err = yp_sg - yt_sg
                subgroup_rows.append(
                    {
                        "model": model_name,
                        "block_idx": b_id,
                        "prediction_mode": mode,
                        "subgroup": sg_label,
                        "n": int(mask.sum()),
                        "mae": float(np.mean(np.abs(err))),
                        "rmse": float(np.sqrt(np.mean(err * err))),
                        "mean_residual": float(np.mean(err)),
                    }
                )
    subgroup_df = pd.DataFrame(subgroup_rows)

    # 4. Save all tables and Markdown report
    metrics_csv_path = config.metrics_summary_csv_path()
    paired_csv_path = config.paired_bootstrap_csv_path()
    subgroup_csv_path = config.subgroup_metrics_csv_path()
    report_md_path = config.evaluation_report_md_path()

    metrics_df.to_csv(metrics_csv_path, index=False)
    paired_df.to_csv(paired_csv_path, index=False)
    subgroup_df.to_csv(subgroup_csv_path, index=False)
    write_markdown_report(
        metrics_df=metrics_df,
        paired_df=paired_df,
        subgroup_df=subgroup_df,
        best_block=best_block,
        out_path=report_md_path,
    )

    # 5. Generate and save all 4 publication-ready PNG figures (300 DPI, 100% English)
    figs = config.plot_paths()
    plot_learning_curves(history_by_block, figs["learning_curves"])
    plot_depth_comparison(metrics_df, figs["depth_comparison"])
    plot_pred_vs_true(preds_by_block, metrics_df, figs["pred_vs_true"])
    plot_residuals_analysis(preds_by_block, subgroup_df, best_block, figs["residuals_analysis"])

    # 6. Run Step 5 sanity checks
    if config.RUN_SANITY_CHECKS:
        sanity_checks.check_evaluation_outputs(
            metrics_csv_path=metrics_csv_path,
            paired_csv_path=paired_csv_path,
            subgroup_csv_path=subgroup_csv_path,
            report_md_path=report_md_path,
            figure_paths=figs,
        )

    print_terminal_summary(metrics_df=metrics_df, paired_df=paired_df, subgroup_df=subgroup_df)
    print("\n=== Saved Step 5 Artifacts ===")
    for p in (metrics_csv_path, paired_csv_path, subgroup_csv_path, report_md_path, *figs.values()):
        print(f"  - {p} ({p.stat().st_size / 1024:.1f} KB)")
    print(f"\nCompleted Step 5 in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
