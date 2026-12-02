"""Phase 2: Layer-wise Stable Diffusion v1.5 latent feature extraction.

Extracts Global Average Pooled (GAP) representations from a frozen Stable
Diffusion v1.5 VAE baseline (``z_0``) and five U-Net blocks (``down0``,
``down2``, ``mid``, ``up1``, ``up3``) across multiple diffusion timesteps
without running reverse denoising.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.hooks import RemovableHandle
from torchvision import transforms
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import (
    BASELINE_FEATURES_DIR,
    BASELINE_LAYER_NAME,
    DEFAULT_BATCH_SIZE,
    FEATURES_DIR,
    IMAGE_SIZE,
    MANIFEST_PATH,
    PROJECT_ROOT,
    SD_MODEL_ID,
    SEED,
    SPLIT_SAMPLES_PER_CLASS,
    TIMESTEPS,
    UNET_LAYER_METADATA,
    UNET_LAYER_ORDER,
    UNET_LAYERS,
    VAE_SCALE_FACTOR,
    get_device,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Stable Diffusion feature extraction."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract frozen Stable Diffusion v1.5 VAE baseline and U-Net "
            "layer-wise GAP features across diffusion timesteps."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run on a single batch of the train split, print exact tensor shapes "
            "and NaN/Inf verification results, and exit without saving .pt files."
        ),
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        nargs="+",
        default=TIMESTEPS,
        help=f"Diffusion timesteps to extract (default: {TIMESTEPS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"DataLoader batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}.")
    if not args.timesteps or any(t < 0 for t in args.timesteps):
        raise ValueError(f"--timesteps must contain non-negative integers, got {args.timesteps}.")
    return args


class ManifestImageDataset(Dataset):
    """PyTorch Dataset backed by a split-filtered manifest DataFrame.

    Preserves each sample's ``global_sample_idx`` from ``data/manifest.csv`` so
    that downstream noise generation remains invariant to batch size.
    """

    def __init__(self, split_df: pd.DataFrame) -> None:
        """Initialize dataset transforms and validated sample metadata.

        Args:
            split_df: DataFrame filtered to a single split containing
                ``filepath``, ``label``, and ``global_sample_idx`` columns.
        """
        required_cols = {"filepath", "label", "global_sample_idx"}
        missing_cols = required_cols - set(split_df.columns)
        if missing_cols:
            raise ValueError(f"split_df is missing required columns: {sorted(missing_cols)}")

        df_reset = split_df.reset_index(drop=True)
        self.filepaths: list[str] = df_reset["filepath"].astype(str).tolist()
        self.labels: list[int] = [int(v) for v in df_reset["label"].tolist()]
        self.global_indices: list[int] = [
            int(v) for v in df_reset["global_sample_idx"].tolist()
        ]
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (IMAGE_SIZE, IMAGE_SIZE),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        """Return the number of images in this split."""
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        """Load, preprocess, and return ``(image_tensor, label_int, global_sample_idx)``."""
        raw_path = Path(self.filepaths[idx])
        img_path = raw_path if raw_path.is_absolute() else PROJECT_ROOT / raw_path
        with Image.open(img_path) as img:
            rgb_image = img.convert("RGB")
        tensor = self.transform(rgb_image)
        return tensor, self.labels[idx], self.global_indices[idx]


class UNetHookManager:
    """Context-managed forward hook registry for U-Net target blocks.

    Hooks immediately compute Global Average Pooling (GAP) over spatial
    dimensions ``(2, 3)`` in ``float32`` on CPU to minimize accelerator memory.
    """

    def __init__(self, unet: UNet2DConditionModel) -> None:
        """Register forward hooks on all layers defined in ``UNET_LAYERS``."""
        self.features: dict[str, torch.Tensor] = {}
        self._handles: list[RemovableHandle] = []
        named_modules = dict(unet.named_modules())

        try:
            for layer_name in UNET_LAYER_ORDER:
                module_path = UNET_LAYERS[layer_name]
                if module_path not in named_modules:
                    raise KeyError(
                        f"Target U-Net module '{module_path}' for layer '{layer_name}' "
                        "not found in unet.named_modules()."
                    )
                handle = named_modules[module_path].register_forward_hook(
                    self._make_hook(layer_name)
                )
                self._handles.append(handle)
        except Exception:
            self.remove_hooks()
            raise

    def _make_hook(self, layer_name: str):
        """Build a forward hook closure that stores CPU float32 GAP features."""

        def _hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> None:
            feat = output[0] if isinstance(output, tuple) else output
            gap = feat.detach().float().mean(dim=(2, 3)).cpu()
            self.features[layer_name] = gap

        return _hook

    def clear(self) -> None:
        """Clear cached features before the next forward pass."""
        self.features.clear()

    def remove_hooks(self) -> None:
        """Detach all registered forward hooks and release cached tensors."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.features.clear()

    def __enter__(self) -> UNetHookManager:
        """Enter context manager and return this hook manager."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Ensure all hooks are removed on context exit."""
        self.remove_hooks()


def load_frozen_models(
    device: torch.device,
) -> tuple[AutoencoderKL, DDPMScheduler, UNet2DConditionModel, torch.dtype]:
    """Load frozen Stable Diffusion v1.5 VAE, DDPM scheduler, and U-Net.

    Uses FP16 on Apple Silicon MPS and falls back to FP32 on CPU.
    """
    model_dtype = torch.float16 if device.type == "mps" else torch.float32
    if device.type != "mps":
        print(
            f"[INFO] MPS not available; falling back to device='{device}' "
            f"with model_dtype={model_dtype}."
        )
    else:
        print(f"[INFO] Using device='{device}' with model_dtype={model_dtype}.")

    vae = AutoencoderKL.from_pretrained(
        SD_MODEL_ID,
        subfolder="vae",
        torch_dtype=model_dtype,
    )
    scheduler = DDPMScheduler.from_pretrained(
        SD_MODEL_ID,
        subfolder="scheduler",
    )
    unet = UNet2DConditionModel.from_pretrained(
        SD_MODEL_ID,
        subfolder="unet",
        torch_dtype=model_dtype,
        variant="fp16",
    )

    vae = vae.to(device=device, dtype=model_dtype)
    unet = unet.to(device=device, dtype=model_dtype)
    vae.eval()
    unet.eval()
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    return vae, scheduler, unet, model_dtype


def generate_batch_noise(
    latent_shape: tuple[int, ...],
    global_indices: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Generate batch-size-invariant Gaussian noise seeded per global sample index."""
    noise_samples: list[torch.Tensor] = []
    for idx in global_indices:
        gen = torch.Generator(device="cpu").manual_seed(SEED + int(idx))
        sample_noise = torch.randn(
            latent_shape,
            generator=gen,
            device="cpu",
            dtype=torch.float32,
        )
        noise_samples.append(sample_noise)

    batch_noise = torch.stack(noise_samples, dim=0)
    return batch_noise.to(device=device, dtype=dtype)


def check_numerical_stability(
    tensor: torch.Tensor,
    split: str,
    timestep: int,
    layer_name: str,
    global_indices: list[int],
) -> bool:
    """Verify a feature batch contains no NaN or Inf values.

    Logs an explicit warning listing the exact affected ``global_indices`` if
    any row contains non-finite values.
    """
    non_finite_mask = torch.isnan(tensor) | torch.isinf(tensor)
    row_has_bad = non_finite_mask.view(tensor.shape[0], -1).any(dim=1)
    if bool(row_has_bad.any().item()):
        bad_positions = row_has_bad.nonzero(as_tuple=False).squeeze(1).tolist()
        affected_indices = [global_indices[pos] for pos in bad_positions]
        print(
            f"[WARNING] Non-finite values (NaN/Inf) detected in split='{split}', "
            f"timestep={timestep}, layer='{layer_name}', "
            f"global_indices={affected_indices}."
        )
        return False
    return True


def _save_feature_dict(
    output_path: Path,
    chunks: list[torch.Tensor],
    y_tensor: torch.Tensor,
) -> None:
    """Concatenate CPU feature chunks and save ``{'X': float32, 'y': long}``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x_tensor = torch.cat(chunks, dim=0).float()
    torch.save({"X": x_tensor, "y": y_tensor}, output_path)


def extract_split(
    split: str,
    split_df: pd.DataFrame,
    vae: AutoencoderKL,
    scheduler: DDPMScheduler,
    unet: UNet2DConditionModel,
    hook_manager: UNetHookManager,
    device: torch.device,
    model_dtype: torch.dtype,
    timesteps: list[int],
    batch_size: int,
    dry_run: bool,
) -> None:
    """Run feature extraction for a single manifest split."""
    if split_df.empty:
        raise ValueError(f"Split '{split}' in {MANIFEST_PATH} contains 0 rows.")

    dataset = ManifestImageDataset(split_df)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    baseline_chunks: list[torch.Tensor] = []
    unet_chunks: dict[int, dict[str, list[torch.Tensor]]] = {
        t: {layer_name: [] for layer_name in UNET_LAYER_ORDER} for t in timesteps
    }
    y_chunks: list[torch.Tensor] = []
    scale_factor = float(getattr(vae.config, "scaling_factor", VAE_SCALE_FACTOR))

    with torch.no_grad():
        for images, labels, global_indices in tqdm(
            dataloader,
            desc=f"Extracting [{split}]",
            unit="batch",
        ):
            batch_len = int(images.shape[0])
            global_indices_list = [int(i) for i in global_indices.tolist()]
            images = images.to(device=device, dtype=model_dtype)

            z_0 = scale_factor * vae.encode(images).latent_dist.mean
            z0_gap = z_0.detach().float().mean(dim=(2, 3)).cpu()
            all_stable = check_numerical_stability(
                z0_gap,
                split=split,
                timestep=0,
                layer_name=BASELINE_LAYER_NAME,
                global_indices=global_indices_list,
            )

            epsilon = generate_batch_noise(
                tuple(z_0.shape[1:]),
                global_indices_list,
                device=device,
                dtype=model_dtype,
            )
            c_empty = torch.zeros(
                (batch_len, 77, 768),
                device=device,
                dtype=model_dtype,
            )

            dry_run_shapes: dict[int, dict[str, tuple[int, ...]]] = {
                t: {} for t in timesteps
            }

            if not dry_run:
                baseline_chunks.append(z0_gap)
                y_chunks.append(labels.to(dtype=torch.long).cpu())

            for t in timesteps:
                t_tensor = torch.full(
                    (batch_len,),
                    t,
                    device=device,
                    dtype=torch.long,
                )
                z_t = scheduler.add_noise(z_0, epsilon, t_tensor)
                hook_manager.clear()
                _ = unet(z_t, t_tensor, encoder_hidden_states=c_empty)

                for layer_name in UNET_LAYER_ORDER:
                    feat_gap = hook_manager.features[layer_name]
                    is_stable = check_numerical_stability(
                        feat_gap,
                        split=split,
                        timestep=t,
                        layer_name=layer_name,
                        global_indices=global_indices_list,
                    )
                    all_stable = all_stable and is_stable

                    if dry_run:
                        dry_run_shapes[t][layer_name] = tuple(feat_gap.shape)
                    else:
                        unet_chunks[t][layer_name].append(feat_gap)

                del z_t, t_tensor

            z0_latent_shape = tuple(z_0.shape)
            z0_gap_shape = tuple(z0_gap.shape)
            del images, z_0, epsilon, c_empty

            if dry_run:
                print("\n=== DRY RUN REPORT (1 batch of 'train') ===")
                print(f"Batch size: {batch_len} | Global indices: {global_indices_list}")
                print(f"Baseline z_0 latent shape : {z0_latent_shape}")
                print(f"Baseline {BASELINE_LAYER_NAME} GAP shape : {z0_gap_shape}")
                for t in timesteps:
                    print(f"\nTimestep t={t}:")
                    for layer_name in UNET_LAYER_ORDER:
                        observed_shape = dry_run_shapes[t][layer_name]
                        expected_channels = int(UNET_LAYER_METADATA[layer_name]["channels"])
                        channel_ok = observed_shape[1] == expected_channels
                        status = "OK" if channel_ok else f"MISMATCH (expected C={expected_channels})"
                        print(f"  - {layer_name:<6} ({UNET_LAYERS[layer_name]}): {observed_shape} [{status}]")
                print(f"\nNaN/Inf stability check passed: {all_stable}")
                print("Dry run complete; exiting without saving any .pt files.")
                return

    y_tensor = torch.cat(y_chunks, dim=0).to(dtype=torch.long)
    baseline_path = BASELINE_FEATURES_DIR / f"{split}_{BASELINE_LAYER_NAME}.pt"
    _save_feature_dict(baseline_path, baseline_chunks, y_tensor)

    for t in timesteps:
        for layer_name in UNET_LAYER_ORDER:
            layer_path = FEATURES_DIR / f"t_{t}" / f"{split}_{layer_name}.pt"
            _save_feature_dict(layer_path, unet_chunks[t][layer_name], y_tensor)

    del baseline_chunks, unet_chunks, y_chunks, y_tensor
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def main() -> None:
    """Orchestrate frozen SD v1.5 loading and split-wise feature extraction."""
    args = parse_args()
    torch.manual_seed(SEED)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest file not found at {MANIFEST_PATH}. Run Phase 1 data preparation first."
        )

    manifest_df = pd.read_csv(MANIFEST_PATH)
    manifest_df["global_sample_idx"] = manifest_df.index.astype(int)

    device = get_device()
    vae, scheduler, unet, model_dtype = load_frozen_models(device)

    splits_to_process = (
        ["train"] if args.dry_run else list(SPLIT_SAMPLES_PER_CLASS.keys())
    )

    try:
        with UNetHookManager(unet) as hook_manager:
            for split in splits_to_process:
                split_df = manifest_df[manifest_df["split"] == split].copy()
                extract_split(
                    split=split,
                    split_df=split_df,
                    vae=vae,
                    scheduler=scheduler,
                    unet=unet,
                    hook_manager=hook_manager,
                    device=device,
                    model_dtype=model_dtype,
                    timesteps=args.timesteps,
                    batch_size=args.batch_size,
                    dry_run=args.dry_run,
                )
    finally:
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
