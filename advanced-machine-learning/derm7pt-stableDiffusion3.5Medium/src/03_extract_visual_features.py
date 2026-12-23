"""Step 3 (Stage 2): Clean VAE encoding (z_0) and MMDiT-X Transformer feature extraction.

Memory-isolated two-stage pipeline:
  - Stage A (`--stage vae`): loads ONLY `AutoencoderKL` (`subfolder="vae"`), encodes
    512x512 RGB images deterministically via `latent_dist.mean` with exact SD 3.5
    scaling `z_0 = (mean - shift_factor) * scaling_factor` (zero noise), saves
    `vae_latents.pt` in `float16`, and frees the VAE immediately.
  - Stage B (`--stage transformer`): loads ONLY `FlowMatchEulerDiscreteScheduler`
    (`subfolder="scheduler"`) and `SD3Transformer2DModel` (`subfolder="transformer"`),
    registers forward hooks on `transformer_blocks[i]` for `i in [5, 12, 23]`, runs a
    single forward pass at the minimum scheduler timestep (`sigma ≈ 0`) with zero noise
    and cached CLIP text embeddings, applies Token Mean Pooling over visual tokens, and
    saves `block_{i}.pt` in `float32`.

Verified against `diffusers 0.43.0`:
  - `JointTransformerBlock.forward` always returns `(encoder_hidden_states, hidden_states)`,
    where `encoder_hidden_states` is `None` on the final block (`23`, `context_pre_only=True`).
    The visual stream is therefore always `output[1]` with shape `[B, N_img_tokens, 1536]`.
  - `FlowMatchEulerDiscreteScheduler` initializes its native 1000-step shifted schedule;
    `scheduler.timesteps[-1]` and `scheduler.sigmas[-1]` give the minimum timestep
    corresponding to `sigma ≈ 0`.
"""

from __future__ import annotations

import argparse
import gc
import os
import random
import time
from pathlib import Path

import diffusers
import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel
from PIL import Image

import config
import sanity_checks


def set_seed(seed: int) -> None:
    """Reset Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_memory(device: torch.device) -> None:
    """Run garbage collection and clear accelerator caches."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def resolve_device(device_arg: str) -> torch.device:
    """Resolve CLI `--device` option."""
    if device_arg == "auto":
        return config.get_device()
    return torch.device(device_arg)


def _cpu_supports_bfloat16() -> bool:
    """Check whether CPU supports basic bfloat16 linear/matmul operations."""
    try:
        a = torch.ones((2, 2), dtype=torch.bfloat16, device="cpu")
        _ = a @ a
        return True
    except Exception:
        return False


def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    """Resolve CLI `--dtype` option with safe hardware defaults."""
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_arg in mapping:
        return mapping[dtype_arg]

    # auto mode: float16 on CUDA/MPS; float32 on CPU (avoids slow emulated bfloat16 Conv2d)
    if device.type in ("cuda", "mps"):
        return torch.float16
    return torch.float32


def resolve_batch_size(batch_size_arg: int | None, device: torch.device, stage: str) -> int:
    """Choose a safe default batch size for the given device and stage."""
    if batch_size_arg is not None:
        return max(1, int(batch_size_arg))
    if device.type == "cuda":
        return config.VAE_BATCH_SIZE_CUDA if stage == "vae" else config.TRANSFORMER_BATCH_SIZE_CUDA
    return 1


def atomic_torch_save(obj: object, target_path: Path) -> None:
    """Atomically save a PyTorch artifact to avoid partial writes on interruption."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


class PortableImageResolver:
    """Resolve manifest `image_rel_path` under `data/images/` with lazy case-insensitive fallback."""

    def __init__(self, images_dir: Path) -> None:
        self.images_dir = images_dir
        self._lower_map: dict[str, Path] | None = None

    def _build_lower_map(self) -> None:
        self._lower_map = {}
        for path in self.images_dir.rglob("*"):
            if path.is_file():
                rel_posix = path.relative_to(self.images_dir).as_posix().lower()
                self._lower_map[rel_posix] = path

    def resolve(self, rel_path: str) -> Path:
        norm = str(rel_path).strip().replace("\\", "/")
        direct = self.images_dir / Path(norm)
        if direct.is_file():
            return direct
        if self._lower_map is None:
            self._build_lower_map()
        matched = self._lower_map.get(norm.lower())
        if matched is not None and matched.is_file():
            return matched
        raise FileNotFoundError(
            f"Image '{rel_path}' not found under {self.images_dir} (even with case-insensitive fallback)."
        )


def preprocess_image(img_path: Path, resolution: int = config.IMAGE_SIZE) -> torch.Tensor:
    """Load RGB image, resize to (resolution, resolution), and normalize to [-1, 1]."""
    with Image.open(img_path) as img:
        rgb = img.convert("RGB").resize((resolution, resolution), resample=Image.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    # HWC -> CHW and scale [0, 1] -> [-1, 1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0
    return tensor


def run_stage_vae(
    manifest_df: pd.DataFrame,
    latents_path: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    batch_size: int,
    dry_run: bool,
) -> dict[str, object]:
    """Stage A: Encode dermoscopic images into clean SD 3.5 VAE latents z_0."""
    t0 = time.perf_counter()
    num_cases = len(manifest_df)
    resolver = PortableImageResolver(config.IMAGES_DIR)

    print(f"\n=== Stage A: VAE Encoding ({num_cases} images) ===")
    print(f"Loading AutoencoderKL (subfolder='vae') from {config.MODEL_ID} ...")
    vae = AutoencoderKL.from_pretrained(
        config.MODEL_ID,
        subfolder="vae",
        torch_dtype=compute_dtype,
    ).to(device)
    vae.eval()

    scaling_factor = float(getattr(vae.config, "scaling_factor", 1.5305))
    raw_shift = getattr(vae.config, "shift_factor", 0.0609)
    shift_factor = float(raw_shift) if raw_shift is not None else 0.0
    print(
        f"VAE config: latent_channels={vae.config.latent_channels}, "
        f"shift_factor={shift_factor}, scaling_factor={scaling_factor}"
    )

    latent_chunks: list[torch.Tensor] = []
    rel_paths = manifest_df["image_rel_path"].astype(str).tolist()

    t_loop_start = time.perf_counter()
    eta_printed = False

    with torch.no_grad():
        for start in range(0, num_cases, batch_size):
            batch_paths = [resolver.resolve(p) for p in rel_paths[start : start + batch_size]]
            batch_imgs = torch.stack(
                [preprocess_image(p, resolution=config.IMAGE_SIZE) for p in batch_paths],
                dim=0,
            ).to(device=device, dtype=compute_dtype)

            # Deterministic clean encoding (no noise added) + exact SD 3.5 scaling
            posterior = vae.encode(batch_imgs).latent_dist
            z_0 = (posterior.mean - shift_factor) * scaling_factor
            latent_chunks.append(z_0.to(device="cpu", dtype=torch.float16))

            done = min(start + batch_size, num_cases)
            if not eta_printed and done >= min(batch_size * 2, num_cases):
                elapsed_so_far = time.perf_counter() - t_loop_start
                sec_per_img = elapsed_so_far / done
                est_full = sec_per_img * config.EXPECTED_NUM_SAMPLES
                print(
                    f"  [VAE timing] {done}/{num_cases} imgs in {elapsed_so_far:.2f}s "
                    f"({sec_per_img:.2f}s/img | est. full 1011 imgs: {est_full / 60:.1f} min)"
                )
                eta_printed = True
            elif done % 100 == 0 or done == num_cases:
                print(f"  [VAE progress] {done}/{num_cases} images encoded.")

    latents = torch.cat(latent_chunks, dim=0).contiguous()

    # Immediately free VAE from memory
    del vae, latent_chunks
    clear_memory(device)

    payload = {
        "latents": latents,
        "row_index": manifest_df["row_index"].astype(int).tolist(),
        "case_num": manifest_df["case_num"].astype(int).tolist(),
        "meta": {
            "model_id": config.MODEL_ID,
            "resolution": config.IMAGE_SIZE,
            "shift_factor": shift_factor,
            "scaling_factor": scaling_factor,
            "num_cases": num_cases,
            "dry_run": bool(dry_run),
            "compute_dtype": str(compute_dtype),
            "storage_dtype": "float16",
            "diffusers_version": diffusers.__version__,
        },
    }
    atomic_torch_save(payload, latents_path)

    elapsed = time.perf_counter() - t0
    size_mb = latents_path.stat().st_size / (1024 * 1024)
    print(f"Saved VAE latents to {latents_path} ({size_mb:.2f} MB) in {elapsed:.2f} s.")

    if config.RUN_SANITY_CHECKS:
        sanity_checks.check_latents(
            latents_path=latents_path,
            manifest_df=manifest_df,
            expected_num_cases=num_cases,
        )

    return {
        "latents_path": latents_path,
        "latents_shape": tuple(latents.shape),
        "shift_factor": shift_factor,
        "scaling_factor": scaling_factor,
        "size_mb": size_mb,
        "elapsed_s": elapsed,
    }


def _extract_visual_tokens_from_block_output(
    output: object,
    block_idx: int,
    expected_num_tokens: int,
) -> torch.Tensor:
    """Extract the visual stream tensor [B, N_img_tokens, D] from a JointTransformerBlock output.

    In diffusers 0.43.0, `JointTransformerBlock.forward` returns `(encoder_hidden_states, hidden_states)`.
    On block 23 (`context_pre_only=True`), `encoder_hidden_states` is `None`, so `output[1]` is always
    the visual stream.
    """
    if isinstance(output, tuple):
        if len(output) < 2 or not isinstance(output[1], torch.Tensor):
            raise RuntimeError(
                f"Unexpected tuple output from transformer_blocks[{block_idx}]: "
                f"types={[type(x).__name__ for x in output]}"
            )
        visual_tokens = output[1]
    elif isinstance(output, torch.Tensor):
        visual_tokens = output
    else:
        raise RuntimeError(
            f"Unsupported output type from transformer_blocks[{block_idx}]: {type(output).__name__}"
        )

    if visual_tokens.ndim != 3:
        raise RuntimeError(
            f"Expected 3D visual tokens [B, N_tokens, D] from block {block_idx}, "
            f"got shape {tuple(visual_tokens.shape)}."
        )
    if visual_tokens.shape[1] != expected_num_tokens:
        raise RuntimeError(
            f"Block {block_idx} visual token count mismatch: got {visual_tokens.shape[1]}, "
            f"expected {expected_num_tokens}."
        )
    return visual_tokens


def _load_text_embeddings(dry_run: bool) -> dict:
    """Load deduplicated Step 2 CLIP text embeddings (preferring full artifact if present)."""
    if config.TEXT_EMBEDDINGS_PT.is_file():
        path = config.TEXT_EMBEDDINGS_PT
    elif dry_run and config.TEXT_EMBEDDINGS_DRY_RUN_PT.is_file():
        path = config.TEXT_EMBEDDINGS_DRY_RUN_PT
    else:
        raise FileNotFoundError(
            f"Text embeddings not found at {config.TEXT_EMBEDDINGS_PT}. "
            "Run src/02_extract_text_embeddings.py first."
        )
    print(f"Loading Step 2 text embeddings from {path} ...")
    return torch.load(path, map_location="cpu", weights_only=False)


def run_stage_transformer(
    manifest_df: pd.DataFrame,
    latents_path: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    batch_size: int,
    dry_run: bool,
    resume: bool,
    checkpoint_every: int,
) -> dict[str, object]:
    """Stage B: Forward pass on clean z_0 through SD3Transformer2DModel with block hooks."""
    t0 = time.perf_counter()
    num_cases = len(manifest_df)
    blocks = list(config.TRANSFORMER_BLOCKS)

    print(f"\n=== Stage B: MMDiT-X Transformer Feature Extraction ({num_cases} samples) ===")

    if not latents_path.is_file():
        raise FileNotFoundError(
            f"VAE latents not found at {latents_path}. Run with `--stage vae` or `--stage all` first."
        )

    latents_payload = torch.load(latents_path, map_location="cpu", weights_only=False)
    all_latents: torch.Tensor = latents_payload["latents"]
    latent_row_indices = [int(x) for x in latents_payload["row_index"]]
    manifest_row_indices = manifest_df["row_index"].astype(int).tolist()
    if latent_row_indices != manifest_row_indices:
        raise ValueError(
            "Loaded VAE latents row_index does not match current manifest slice. "
            "Re-run Stage A for the matching mode."
        )

    text_payload = _load_text_embeddings(dry_run=dry_run)
    unique_prompt_embeds: torch.Tensor = text_payload["prompt_embeds"]
    unique_pooled_embeds: torch.Tensor = text_payload["pooled_prompt_embeds"]
    row_index_to_prompt_id: dict[int, int] = text_payload["row_index_to_prompt_id"]
    prompt_ids = [row_index_to_prompt_id[r_idx] for r_idx in manifest_row_indices]

    # Load FlowMatchEulerDiscreteScheduler ONLY to retrieve minimum timestep (sigma ≈ 0)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        config.MODEL_ID,
        subfolder="scheduler",
    )
    sigma_min = float(scheduler.sigmas[-1].item())
    timestep_min = float(scheduler.timesteps[-1].item())
    print(
        f"FlowMatchEulerDiscreteScheduler (shift={scheduler.config.shift}, "
        f"num_train_timesteps={scheduler.config.num_train_timesteps}): "
        f"selected minimum timestep t={timestep_min:.6f} (sigma={sigma_min:.6f}, zero noise added)."
    )
    del scheduler

    # Load ONLY SD3Transformer2DModel
    print(f"Loading SD3Transformer2DModel (subfolder='transformer') from {config.MODEL_ID} ...")
    transformer = SD3Transformer2DModel.from_pretrained(
        config.MODEL_ID,
        subfolder="transformer",
        torch_dtype=compute_dtype,
    ).to(device)
    transformer.eval()

    num_layers = len(transformer.transformer_blocks)
    patch_size = int(transformer.config.patch_size)
    h_lat, w_lat = int(all_latents.shape[-2]), int(all_latents.shape[-1])
    expected_img_tokens = (h_lat // patch_size) * (w_lat // patch_size)
    feature_dim = int(transformer.inner_dim)
    print(
        f"SD3Transformer2DModel: num_layers={num_layers}, inner_dim={feature_dim}, "
        f"patch_size={patch_size}, expected visual tokens N_img_tokens={expected_img_tokens}, "
        f"hooked blocks={blocks}"
    )

    for b in blocks:
        if not (0 <= b < num_layers):
            raise ValueError(f"Configured block index {b} out of range [0, {num_layers - 1}].")

    # Setup checkpointing / resume
    feature_dir = config.FEATURES_DRY_RUN_DIR if dry_run else config.FEATURES_DIR
    feature_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = feature_dir / "_transformer_checkpoint.pt"

    pooled_features: dict[int, torch.Tensor] = {
        b: torch.empty((num_cases, feature_dim), dtype=torch.float32) for b in blocks
    }
    start_idx = 0

    if resume and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if (
            ckpt.get("num_cases") == num_cases
            and ckpt.get("blocks") == blocks
            and ckpt.get("row_index") == manifest_row_indices
        ):
            start_idx = int(ckpt["completed_count"])
            for b in blocks:
                pooled_features[b][:start_idx] = ckpt["features"][b][:start_idx]
            print(f"Resumed Stage B from checkpoint {ckpt_path}: {start_idx}/{num_cases} already done.")
        else:
            print("Existing checkpoint metadata did not match current run; starting Stage B from scratch.")

    # Register forward hooks on selected transformer blocks
    captured_batch: dict[int, torch.Tensor] = {}
    hook_handles = []

    def make_hook(block_idx: int):
        def _hook(_module, _inputs, output):
            vis_tokens = _extract_visual_tokens_from_block_output(
                output=output,
                block_idx=block_idx,
                expected_num_tokens=expected_img_tokens,
            )
            # Token Mean Pooling along token dim (dim=1) -> [B, D] in float32 on CPU
            pooled = vis_tokens.mean(dim=1).detach().to(device="cpu", dtype=torch.float32)
            captured_batch[block_idx] = pooled

        return _hook

    for b in blocks:
        handle = transformer.transformer_blocks[b].register_forward_hook(make_hook(b))
        hook_handles.append(handle)

    t_loop_start = time.perf_counter()
    processed_since_resume = 0
    last_ckpt_at = start_idx
    eta_printed = False

    try:
        with torch.no_grad():
            for start in range(start_idx, num_cases, batch_size):
                end = min(start + batch_size, num_cases)
                cur_bs = end - start

                batch_z0 = all_latents[start:end].to(device=device, dtype=compute_dtype)
                batch_pids = prompt_ids[start:end]
                batch_prompt_embeds = unique_prompt_embeds[batch_pids].to(
                    device=device, dtype=compute_dtype
                )
                batch_pooled_embeds = unique_pooled_embeds[batch_pids].to(
                    device=device, dtype=compute_dtype
                )
                batch_timestep = torch.full(
                    (cur_bs,),
                    fill_value=timestep_min,
                    device=device,
                    dtype=compute_dtype,
                )

                captured_batch.clear()
                _ = transformer(
                    hidden_states=batch_z0,
                    timestep=batch_timestep,
                    encoder_hidden_states=batch_prompt_embeds,
                    pooled_projections=batch_pooled_embeds,
                    return_dict=False,
                )

                for b in blocks:
                    if b not in captured_batch:
                        raise RuntimeError(f"Hook for block {b} did not capture output on batch {start}:{end}.")
                    pooled_features[b][start:end] = captured_batch[b]

                processed_since_resume += cur_bs

                if not eta_printed and processed_since_resume >= min(batch_size * 2, num_cases - start_idx):
                    elapsed_so_far = time.perf_counter() - t_loop_start
                    sec_per_img = elapsed_so_far / processed_since_resume
                    est_remaining = sec_per_img * (num_cases - end)
                    est_full = sec_per_img * config.EXPECTED_NUM_SAMPLES
                    print(
                        f"  [Transformer timing] {end}/{num_cases} done "
                        f"({sec_per_img:.2f}s/img | est. remaining: {est_remaining / 60:.1f} min | "
                        f"est. full 1011 imgs: {est_full / 60:.1f} min)"
                    )
                    eta_printed = True
                elif end % 50 == 0 or end == num_cases:
                    elapsed_so_far = time.perf_counter() - t_loop_start
                    sec_per_img = elapsed_so_far / max(1, processed_since_resume)
                    print(
                        f"  [Transformer progress] {end}/{num_cases} "
                        f"({sec_per_img:.2f}s/img)"
                    )

                if checkpoint_every > 0 and (end - last_ckpt_at) >= checkpoint_every and end < num_cases:
                    atomic_torch_save(
                        {
                            "completed_count": end,
                            "num_cases": num_cases,
                            "blocks": blocks,
                            "row_index": manifest_row_indices,
                            "features": {b: pooled_features[b][:end].clone() for b in blocks},
                        },
                        ckpt_path,
                    )
                    last_ckpt_at = end
                    print(f"  [Checkpoint] Saved incremental progress at {end}/{num_cases} -> {ckpt_path.name}")
    finally:
        for h in hook_handles:
            h.remove()
        del transformer
        clear_memory(device)

    # Save one compact artifact per block (including split-grouped views for Step 4)
    case_nums = manifest_df["case_num"].astype(int).tolist()
    splits_col = manifest_df["split"].astype(str).tolist()
    y_all = torch.tensor(
        manifest_df[config.TARGET_COL].astype(np.float32).to_numpy(),
        dtype=torch.float32,
    )

    feature_paths_by_block: dict[int, Path] = {}
    file_sizes_mb: dict[int, float] = {}

    for b in blocks:
        out_path = config.feature_path(b, dry_run=dry_run)
        feats_b = pooled_features[b].contiguous()

        split_dict: dict[str, dict[str, object]] = {}
        for split_name in config.SPLIT_NAMES:
            mask = [i for i, s in enumerate(splits_col) if s == split_name]
            split_dict[split_name] = {
                "X": feats_b[mask].clone(),
                "y": y_all[mask].clone(),
                "row_index": [manifest_row_indices[i] for i in mask],
                "case_num": [case_nums[i] for i in mask],
            }

        block_payload = {
            "features": feats_b,
            "y": y_all,
            "row_index": manifest_row_indices,
            "case_num": case_nums,
            "split": splits_col,
            "train": split_dict["train"],
            "val": split_dict["val"],
            "test": split_dict["test"],
            "meta": {
                "model_id": config.MODEL_ID,
                "block_idx": b,
                "num_layers": num_layers,
                "timestep": timestep_min,
                "sigma": sigma_min,
                "resolution": config.IMAGE_SIZE,
                "latent_shape": [int(all_latents.shape[1]), h_lat, w_lat],
                "patch_size": patch_size,
                "num_visual_tokens": expected_img_tokens,
                "feature_dim": feature_dim,
                "pooling": "token_mean_pooling",
                "compute_dtype": str(compute_dtype),
                "storage_dtype": "float32",
                "num_cases": num_cases,
                "dry_run": bool(dry_run),
                "diffusers_version": diffusers.__version__,
            },
        }
        atomic_torch_save(block_payload, out_path)
        feature_paths_by_block[b] = out_path
        file_sizes_mb[b] = out_path.stat().st_size / (1024 * 1024)

    # Remove temporary checkpoint once all final block files are safely written
    if ckpt_path.is_file():
        ckpt_path.unlink()

    elapsed = time.perf_counter() - t0

    sanity_diag = None
    if config.RUN_SANITY_CHECKS:
        sanity_diag = sanity_checks.check_visual_features(
            feature_paths_by_block=feature_paths_by_block,
            manifest_df=manifest_df,
            expected_num_cases=num_cases,
        )

    return {
        "feature_paths_by_block": feature_paths_by_block,
        "file_sizes_mb": file_sizes_mb,
        "timestep": timestep_min,
        "sigma": sigma_min,
        "num_visual_tokens": expected_img_tokens,
        "feature_dim": feature_dim,
        "elapsed_s": elapsed,
        "sanity_diag": sanity_diag,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2: Extract clean VAE latents (z_0) and MMDiT-X Transformer features."
    )
    parser.add_argument(
        "--stage",
        choices=("vae", "transformer", "all"),
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Target device (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
        help="Compute dtype (default: auto -> float16 on CUDA/MPS, bfloat16/float32 on CPU).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (default: 8/4 on CUDA, 1 on CPU/MPS).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=f"Run on the first {config.DRY_RUN_SAMPLES} manifest rows and write to artifacts/dry_run/.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume Stage B (Transformer) from incremental checkpoint if present.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=config.CHECKPOINT_EVERY_SAMPLES,
        help=f"Save Stage B checkpoint every N samples (default: {config.CHECKPOINT_EVERY_SAMPLES}).",
    )
    return parser.parse_args()


def main() -> None:
    t_total = time.perf_counter()
    args = parse_args()

    set_seed(config.SEED)
    config.ensure_output_dirs()

    if not config.MANIFEST_CSV.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {config.MANIFEST_CSV}. Run src/01_prepare_dataset.py first."
        )

    manifest_df = pd.read_csv(config.MANIFEST_CSV)
    if args.dry_run:
        manifest_df = manifest_df.head(config.DRY_RUN_SAMPLES).copy()
        latents_path = config.VAE_LATENTS_DRY_RUN_PT
    else:
        latents_path = config.VAE_LATENTS_PT

    device = resolve_device(args.device)
    compute_dtype = resolve_dtype(args.dtype, device)

    print(
        f"Configuration: stage={args.stage}, mode={'DRY-RUN' if args.dry_run else 'FULL'}, "
        f"device={device}, compute_dtype={compute_dtype}, cases={len(manifest_df)}, "
        f"torch={torch.__version__}, diffusers={diffusers.__version__}"
    )

    vae_info = None
    transformer_info = None

    if args.stage in ("vae", "all"):
        vae_bs = resolve_batch_size(args.batch_size, device, stage="vae")
        vae_info = run_stage_vae(
            manifest_df=manifest_df,
            latents_path=latents_path,
            device=device,
            compute_dtype=compute_dtype,
            batch_size=vae_bs,
            dry_run=args.dry_run,
        )

    if args.stage in ("transformer", "all"):
        tr_bs = resolve_batch_size(args.batch_size, device, stage="transformer")
        transformer_info = run_stage_transformer(
            manifest_df=manifest_df,
            latents_path=latents_path,
            device=device,
            compute_dtype=compute_dtype,
            batch_size=tr_bs,
            dry_run=args.dry_run,
            resume=args.resume,
            checkpoint_every=args.checkpoint_every,
        )

    total_elapsed = time.perf_counter() - t_total
    print("\n=== Step 3 Final Summary ===")
    print(f"  Mode / Stage:          {'DRY-RUN' if args.dry_run else 'FULL'} / {args.stage}")
    print(f"  Device / Compute dtype:{device} / {compute_dtype}")
    print(f"  Cases processed:       {len(manifest_df)}")
    if vae_info is not None:
        print(
            f"  VAE latents z_0:       shape={vae_info['latents_shape']} (float16), "
            f"shift={vae_info['shift_factor']}, scale={vae_info['scaling_factor']}, "
            f"file={vae_info['size_mb']:.2f} MB ({vae_info['elapsed_s']:.2f} s)"
        )
    if transformer_info is not None:
        print(
            f"  Scheduler timestep:    t={transformer_info['timestep']:.6f}, "
            f"sigma={transformer_info['sigma']:.6f} (zero noise)"
        )
        print(
            f"  Visual tokens / Dim:   N_img_tokens={transformer_info['num_visual_tokens']}, "
            f"D={transformer_info['feature_dim']}"
        )
        for b, fpath in transformer_info["feature_paths_by_block"].items():
            sz = transformer_info["file_sizes_mb"][b]
            print(
                f"  Block {b:2d} artifact:     {fpath} "
                f"(shape=({len(manifest_df)}, {transformer_info['feature_dim']}), float32, {sz:.2f} MB)"
            )
        status = "PASSED" if config.RUN_SANITY_CHECKS else "SKIPPED"
        print(f"  Sanity checks:         {status}")
    print(f"  Total elapsed time:    {total_elapsed:.2f} s")


if __name__ == "__main__":
    main()
