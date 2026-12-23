"""Step 3 (Stadio 2): Encoding VAE pulito (z_0) ed estrazione feature dal Transformer MMDiT-X.

Pipeline in due stadi isolati in memoria:
  - Stadio A (--stage vae): carica SOLO AutoencoderKL (subfolder="vae"), codifica le
    immagini RGB 512x512 in modo deterministico con latent_dist.mean applicando lo scaling
    esatto di SD 3.5 z_0 = (mean - shift_factor) * scaling_factor (rumore zero), salva
    vae_latents.pt in float16 e libera subito la VAE.
  - Stadio B (--stage transformer): carica SOLO FlowMatchEulerDiscreteScheduler e
    SD3Transformer2DModel, registra forward hook su transformer_blocks[i] per i in [5, 12, 23],
    esegue un singolo forward pass al timestep minimo dello scheduler (sigma ≈ 0) senza rumore
    con gli embedding testuali CLIP in cache, applica Token Mean Pooling sui token visivi e
    salva block_{i}.pt in float32.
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


# Reimposta i seed di Python, NumPy e PyTorch per garantire riproducibilità.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Esegue il garbage collector e svuota le cache dell'acceleratore.
def clear_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


# Risolve l'opzione CLI --device.
def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return config.get_device()
    return torch.device(device_arg)


# Risolve l'opzione CLI --dtype con default sicuri per hardware.
def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_arg in mapping:
        return mapping[dtype_arg]

    # Modalità auto: float16 su CUDA/MPS; float32 su CPU (evita Conv2d bfloat16 emulate lente)
    if device.type in ("cuda", "mps"):
        return torch.float16
    return torch.float32


# Sceglie una batch size sicura di default per il device e lo stadio richiesti.
def resolve_batch_size(batch_size_arg: int | None, device: torch.device, stage: str) -> int:
    if batch_size_arg is not None:
        return max(1, int(batch_size_arg))
    if device.type == "cuda":
        return config.VAE_BATCH_SIZE_CUDA if stage == "vae" else config.TRANSFORMER_BATCH_SIZE_CUDA
    return 1


# Salva in modo atomico un artefatto PyTorch per evitare file corrotti in caso di interruzione.
def atomic_torch_save(obj: object, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


# Risolve image_rel_path sotto data/images/ con fallback case-insensitive lazy.
class PortableImageResolver:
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


# Carica un'immagine RGB, la ridimensiona a (resolution, resolution) e la normalizza in [-1, 1].
def preprocess_image(img_path: Path, resolution: int = config.IMAGE_SIZE) -> torch.Tensor:
    with Image.open(img_path) as img:
        rgb = img.convert("RGB").resize((resolution, resolution), resample=Image.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    # Converte HWC -> CHW e riscala da [0, 1] a [-1, 1]
    return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0


# Stadio A: codifica le immagini dermatoscopiche nei latenti puliti z_0 del VAE di SD 3.5.
def run_stage_vae(
    manifest_df: pd.DataFrame,
    latents_path: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    batch_size: int,
) -> Path:
    num_cases = len(manifest_df)
    resolver = PortableImageResolver(config.IMAGES_DIR)

    vae = AutoencoderKL.from_pretrained(
        config.MODEL_ID,
        subfolder="vae",
        torch_dtype=compute_dtype,
    ).to(device)
    vae.eval()

    scaling_factor = float(getattr(vae.config, "scaling_factor", 1.5305))
    raw_shift = getattr(vae.config, "shift_factor", 0.0609)
    shift_factor = float(raw_shift) if raw_shift is not None else 0.0

    latent_chunks: list[torch.Tensor] = []
    rel_paths = manifest_df["image_rel_path"].astype(str).tolist()

    with torch.no_grad():
        for start in range(0, num_cases, batch_size):
            batch_paths = [resolver.resolve(p) for p in rel_paths[start : start + batch_size]]
            batch_imgs = torch.stack(
                [preprocess_image(p, resolution=config.IMAGE_SIZE) for p in batch_paths],
                dim=0,
            ).to(device=device, dtype=compute_dtype)

            # Encoding deterministico pulito (nessun rumore aggiunto) + scaling esatto SD 3.5
            posterior = vae.encode(batch_imgs).latent_dist
            z_0 = (posterior.mean - shift_factor) * scaling_factor
            latent_chunks.append(z_0.to(device="cpu", dtype=torch.float16))

    latents = torch.cat(latent_chunks, dim=0).contiguous()

    # Libera subito la VAE dalla memoria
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
            "compute_dtype": str(compute_dtype),
            "storage_dtype": "float16",
            "diffusers_version": diffusers.__version__,
        },
    }
    atomic_torch_save(payload, latents_path)
    return latents_path


def _extract_visual_tokens_from_block_output(
    output: object,
    block_idx: int,
    expected_num_tokens: int,
) -> torch.Tensor:
    """Estrae lo stream visivo [B, N_img_tokens, D] dall'output di JointTransformerBlock.

    In diffusers 0.43.0 JointTransformerBlock.forward restituisce (encoder_hidden_states,
    hidden_states); sul blocco finale 23 (context_pre_only=True) encoder_hidden_states è None,
    quindi lo stream visivo corrisponde sempre a output[1].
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


# Carica gli embedding testuali CLIP deduplicati prodotti dallo Step 2.
def _load_text_embeddings() -> dict:
    if not config.TEXT_EMBEDDINGS_PT.is_file():
        raise FileNotFoundError(
            f"Text embeddings not found at {config.TEXT_EMBEDDINGS_PT}. "
            "Run src/02_extract_text_embeddings.py first."
        )
    return torch.load(config.TEXT_EMBEDDINGS_PT, map_location="cpu", weights_only=False)


# Stadio B: forward pass su z_0 puliti in SD3Transformer2DModel con hook sui blocchi configurati.
def run_stage_transformer(
    manifest_df: pd.DataFrame,
    latents_path: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    batch_size: int,
    resume: bool,
    checkpoint_every: int,
) -> dict[int, Path]:
    num_cases = len(manifest_df)
    blocks = list(config.TRANSFORMER_BLOCKS)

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
            "Loaded VAE latents row_index does not match current manifest slice."
        )

    text_payload = _load_text_embeddings()
    unique_prompt_embeds: torch.Tensor = text_payload["prompt_embeds"]
    unique_pooled_embeds: torch.Tensor = text_payload["pooled_prompt_embeds"]
    row_index_to_prompt_id: dict[int, int] = text_payload["row_index_to_prompt_id"]
    prompt_ids = [row_index_to_prompt_id[r_idx] for r_idx in manifest_row_indices]

    # Carica FlowMatchEulerDiscreteScheduler SOLO per recuperare il timestep minimo (sigma ≈ 0)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        config.MODEL_ID,
        subfolder="scheduler",
    )
    sigma_min = float(scheduler.sigmas[-1].item())
    timestep_min = float(scheduler.timesteps[-1].item())
    del scheduler

    # Carica SOLO SD3Transformer2DModel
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

    for b in blocks:
        if not (0 <= b < num_layers):
            raise ValueError(f"Configured block index {b} out of range [0, {num_layers - 1}].")

    # Gestione checkpoint incrementale e ripresa (--resume)
    feature_dir = config.FEATURES_DIR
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

    # Registra i forward hook sui blocchi Transformer selezionati
    captured_batch: dict[int, torch.Tensor] = {}
    hook_handles = []

    def make_hook(block_idx: int):
        def _hook(_module, _inputs, output):
            vis_tokens = _extract_visual_tokens_from_block_output(
                output=output,
                block_idx=block_idx,
                expected_num_tokens=expected_img_tokens,
            )
            # Token Mean Pooling lungo la dimensione dei token (dim=1) -> [B, D] in float32 su CPU
            pooled = vis_tokens.mean(dim=1).detach().to(device="cpu", dtype=torch.float32)
            captured_batch[block_idx] = pooled

        return _hook

    for b in blocks:
        handle = transformer.transformer_blocks[b].register_forward_hook(make_hook(b))
        hook_handles.append(handle)

    last_ckpt_at = start_idx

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
    finally:
        for h in hook_handles:
            h.remove()
        del transformer
        clear_memory(device)

    # Salva un artefatto compatto per ciascun blocco (incluse le viste per split per lo Step 4)
    case_nums = manifest_df["case_num"].astype(int).tolist()
    splits_col = manifest_df["split"].astype(str).tolist()
    y_all = torch.tensor(
        manifest_df[config.TARGET_COL].astype(np.float32).to_numpy(),
        dtype=torch.float32,
    )

    feature_paths_by_block: dict[int, Path] = {}
    for b in blocks:
        out_path = config.feature_path(b)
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
                "diffusers_version": diffusers.__version__,
            },
        }
        atomic_torch_save(block_payload, out_path)
        feature_paths_by_block[b] = out_path

    # Rimuove il checkpoint temporaneo al termine del salvataggio dei file finali
    if ckpt_path.is_file():
        ckpt_path.unlink()

    return feature_paths_by_block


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
        help="Compute dtype (default: auto -> float16 on CUDA/MPS, float32 on CPU).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (default: 8/4 on CUDA, 1 on CPU/MPS).",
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


if __name__ == "__main__":
    t_total = time.perf_counter()
    args = parse_args()

    set_seed(config.SEED)
    config.ensure_output_dirs()

    if not config.MANIFEST_CSV.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {config.MANIFEST_CSV}. Run src/01_prepare_dataset.py first."
        )

    manifest_df = pd.read_csv(config.MANIFEST_CSV)
    latents_path = config.VAE_LATENTS_PT
    device = resolve_device(args.device)
    compute_dtype = resolve_dtype(args.dtype, device)

    if args.stage in ("vae", "all"):
        vae_bs = resolve_batch_size(args.batch_size, device, stage="vae")
        run_stage_vae(
            manifest_df=manifest_df,
            latents_path=latents_path,
            device=device,
            compute_dtype=compute_dtype,
            batch_size=vae_bs,
        )

    if args.stage in ("transformer", "all"):
        tr_bs = resolve_batch_size(args.batch_size, device, stage="transformer")
        run_stage_transformer(
            manifest_df=manifest_df,
            latents_path=latents_path,
            device=device,
            compute_dtype=compute_dtype,
            batch_size=tr_bs,
            resume=args.resume,
            checkpoint_every=args.checkpoint_every,
        )

    elapsed = time.perf_counter() - t_total
    print(f"Step 3 completato (stage={args.stage}) in {elapsed:.2f}s.")
