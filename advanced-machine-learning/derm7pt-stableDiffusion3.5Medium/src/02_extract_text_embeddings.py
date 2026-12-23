"""Step 2 (Stadio 1): Estrae gli embedding testuali CLIP-L + CLIP-G per i prompt clinici unici.

Stadio isolato in memoria: carica SOLO tokenizer, tokenizer_2, text_encoder (CLIP-L)
e text_encoder_2 (CLIP-G) da stabilityai/stable-diffusion-3.5-medium.

Lunghezza sequenza (seq_len = 77):
In diffusers 0.43.0, SD3Transformer2DModel.forward proietta encoder_hidden_states
token per token tramite context_embedder (Linear(4096, 1536)) senza vincoli sulla
lunghezza della sequenza e senza positional embedding testuali. Mantenere seq_len = 77
(solo CLIP, con zero-padding sui canali da 2048 a 4096) evita 256 token T5 vuoti,
riduce spazio/RAM di 4.3x e velocizza la joint attention nello Step 3.
"""

from __future__ import annotations

import argparse
import gc
import random
import time
from pathlib import Path

import diffusers
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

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


# Replica StableDiffusion3Pipeline._get_clip_prompt_embeds per un singolo encoder CLIP.
def encode_clip_batch(
    prompts: list[str],
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModelWithProjection,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=config.TEXT_SEQ_LEN,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    outputs = text_encoder(input_ids, output_hidden_states=True)
    # Coerente con SD3Pipeline di diffusers: penultimo hidden state + text_embeds proiettati
    hidden_embeds = outputs.hidden_states[-2]
    pooled_embeds = outputs.text_embeds
    return hidden_embeds, pooled_embeds


# Carica solo CLIP-L e CLIP-G e calcola gli embedding testuali di SD 3.5.
def extract_unique_embeddings(
    unique_prompts: list[str],
    device: torch.device,
    compute_dtype: torch.dtype,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokenizer_1 = CLIPTokenizer.from_pretrained(config.MODEL_ID, subfolder="tokenizer")
    text_encoder_1 = CLIPTextModelWithProjection.from_pretrained(
        config.MODEL_ID,
        subfolder="text_encoder",
        torch_dtype=compute_dtype,
    ).to(device)
    text_encoder_1.eval()

    tokenizer_2 = CLIPTokenizer.from_pretrained(config.MODEL_ID, subfolder="tokenizer_2")
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        config.MODEL_ID,
        subfolder="text_encoder_2",
        torch_dtype=compute_dtype,
    ).to(device)
    text_encoder_2.eval()

    prompt_embeds_chunks: list[torch.Tensor] = []
    pooled_embeds_chunks: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, len(unique_prompts), batch_size):
            batch_prompts = unique_prompts[start : start + batch_size]

            clip_l_hidden, clip_l_pooled = encode_clip_batch(
                batch_prompts, tokenizer_1, text_encoder_1, device
            )
            clip_g_hidden, clip_g_pooled = encode_clip_batch(
                batch_prompts, tokenizer_2, text_encoder_2, device
            )

            # Concatena CLIP-L (768) + CLIP-G (1280) -> 2048
            clip_hidden = torch.cat([clip_l_hidden, clip_g_hidden], dim=-1)
            # Zero-padding sull'ultima dimensione da 2048 a 4096 (joint_attention_dim al posto di T5-XXL)
            pad_dim = config.JOINT_ATTENTION_DIM - clip_hidden.shape[-1]
            batch_prompt_embeds = F.pad(clip_hidden, (0, pad_dim), mode="constant", value=0.0)
            batch_pooled_embeds = torch.cat([clip_l_pooled, clip_g_pooled], dim=-1)

            prompt_embeds_chunks.append(batch_prompt_embeds.to(device="cpu", dtype=torch.float16))
            pooled_embeds_chunks.append(batch_pooled_embeds.to(device="cpu", dtype=torch.float16))

    prompt_embeds = torch.cat(prompt_embeds_chunks, dim=0).contiguous()
    pooled_prompt_embeds = torch.cat(pooled_embeds_chunks, dim=0).contiguous()

    # Libera subito i modelli CLIP dalla memoria
    del tokenizer_1, tokenizer_2, text_encoder_1, text_encoder_2
    clear_memory(device)

    return prompt_embeds, pooled_prompt_embeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract CLIP-L + CLIP-G text embeddings for Derm7pt clinical prompts."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.TEXT_BATCH_SIZE,
        help=f"Batch size for unique prompt encoding (default: {config.TEXT_BATCH_SIZE}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    t0 = time.perf_counter()
    args = parse_args()

    set_seed(config.SEED)
    config.ensure_output_dirs()

    if not config.MANIFEST_CSV.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {config.MANIFEST_CSV}. Run src/01_prepare_dataset.py first."
        )

    manifest_df = pd.read_csv(config.MANIFEST_CSV)
    output_path: Path = config.TEXT_EMBEDDINGS_PT

    # Mantiene l'ordine deterministico di prima apparizione dei prompt unici
    unique_prompts: list[str] = list(dict.fromkeys(manifest_df["prompt"].astype(str).tolist()))
    prompt_to_id: dict[str, int] = {p: idx for idx, p in enumerate(unique_prompts)}

    row_index_to_prompt_id: dict[int, int] = {
        int(row.row_index): prompt_to_id[str(row.prompt)]
        for row in manifest_df.itertuples(index=False)
    }
    case_num_to_prompt_id: dict[int, int] = {
        int(row.case_num): prompt_to_id[str(row.prompt)]
        for row in manifest_df.itertuples(index=False)
    }

    device = config.get_device()
    compute_dtype = config.get_dtype(device)

    prompt_embeds, pooled_prompt_embeds = extract_unique_embeddings(
        unique_prompts=unique_prompts,
        device=device,
        compute_dtype=compute_dtype,
        batch_size=args.batch_size,
    )

    payload = {
        "prompt_embeds": prompt_embeds,
        "pooled_prompt_embeds": pooled_prompt_embeds,
        "unique_prompts": unique_prompts,
        "prompt_to_id": prompt_to_id,
        "row_index_to_prompt_id": row_index_to_prompt_id,
        "case_num_to_prompt_id": case_num_to_prompt_id,
        "meta": {
            "model_id": config.MODEL_ID,
            "seq_len": config.TEXT_SEQ_LEN,
            "clip_embed_dim": config.CLIP_EMBED_DIM,
            "joint_attention_dim": config.JOINT_ATTENTION_DIM,
            "pooled_embed_dim": config.POOLED_EMBED_DIM,
            "num_cases": len(manifest_df),
            "num_unique_prompts": len(unique_prompts),
            "storage_dtype": "float16",
            "compute_dtype": str(compute_dtype),
            "diffusers_version": diffusers.__version__,
            "transformers_version": transformers.__version__,
        },
    }

    torch.save(payload, output_path)
    elapsed = time.perf_counter() - t0
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"Step 2 completato in {elapsed:.2f}s: salvato {output_path} "
        f"({len(unique_prompts)} prompt unici, {file_size_mb:.2f} MB)."
    )
