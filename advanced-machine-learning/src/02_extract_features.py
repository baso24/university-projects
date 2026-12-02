import gc
import sys
from pathlib import Path

import pandas as pd
import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DEFAULT_BATCH_SIZE,
    FEATURES_DIR,
    IMAGE_SIZE,
    MANIFEST_PATH,
    PROJECT_ROOT,
    SD_MODEL_ID,
    SEED,
    SPLIT_SAMPLES_PER_CLASS,
    TIMESTEPS,
    UNET_LAYER_ORDER,
    UNET_LAYERS,
    VAE_SCALE_FACTOR,
    get_device,
)


# Dataset PyTorch basato sul manifest che preserva l'indice globale di ogni immagine.
class ManifestImageDataset(Dataset):
    # Inizializza metadati dei campioni e trasformazioni RGB 256x256 in [-1, 1].
    def __init__(self, split_df: pd.DataFrame):
        df_reset = split_df.reset_index(drop=True)
        self.filepaths = df_reset["filepath"].astype(str).tolist()
        self.labels = df_reset["label"].astype(int).tolist()
        self.global_indices = df_reset["global_sample_idx"].astype(int).tolist()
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

    # Restituisce il numero totale di immagini nello split.
    def __len__(self) -> int:
        return len(self.filepaths)

    # Carica e preprocessa l'immagine restituendo tensore, etichetta e indice globale.
    def __getitem__(self, idx: int):
        img_path = PROJECT_ROOT / self.filepaths[idx]
        with Image.open(img_path) as img:
            rgb_image = img.convert("RGB")
        return self.transform(rgb_image), self.labels[idx], self.global_indices[idx]


# Hook PyTorch che calcola il Global Average Pooling di un layer e lo salva su CPU.
class GapHook:
    # Salva il dizionario condiviso e il nome del layer da intercettare.
    def __init__(self, features_dict: dict, layer_name: str):
        self.features_dict = features_dict
        self.layer_name = layer_name

    # Estrae la mappa di attivazione in uscita e salva la media spaziale su CPU.
    def save_gap(self, module, inputs, output):
        if isinstance(output, tuple):
            feat = output[0]
        else:
            feat = output
        gap = feat.detach().float().mean(dim=(2, 3)).cpu()
        self.features_dict[self.layer_name] = gap


# Gestore dei forward hook sui blocchi target della U-Net.
class UNetHookManager:
    # Registra i forward hook su tutti i layer configurati in UNET_LAYERS.
    def __init__(self, unet: UNet2DConditionModel):
        self.features = {}
        self.handles = []
        named_modules = dict(unet.named_modules())
        for layer_name in UNET_LAYER_ORDER:
            module_name = UNET_LAYERS[layer_name]
            hook = GapHook(self.features, layer_name)
            handle = named_modules[module_name].register_forward_hook(hook.save_gap)
            self.handles.append(handle)

    # Svuota il dizionario delle feature prima del forward pass successivo.
    def clear(self):
        self.features.clear()

    # Rimuove tutti gli hook registrati e libera le feature in memoria.
    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.features.clear()


# Carica e congela VAE, scheduler DDPM e U-Net di Stable Diffusion v1.5 sul dispositivo target.
def load_frozen_models(device: torch.device):
    model_dtype = torch.float16 if device.type == "mps" else torch.float32
    print(f"[INFO] Dispositivo='{device}', dtype={model_dtype}.")

    vae = AutoencoderKL.from_pretrained(
        SD_MODEL_ID,
        subfolder="vae",
        torch_dtype=model_dtype,
    ).to(device)
    scheduler = DDPMScheduler.from_pretrained(
        SD_MODEL_ID,
        subfolder="scheduler",
    )
    unet = UNet2DConditionModel.from_pretrained(
        SD_MODEL_ID,
        subfolder="unet",
        torch_dtype=model_dtype,
        variant="fp16",
    ).to(device)

    vae.eval()
    unet.eval()
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    return vae, scheduler, unet, model_dtype


# Genera rumore gaussiano deterministico per campione in modo invariante alla batch size.
def generate_batch_noise(
    latent_shape: tuple[int, ...],
    global_indices: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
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

    return torch.stack(noise_samples, dim=0).to(device=device, dtype=dtype)


# Esegue l'estrazione delle feature U-Net per uno split e salva i file .pt per timestep e layer.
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
):
    dataset = ManifestImageDataset(split_df)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    unet_chunks = {}
    for t in timesteps:
        unet_chunks[t] = {}
        for layer_name in UNET_LAYER_ORDER:
            unet_chunks[t][layer_name] = []
    y_chunks = []
    scale_factor = float(getattr(vae.config, "scaling_factor", VAE_SCALE_FACTOR))

    with torch.no_grad():
        for images, labels, global_indices in tqdm(
            dataloader,
            desc=f"Estrazione [{split}]",
            unit="batch",
        ):
            batch_len = int(images.shape[0])
            global_indices_list = global_indices.tolist()
            images = images.to(device=device, dtype=model_dtype)

            z_0 = scale_factor * vae.encode(images).latent_dist.mean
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
                    assert torch.isfinite(feat_gap).all()
                    unet_chunks[t][layer_name].append(feat_gap)

                del z_t, t_tensor

            del images, z_0, epsilon, c_empty

    y_tensor = torch.cat(y_chunks, dim=0).to(dtype=torch.long)
    for t in timesteps:
        out_dir = FEATURES_DIR / f"t_{t}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for layer_name in UNET_LAYER_ORDER:
            x_tensor = torch.cat(unet_chunks[t][layer_name], dim=0).float()
            torch.save(
                {"X": x_tensor, "y": y_tensor},
                out_dir / f"{split}_{layer_name}.pt",
            )

    del unet_chunks, y_chunks, y_tensor
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


# Coordina il caricamento dei modelli congelati e l'estrazione delle feature su tutti gli split.
def main():
    torch.manual_seed(SEED)

    manifest_df = pd.read_csv(MANIFEST_PATH)
    manifest_df["global_sample_idx"] = manifest_df.index.astype(int)

    device = get_device()
    vae, scheduler, unet, model_dtype = load_frozen_models(device)

    hook_manager = UNetHookManager(unet)
    try:
        for split in SPLIT_SAMPLES_PER_CLASS.keys():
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
                timesteps=TIMESTEPS,
                batch_size=DEFAULT_BATCH_SIZE,
            )
    finally:
        hook_manager.remove_hooks()
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
