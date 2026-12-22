import sys
from functools import partial
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DATASET_DIR,
    DEFAULT_BATCH_SIZE,
    FEATURES_DIR,
    IMAGE_SIZE,
    LABEL_MAP,
    SD_MODEL_ID,
    SEED,
    SPLIT_SAMPLES_PER_CLASS,
    TARGET_CLASSES,
    TIMESTEPS,
    UNET_LAYER_ORDER,
    UNET_LAYERS,
    VAE_SCALE_FACTOR,
    get_device,
)


# Dataset PyTorch che carica direttamente le immagini da data/dataset/{split}/{classe}/
class SplitImageDataset(Dataset):
    # Scansiona le cartelle delle classi in ordine deterministico e prepara le trasformazioni 256x256
    def __init__(self, split_dir: Path, start_idx: int):
        self.filepaths = []
        self.labels = []
        self.start_idx = start_idx

        for class_name in TARGET_CLASSES:
            class_dir = split_dir / class_name
            label_int = LABEL_MAP[class_name]
            image_files = sorted(class_dir.iterdir())
            for img_path in image_files:
                if img_path.is_file() and not img_path.name.startswith("."):
                    self.filepaths.append(img_path)
                    self.labels.append(label_int)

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

    # Restituisce il numero totale di immagini nello split
    def __len__(self) -> int:
        return len(self.filepaths)

    # Carica e preprocessa l'immagine restituendo tensore, etichetta e indice globale
    def __getitem__(self, idx: int):
        with Image.open(self.filepaths[idx]) as img:
            rgb_image = img.convert("RGB")
        return self.transform(rgb_image), self.labels[idx], self.start_idx + idx


# Gestore dei forward hook sui blocchi target della U-Net
class UNetHookManager:
    # Registra i forward hook su tutti i layer configurati in UNET_LAYERS
    def __init__(self, unet: UNet2DConditionModel):
        self.features = {}
        self.handles = []
        for layer_name in UNET_LAYER_ORDER:
            module = unet.get_submodule(UNET_LAYERS[layer_name])
            hook_fn = partial(self._save_gap, layer_name=layer_name)
            self.handles.append(module.register_forward_hook(hook_fn))

    # Estrae la mappa di attivazione in uscita e salva la media spaziale su CPU
    def _save_gap(self, module, inputs, output, layer_name: str):
        feat = output[0] if isinstance(output, tuple) else output
        self.features[layer_name] = feat.detach().float().mean(dim=(2, 3)).cpu()

    # Svuota il dizionario delle feature prima del forward pass successivo
    def clear(self):
        self.features.clear()

    # Rimuove tutti gli hook registrati e libera le feature in memoria
    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.features.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()


# Carica e congela VAE, scheduler DDPM e U-Net di Stable Diffusion v1.5
def load_frozen_models(device: torch.device):
    model_dtype = torch.float16 if device.type == "mps" else torch.float32

    # VAE
    vae = AutoencoderKL.from_pretrained(
        SD_MODEL_ID,
        subfolder="vae",
        torch_dtype=model_dtype,
    ).to(device)
    # SCHEDULER
    scheduler = DDPMScheduler.from_pretrained(
        SD_MODEL_ID,
        subfolder="scheduler",
    )
    # UNET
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
    return vae, scheduler, unet


# Genera rumore gaussiano deterministico per campione in modo invariante alla batch size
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
    split: str, # train, val o test
    start_idx: int, # indice per avere seed di rumore diverso
    vae: AutoencoderKL,
    scheduler: DDPMScheduler,
    unet: UNet2DConditionModel,
    hook_manager: UNetHookManager,
    device: torch.device,
) -> int:
    split_dir = DATASET_DIR / split
    model_dtype = vae.dtype
    dataset = SplitImageDataset(split_dir, start_idx=start_idx) # immagini 256x256 normalizzate a [-1, 1]
    dataloader = DataLoader( # dataloader a batch da 8
        dataset,
        batch_size=DEFAULT_BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    # costruisco dizionario unet_chunks[t][layer_name] = []
    # per i tre timestep 50, 250 e 500
    # per i 5 layer down0, wodn2, mid, up1, up3
    # ogni lista contiene il tensore per ogni batch
    unet_chunks = {}
    for t in TIMESTEPS:
        unet_chunks[t] = {}
        for layer_name in UNET_LAYER_ORDER:
            unet_chunks[t][layer_name] = []
    y_chunks = [] # vettore di etichette di ogni batch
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

            # z_0 ha dimensione (B, 4, 32, 32)
            # è il vettore latente "pulito" cioè l'immagine passata nel VAE
            z_0 = scale_factor * vae.encode(images).latent_dist.mean
            # genero il rumore gaussiano della stessa forma di z_0
            # epsilon ha dimensione (4, 32, 32) per ogni elemento del batch B
            epsilon = generate_batch_noise(
                tuple(z_0.shape[1:]),
                global_indices_list,
                device=device,
                dtype=model_dtype,
            )
            # tensore di zeri che simula l'output del text encoder CLIP
            c_empty = torch.zeros(
                (batch_len, 77, 768),
                device=device,
                dtype=model_dtype,
            )
            # etichette del batch corrente
            y_chunks.append(labels)        

            # per ogni t (50, 250 e 500)
            for t in TIMESTEPS:
                t_tensor = torch.full((batch_len,), t, device=device, dtype=torch.long,)
                # applico la formula del forward diffusion process
                # z_t è il vettore latente z_0 con l'aggiunta di rumore gaussiano
                z_t = scheduler.add_noise(z_0, epsilon, t_tensor)
                # svuoto l'hook manager dal t precedente
                hook_manager.clear()
                # eseguo il forward pass della U-Net
                # l'output non ci interessa!
                # durante il forward i 5 hook hanno intercettato le feature map intermedie,
                # applicato il GAP e salvato i vettori
                _ = unet(z_t, t_tensor, encoder_hidden_states=c_empty)

                for layer_name in UNET_LAYER_ORDER:
                    # prendo i vettori dall'hook manager
                    feat_gap = hook_manager.features[layer_name]
                    assert torch.isfinite(feat_gap).all()
                    # salvo i vettori nel dizionario
                    unet_chunks[t][layer_name].append(feat_gap)

    # tensore 1d con le etichette dello spli (train, val o test)
    y_tensor = torch.cat(y_chunks, dim=0)
    for t in TIMESTEPS:
        out_dir = FEATURES_DIR / f"t_{t}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for layer_name in UNET_LAYER_ORDER:
            # matrice 2d dove ogni riga è il vettore della feature ottenuta dopo il GAP (cioè le immagini)
            # e le colonne sono la lunghezza di questi vettori (320 o 1280)
            x_tensor = torch.cat(unet_chunks[t][layer_name], dim=0)
            # salvo tutto in un file .pt pronto da passare all'MLP per la classificazione
            torch.save(
                {"X": x_tensor, "y": y_tensor},
                out_dir / f"{split}_{layer_name}.pt",
            )

    if device.type == "mps":
        torch.mps.empty_cache()
    return len(dataset)


if __name__ == "__main__":
    torch.manual_seed(SEED)

    device = get_device()
    vae, scheduler, unet = load_frozen_models(device)

    with UNetHookManager(unet) as hook_manager:
        current_idx = 0
        for split in SPLIT_SAMPLES_PER_CLASS.keys():
            num_samples = extract_split(
                split=split,
                start_idx=current_idx,
                vae=vae,
                scheduler=scheduler,
                unet=unet,
                hook_manager=hook_manager,
                device=device,
            )
            current_idx += num_samples

    if device.type == "mps":
        torch.mps.empty_cache()

