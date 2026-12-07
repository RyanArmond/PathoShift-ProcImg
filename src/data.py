"""Leitura dos manifestos oficiais do PathoShift-CRC e aplicação determinística das perturbações."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage


CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")


def load_manifests(data_root: Path) -> Dict[str, pd.DataFrame]:
    """Carrega train.csv, validation.csv e robustness.csv do pacote oficial."""
    manifests_dir = data_root / "manifests"
    train_df = pd.read_csv(manifests_dir / "train.csv")
    val_df = pd.read_csv(manifests_dir / "validation.csv")
    rob_df = pd.read_csv(manifests_dir / "robustness.csv")
    return {"train": train_df, "validation": val_df, "robustness": rob_df}


def parse_parameters(param_str: str) -> Dict[str, float]:
    """Converte strings como 'brightness=0.15;contrast=1.20' em dicionário."""
    params: Dict[str, float] = {}
    for item in str(param_str).split(";"):
        item = item.strip()
        if not item:
            continue
        key, value = item.split("=", 1)
        params[key.strip()] = float(value.strip())
    return params


def load_rgb_image(image_path: Path) -> np.ndarray:
    """Lê uma imagem TIFF e retorna um array uint8 RGB (H, W, 3)."""
    with Image.open(image_path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def apply_perturbation(
    rgb: np.ndarray,
    perturbation: str,
    parameters: str,
    seed: int,
) -> np.ndarray:
    """Aplica de forma determinística a perturbação especificada em robustness.csv.

    Perturbações suportadas:
      - brightness_contrast: ajuste linear de contraste em torno de 0.5 e deslocamento de brilho.
      - jpeg: recompressão JPEG em memória com a qualidade especificada.
      - gaussian_blur: filtragem gaussiana isotrópica com desvio-padrão sigma.
      - gaussian_noise: ruído gaussiano aditivo N(0, stddev^2) com gerador seeded por imagem.
    """
    params = parse_parameters(parameters)

    if perturbation == "brightness_contrast":
        brightness = params.get("brightness", 0.0)
        contrast = params.get("contrast", 1.0)
        arr = rgb.astype(np.float32) / 255.0
        arr = (arr - 0.5) * contrast + 0.5 + brightness
        return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)

    if perturbation == "jpeg":
        quality = int(round(params.get("quality", 75)))
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return np.asarray(decoded.convert("RGB"), dtype=np.uint8)

    if perturbation == "gaussian_blur":
        sigma = params.get("sigma", 1.0)
        blurred = ndimage.gaussian_filter(rgb.astype(np.float32), sigma=(sigma, sigma, 0.0))
        return np.clip(np.round(blurred), 0, 255).astype(np.uint8)

    if perturbation == "gaussian_noise":
        stddev = params.get("stddev", 10.0)
        rng = np.random.default_rng(int(seed))
        noise = rng.normal(0.0, stddev, size=rgb.shape).astype(np.float32)
        noisy = rgb.astype(np.float32) + noise
        return np.clip(np.round(noisy), 0, 255).astype(np.uint8)

    raise ValueError(f"Perturbação não suportada: {perturbation}")
