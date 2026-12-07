"""Operações de processamento de imagens implementadas pelo grupo.

Inclui:
  - Filtro mediano 3x3 (redução de ruído/artefatos preservando bordas)
  - Conversão sRGB -> CIELAB (iluminante D65) em NumPy vetorizado
  - CLAHE (Contrast Limited Adaptive Histogram Equalization) próprio no canal L*
  - Pipeline configurável para os 4 experimentos controlados (B0, A1, A2, P)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter


def median_filter_3x3(rgb: np.ndarray) -> np.ndarray:
    """Aplica filtro mediano 3x3 por canal para atenuar ruído e blocos JPEG."""
    filtered = Image.fromarray(rgb, mode="RGB").filter(ImageFilter.MedianFilter(size=3))
    return np.asarray(filtered, dtype=np.uint8)


def rgb_to_lab_u8(rgb: np.ndarray) -> np.ndarray:
    """Converte imagem RGB uint8 para CIELAB (D65) reescalado para [0, 255] uint8.

    Mapeamento padrão (compatível com convenção OpenCV):
      - L* em [0, 100]   -> [0, 255]
      - a* em [-128, 127] -> [0, 255] (deslocamento +128)
      - b* em [-128, 127] -> [0, 255] (deslocamento +128)
    """
    srgb = rgb.astype(np.float32) / 255.0

    # Linearização sRGB
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    # Matriz sRGB -> CIE XYZ (D65)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)

    l_u8 = np.clip(np.round(l_star * (255.0 / 100.0)), 0, 255).astype(np.uint8)
    a_u8 = np.clip(np.round(a_star + 128.0), 0, 255).astype(np.uint8)
    b_u8 = np.clip(np.round(b_star + 128.0), 0, 255).astype(np.uint8)
    return np.stack([l_u8, a_u8, b_u8], axis=-1)


def lab_u8_to_rgb(lab_u8: np.ndarray) -> np.ndarray:
    """Conversão inversa CIELAB uint8 -> RGB uint8 (usada para visualizações antes/depois)."""
    l_star = lab_u8[..., 0].astype(np.float32) * (100.0 / 255.0)
    a_star = lab_u8[..., 1].astype(np.float32) - 128.0
    b_star = lab_u8[..., 2].astype(np.float32) - 128.0

    fy = (l_star + 16.0) / 116.0
    fx = fy + (a_star / 500.0)
    fz = fy - (b_star / 200.0)

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def inv_f(t: np.ndarray) -> np.ndarray:
        t3 = t ** 3
        return np.where(t3 > eps, t3, (116.0 * t - 16.0) / kappa)

    x = inv_f(fx) * 0.95047
    y = inv_f(fy) * 1.00000
    z = inv_f(fz) * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    lin = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def clahe_2d(
    channel: np.ndarray,
    grid_size: Tuple[int, int] = (4, 4),
    clip_limit: float = 2.0,
) -> np.ndarray:
    """Implementação própria de CLAHE (Zuiderveld) em canal uint8 2D.

    1. Divide a imagem em blocos regulares (grid_size).
    2. Calcula histograma de 256 níveis por bloco, recorta picos acima de clip_limit
       e redistribui o excesso uniformemente (preservando regiões claras/homogêneas).
    3. Constrói a CDF normalizada de cada bloco e aplica interpolação bilinear
       entre os centros dos blocos vizinhos.
    """
    h, w = channel.shape
    gh, gw = grid_size
    tile_h = h / gh
    tile_w = w / gw

    cdfs = np.empty((gh, gw, 256), dtype=np.float32)
    for gy in range(gh):
        y0 = int(round(gy * tile_h))
        y1 = int(round((gy + 1) * tile_h))
        for gx in range(gw):
            x0 = int(round(gx * tile_w))
            x1 = int(round((gx + 1) * tile_w))
            tile = channel[y0:y1, x0:x1]
            n_pixels = tile.size
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float32)

            limit = max(1.0, clip_limit * (n_pixels / 256.0))
            excess = np.maximum(hist - limit, 0.0).sum()
            hist = np.minimum(hist, limit) + (excess / 256.0)

            cdf = np.cumsum(hist)
            cdf = (cdf / cdf[-1]) * 255.0
            cdfs[gy, gx] = cdf

    # Coordenadas relativas aos centros dos blocos para interpolação bilinear
    ys = (np.arange(h, dtype=np.float32) + 0.5) / tile_h - 0.5
    xs = (np.arange(w, dtype=np.float32) + 0.5) / tile_w - 0.5
    ys = np.clip(ys, 0.0, gh - 1.0)
    xs = np.clip(xs, 0.0, gw - 1.0)

    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, gh - 1)
    x1 = np.minimum(x0 + 1, gw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]

    val = channel.astype(np.int32)
    v00 = cdfs[y0[:, None], x0[None, :], val]
    v01 = cdfs[y0[:, None], x1[None, :], val]
    v10 = cdfs[y1[:, None], x0[None, :], val]
    v11 = cdfs[y1[:, None], x1[None, :], val]

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def preprocess_image(rgb: np.ndarray, mode: str) -> Tuple[np.ndarray, str]:
    """Aplica o pré-processamento correspondente ao experimento escolhido.

    Modos suportados:
      - B0_baseline:      RGB bruto, sem transformações.
      - A1_lab_clahe:     Conversão RGB -> CIELAB + CLAHE no canal L*.
      - A2_median_rgb:    Filtro mediano 3x3 em RGB (sem conversão de espaço de cor).
      - P_full_pipeline:  Filtro mediano 3x3 + RGB -> CIELAB + CLAHE no canal L*.

    Retorna:
      (imagem_processada_u8, espaco_de_cor) onde espaco_de_cor é 'RGB' ou 'LAB'.
    """
    if mode == "B0_baseline":
        return rgb, "RGB"

    if mode == "A2_median_rgb":
        return median_filter_3x3(rgb), "RGB"

    if mode == "A1_lab_clahe":
        lab = rgb_to_lab_u8(rgb)
        lab[..., 0] = clahe_2d(lab[..., 0], grid_size=(4, 4), clip_limit=2.0)
        return lab, "LAB"

    if mode == "P_full_pipeline":
        denoised = median_filter_3x3(rgb)
        lab = rgb_to_lab_u8(denoised)
        lab[..., 0] = clahe_2d(lab[..., 0], grid_size=(4, 4), clip_limit=2.0)
        return lab, "LAB"

    raise ValueError(f"Modo de pré-processamento inválido: {mode}")


EXPERIMENTS = (
    "B0_baseline",
    "A1_lab_clahe",
    "A2_median_rgb",
    "P_full_pipeline",
)
