"""Extração de descritores clássicos de cor e textura para patches histopatológicos."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


# Tabela pré-computada que mapeia códigos LBP 8-vizinhos (0..255) para 10 bins
# de padrões uniformes invariantes a rotação (0..8 transições/uns, 9 = não-uniforme).
def _build_riu2_lbp_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.int32)
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            lut[code] = sum(bits)
        else:
            lut[code] = 9
    return lut


_LBP_LUT = _build_riu2_lbp_lut()


def _lbp_riu2_histogram(gray: np.ndarray) -> np.ndarray:
    """Calcula histograma normalizado (10 bins) de LBP uniforme invariante a rotação (raio 1)."""
    center = gray[1:-1, 1:-1]
    neighbors = (
        gray[0:-2, 0:-2],
        gray[0:-2, 1:-1],
        gray[0:-2, 2:],
        gray[1:-1, 2:],
        gray[2:, 2:],
        gray[2:, 1:-1],
        gray[2:, 0:-2],
        gray[1:-1, 0:-2],
    )
    code = np.zeros(center.shape, dtype=np.uint8)
    for bit_idx, nb in enumerate(neighbors):
        code |= ((nb >= center).astype(np.uint8) << bit_idx)
    mapped = _LBP_LUT[code]
    hist = np.bincount(mapped.ravel(), minlength=10).astype(np.float32)
    return hist / max(hist.sum(), 1.0)


def extract_features(img_u8: np.ndarray, color_space: str) -> np.ndarray:
    """Extrai vetor compacto (87 atributos) de cor e textura.

    O mesmo protocolo de extração é aplicado igualmente ao baseline e às propostas:
      - Por canal (3 canais): média, desvio-padrão, percentis (10, 50, 90) -> 15 atributos
      - Por canal (3 canais): histograma normalizado de 16 bins          -> 48 atributos
      - Textura (Sobel): média, desvio-padrão, p90, histograma 8 bins    -> 11 atributos
      - Nitidez/bordas (Laplaciano): média abs, std, log-variância       ->  3 atributos
      - Textura local (LBP uniforme invariante a rotação, 10 bins)       -> 10 atributos
    Total: 87 atributos numéricos por imagem.
    """
    feats = []
    img_f = img_u8.astype(np.float32)

    # 1. Estatísticas e histogramas por canal
    for ch in range(3):
        plane = img_f[..., ch]
        p10, p50, p90 = np.percentile(plane, (10.0, 50.0, 90.0))
        feats.extend([float(plane.mean()), float(plane.std()), float(p10), float(p50), float(p90)])

        hist, _ = np.histogram(img_u8[..., ch], bins=16, range=(0, 256))
        hist = hist.astype(np.float32) / max(hist.sum(), 1.0)
        feats.extend(hist.tolist())

    # 2. Canal de luminância para textura
    if color_space == "LAB":
        gray = img_f[..., 0]
    else:
        gray = 0.299 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.114 * img_f[..., 2]

    # 3. Gradiente Sobel
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    grad = np.hypot(gx, gy)
    grad_p90 = float(np.percentile(grad, 90.0))
    feats.extend([float(grad.mean()), float(grad.std()), grad_p90])
    ghist, _ = np.histogram(np.clip(grad, 0.0, 400.0), bins=8, range=(0.0, 400.0))
    ghist = ghist.astype(np.float32) / max(ghist.sum(), 1.0)
    feats.extend(ghist.tolist())

    # 4. Laplaciano (foco e densidade de transições nucleares)
    lap = ndimage.laplace(gray)
    lap_var = float(lap.var())
    feats.extend([float(np.abs(lap).mean()), float(lap.std()), float(np.log1p(lap_var))])

    # 5. LBP uniforme invariante a rotação
    lbp_hist = _lbp_riu2_histogram(gray)
    feats.extend(lbp_hist.tolist())

    return np.asarray(feats, dtype=np.float32)
