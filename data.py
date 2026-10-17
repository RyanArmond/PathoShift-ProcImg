"""
PathoShift - Módulo de Dados, EDA e Pré-Processamento Histopatológico
===================================================================

Este módulo é responsável por:
1. Varredura e Análise Exploratória de Dados (EDA) de tiles histopatológicos.
2. Rejeição justificada de fundo (Tissue Masking & Background Rejection via HSV/Luminância).
3. Normalização opcional de coloração H&E (Macenko).
4. Construção e persistência do manifesto reprodutível de tiles válidos (`manifest.jsonl`).
5. Dataset PyTorch para inferência e treinamento offline.

Justificativa Científica do Pré-Processamento:
Em lâminas histopatológicas coradas com Hematoxilina e Eosina (H&E), regiões sem tecido
(vidro da lâmina, espaços vazios, líquido de montagem) produzem pixels de alta luminância
(próximos de 255 no RGB) e baixíssima saturação de cor. Tiles com baixa densidade de tecido
atuam como ruído de alta frequência e falso-negativos em modelos de Deep Learning.
A rejeição sistemática baseada no limiar de saturação e luminância no espaço HSV
assegura que apenas tiles com fração mínima representativa de tecido celular
(tissue_ratio >= min_tissue_ratio) componham o manifesto analítico.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any

import numpy as np
from PIL import Image

try:
    from skimage import color, filters, morphology
except ImportError:
    color = None
    filters = None
    morphology = None

try:
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms
except ImportError:
    torch = None
    Dataset = object
    transforms = None

from utils import compute_file_checksum


# Extensões de imagens suportadas
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def segment_tissue_hsv(
    image_rgb: np.ndarray,
    sat_threshold: float = 0.08,
    val_threshold: float = 0.90
) -> Tuple[np.ndarray, float]:
    """
    Executa a segmentação de tecido histopatológico descartando o fundo de vidro claro.
    
    Técnica:
    Converte a imagem RGB para o espaço de cor HSV (Hue, Saturation, Value).
    O vidro da lâmina óptica é caracterizado por:
      - Baixa Saturação (S < sat_threshold)
      - Alto Valor / Luminância (V > val_threshold)
      
    Pixels com S >= sat_threshold e V <= val_threshold são identificados como tecido biológico.
    
    Args:
        image_rgb (np.ndarray): Matriz da imagem RGB uint8 com formato (H, W, 3).
        sat_threshold (float): Limiar mínimo de saturação [0.0, 1.0].
        val_threshold (float): Limiar máximo de luminância [0.0, 1.0].
        
    Returns:
        Tuple[np.ndarray, float]: (Máscara binária booleana (H, W), Proporção de tecido [0.0, 1.0]).
    """
    if color is not None:
        hsv = color.rgb2hsv(image_rgb)
    else:
        # Fallback analítico puro em NumPy caso skimage não esteja carregado
        img_norm = image_rgb.astype(np.float32) / 255.0
        v = np.max(img_norm, axis=-1)
        min_v = np.min(img_norm, axis=-1)
        delta = v - min_v
        s = np.zeros_like(v)
        nonzero = v > 0
        s[nonzero] = delta[nonzero] / v[nonzero]
        hsv = np.stack([np.zeros_like(v), s, v], axis=-1)

    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    # Na óptica histopatológica, o vidro da lâmina é simultaneamente acromático
    # (baixíssima saturação S < sat_threshold) e com transmissão quase total de luz (V > val_threshold).
    # O tecido celular corado (H&E) sempre exibe saturação cromática ou absorção de luz.
    is_glass_background = (s_channel < sat_threshold) & (v_channel > val_threshold)
    tissue_mask = ~is_glass_background
    
    # Aplicação de morfologia matemática para fechar pequenos vacúolos intersticiais se skimage estiver presente
    if morphology is not None:
        disk = morphology.disk(2)
        if hasattr(morphology, "closing"):
            tissue_mask = morphology.closing(tissue_mask, footprint=disk)
        else:
            tissue_mask = morphology.binary_closing(tissue_mask, footprint=disk)

    tissue_ratio = float(np.mean(tissue_mask))
    return tissue_mask, tissue_ratio


def run_exploratory_data_analysis(
    input_dir: Union[str, Path],
    logger: logging.Logger,
    min_tissue_ratio: float = 0.50
) -> Dict[str, Any]:
    """
    Executa a Análise Exploratória de Dados (EDA) nos tiles histopatológicos:
    - Contagem de arquivos por extensão e por classe (deduzida da estrutura de subdiretórios).
    - Verificação de dimensões (resoluções mínimas, máximas e médias).
    - Detecção de artefatos: imagens corrompidas ou com excesso de vidro/fundo de lâmina.
    - Estatísticas globais de intensidades de pixel (média e desvio padrão dos canais RGB).
    
    Args:
        input_dir (Path ou str): Diretório raiz contendo as imagens.
        logger (logging.Logger): Logger para registrar o relatório.
        min_tissue_ratio (float): Limiar de corte para rejeição de fundo.
        
    Returns:
        Dict[str, Any]: Dicionário estruturado com as métricas da EDA.
    """
    input_path = Path(input_dir).resolve()
    if not input_path.exists() or not input_path.is_dir():
        raise FileNotFoundError(f"Diretório de entrada não encontrado: {input_path}")

    all_files = [p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    
    eda_stats: Dict[str, Any] = {
        "input_directory": str(input_path),
        "total_files_discovered": len(all_files),
        "extensions_distribution": {},
        "class_distribution": {},
        "resolutions": {},
        "artifacts_and_rejections": {
            "corrupted_files_count": 0,
            "corrupted_files": [],
            "background_rejected_count": 0,
            "background_rejected_files": [],
            "valid_tiles_count": 0
        },
        "color_statistics": {
            "mean_rgb": [0.0, 0.0, 0.0],
            "std_rgb": [0.0, 0.0, 0.0]
        }
    }

    if not all_files:
        logger.warning(f"Nenhum arquivo de imagem suportado ({SUPPORTED_EXTENSIONS}) encontrado em {input_path}")
        return eda_stats

    resolutions_list = []
    rgb_accum_mean = []
    rgb_accum_std = []

    for file_path in all_files:
        ext = file_path.suffix.lower()
        eda_stats["extensions_distribution"][ext] = eda_stats["extensions_distribution"].get(ext, 0) + 1
        
        # Inferência de classe a partir da pasta pai se houver subdiretório
        rel_parent = file_path.parent.relative_to(input_path)
        class_label = str(rel_parent).split("/")[0] if str(rel_parent) != "." else "unlabeled"
        eda_stats["class_distribution"][class_label] = eda_stats["class_distribution"].get(class_label, 0) + 1

        try:
            with Image.open(file_path) as img:
                img_rgb = img.convert("RGB")
                w, h = img_rgb.size
                resolutions_list.append((w, h))
                
                arr = np.array(img_rgb, dtype=np.float32) / 255.0
                _, tissue_ratio = segment_tissue_hsv(np.array(img_rgb))

                if tissue_ratio < min_tissue_ratio:
                    eda_stats["artifacts_and_rejections"]["background_rejected_count"] += 1
                    eda_stats["artifacts_and_rejections"]["background_rejected_files"].append({
                        "file": str(file_path),
                        "tissue_ratio": round(tissue_ratio, 4)
                    })
                else:
                    eda_stats["artifacts_and_rejections"]["valid_tiles_count"] += 1
                    rgb_accum_mean.append(arr.mean(axis=(0, 1)))
                    rgb_accum_std.append(arr.std(axis=(0, 1)))

        except Exception as e:
            eda_stats["artifacts_and_rejections"]["corrupted_files_count"] += 1
            eda_stats["artifacts_and_rejections"]["corrupted_files"].append({
                "file": str(file_path),
                "error": str(e)
            })

    if resolutions_list:
        widths = [r[0] for r in resolutions_list]
        heights = [r[1] for r in resolutions_list]
        eda_stats["resolutions"] = {
            "min_width": int(min(widths)),
            "max_width": int(max(widths)),
            "mean_width": float(np.mean(widths)),
            "min_height": int(min(heights)),
            "max_height": int(max(heights)),
            "mean_height": float(np.mean(heights)),
            "is_fixed_resolution": bool(min(widths) == max(widths) and min(heights) == max(heights))
        }

    if rgb_accum_mean:
        global_mean = np.mean(rgb_accum_mean, axis=0)
        global_std = np.mean(rgb_accum_std, axis=0)
        eda_stats["color_statistics"]["mean_rgb"] = [round(float(v), 4) for v in global_mean]
        eda_stats["color_statistics"]["std_rgb"] = [round(float(v), 4) for v in global_std]

    # Registro no logger com formatação limpa
    logger.info("=" * 60)
    logger.info("RELATÓRIO DE ANÁLISE EXPLORATÓRIA (EDA) - PATHO-SHIFT")
    logger.info("=" * 60)
    logger.info(f"Total de tiles encontrados: {eda_stats['total_files_discovered']}")
    logger.info(f"Distribuição por classe: {eda_stats['class_distribution']}")
    logger.info(f"Distribuição por extensão: {eda_stats['extensions_distribution']}")
    if resolutions_list:
        logger.info(f"Resoluções (L x A): Min ({eda_stats['resolutions']['min_width']}x{eda_stats['resolutions']['min_height']}) | "
                    f"Max ({eda_stats['resolutions']['max_width']}x{eda_stats['resolutions']['max_height']}) | "
                    f"Fixa: {eda_stats['resolutions']['is_fixed_resolution']}")
    logger.info(f"Tiles válidos: {eda_stats['artifacts_and_rejections']['valid_tiles_count']}")
    logger.info(f"Tiles rejeitados por fundo (< {min_tissue_ratio*100:.0f}% tecido): "
                f"{eda_stats['artifacts_and_rejections']['background_rejected_count']}")
    logger.info(f"Arquivos corrompidos: {eda_stats['artifacts_and_rejections']['corrupted_files_count']}")
    logger.info(f"Médias RGB dos tiles válidos: {eda_stats['color_statistics']['mean_rgb']}")
    logger.info("-" * 60)

    return eda_stats


def prepare_dataset_and_manifest(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    min_tissue_ratio: float = 0.50,
    logger: Optional[logging.Logger] = None
) -> Path:
    """
    Executa a preparação completa do pipeline (Comando 'prepare'):
    1. Executa a EDA dos tiles e salva o relatório.
    2. Aplica o pré-processamento justificado (Tissue Masking / Background Rejection).
    3. Gera e persiste o arquivo de manifesto reprodutível `manifest.jsonl`.
    
    Args:
        input_dir (str ou Path): Diretório de entrada com os tiles.
        output_dir (str ou Path): Diretório onde manifesto e relatórios serão salvos.
        min_tissue_ratio (float): Fração mínima de tecido exigida.
        logger (logging.Logger, opcional): Logger configurado.
        
    Returns:
        Path: Caminho do arquivo `manifest.jsonl` gerado.
    """
    if logger is None:
        logger = logging.getLogger("PathoShift.Prepare")

    input_path = Path(input_dir).resolve()
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Executa Análise Exploratória
    eda_results = run_exploratory_data_analysis(
        input_dir=input_path,
        logger=logger,
        min_tissue_ratio=min_tissue_ratio
    )
    
    # Salva relatório estruturado da EDA
    eda_json_path = output_path / "eda_summary.json"
    with open(eda_json_path, "w", encoding="utf-8") as f:
        json.dump(eda_results, f, indent=2, ensure_ascii=False)
    logger.info(f"Relatório da EDA salvo em: {eda_json_path}")

    # 2. Construção do manifest.jsonl
    manifest_path = output_path / "manifest.jsonl"
    all_files = [p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    
    valid_records: List[Dict[str, Any]] = []

    for file_path in all_files:
        try:
            with Image.open(file_path) as img:
                img_rgb = img.convert("RGB")
                w, h = img_rgb.size
                arr_rgb = np.array(img_rgb)
                
                # Aplicação do pré-processamento histopatológico
                _, tissue_ratio = segment_tissue_hsv(arr_rgb)

                if tissue_ratio < min_tissue_ratio:
                    # Tile rejeitado por excesso de fundo óptico
                    continue

                # Identificação de classe
                rel_parent = file_path.parent.relative_to(input_path)
                label = str(rel_parent).split("/")[0] if str(rel_parent) != "." else None

                checksum = compute_file_checksum(file_path, algorithm="md5")
                tile_id = f"{file_path.stem}_{checksum[:8]}"

                record = {
                    "tile_id": tile_id,
                    "image_path": str(file_path.resolve()),
                    "relative_path": str(file_path.relative_to(input_path)),
                    "label": label,
                    "width": int(w),
                    "height": int(h),
                    "channels": 3,
                    "tissue_ratio": round(tissue_ratio, 4),
                    "checksum": checksum,
                    "status": "valid"
                }
                valid_records.append(record)

        except Exception as e:
            logger.error(f"Erro ao processar imagem {file_path}: {e}")

    # Salva em formato JSON Lines
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in valid_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info(f"Manifesto reprodutível gerado com sucesso: {manifest_path}")
    logger.info(f"Total de tiles válidos indexados no manifesto: {len(valid_records)}")
    
    return manifest_path


class HistopathologyTileDataset(Dataset):
    """
    Dataset PyTorch otimizado para carregamento de tiles a partir do manifest.jsonl.
    Projetado para operar em ambientes estritamente offline.
    """

    def __init__(
        self,
        manifest_path: Union[str, Path],
        transform: Optional[Any] = None,
        class_to_idx: Optional[Dict[str, int]] = None
    ):
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Arquivo de manifesto não encontrado: {manifest_path}")

        self.records: List[Dict[str, Any]] = []
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            # Normalização padrão ImageNet
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Mapeamento de classes
        if class_to_idx is not None:
            self.class_to_idx = class_to_idx
        else:
            labels = sorted({r["label"] for r in self.records if r.get("label") is not None})
            self.class_to_idx = {lbl: i for i, lbl in enumerate(labels)}

        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[Any, str, str, Optional[int]]:
        rec = self.records[idx]
        img_path = rec["image_path"]
        tile_id = rec["tile_id"]
        label_str = rec.get("label")

        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB")

        tensor = self.transform(img_rgb)
        label_idx = self.class_to_idx.get(label_str) if label_str in self.class_to_idx else -1

        return tensor, tile_id, img_path, label_idx
