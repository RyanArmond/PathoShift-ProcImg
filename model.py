"""
PathoShift - Módulo de Modelagem e Inferência de Baseline
=======================================================

Este módulo implementa a arquitetura de classificação de tiles histopatológicos,
a rotina de inferência em lote com geração de scores de confiança (Softmax)
e persistência estruturada em formato JSON Lines (`predictions.jsonl`).

Requisitos Arquiteturais:
- Execução estritamente offline (sem downloads de pesos em runtime).
- Reprodutibilidade com fixação determinística de tensores.
- Suporte a GPU CUDA (se disponível) com fallback automático para CPU.
- Monitoramento de throughput (tiles/s) e custo computacional.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.models as models

from data import HistopathologyTileDataset
from utils import BenchmarkTimer


class HistopathologyClassifier(nn.Module):
    """
    Arquitetura baseline para classificação de tiles histopatológicos baseada em ResNet18.
    
    Projetada com isolamento offline: a inicialização padrão não faz download de pesos remotos,
    utilizando inicialização de Kaiming He com semente determinística caso nenhum checkpoint
    local seja fornecido.
    """

    def __init__(self, num_classes: int = 2, dropout_p: float = 0.2):
        super().__init__()
        self.num_classes = num_classes
        
        # Constrói ResNet18 sem pesos pré-treinados para evitar requisições de rede
        self.backbone = models.resnet18(weights=None)
        in_features = self.backbone.fc.in_features
        
        # Cabeçalho de classificação com regularização Dropout
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes)
        )
        
        self._init_weights()

    def _init_weights(self):
        """Inicialização determinística dos pesos do cabeçalho de classificação."""
        for m in self.backbone.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def load_model_weights(
    model: nn.Module,
    weights_path: Optional[Union[str, Path]],
    device: torch.device,
    logger: logging.Logger
) -> Tuple[nn.Module, Optional[Dict[str, int]]]:
    """
    Carrega os pesos salvos de forma segura e estritamente offline.
    
    Args:
        model (nn.Module): Modelo instanciado.
        weights_path (Path ou str, opcional): Caminho do checkpoint `.pt` ou `.pth`.
        device (torch.device): Dispositivo de execução.
        logger (logging.Logger): Logger de auditoria.
        
    Returns:
        Tuple[nn.Module, Optional[Dict[str, int]]]: (Modelo carregado, Mapeamento class_to_idx se salvo).
    """
    class_to_idx = None
    
    if weights_path is not None:
        p = Path(weights_path).resolve()
        if p.exists() and p.is_file():
            logger.info(f"Carregando checkpoint de pesos local: {p}")
            checkpoint = torch.load(p, map_location=device, weights_only=False)
            
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                model.load_state_dict(checkpoint["state_dict"])
                class_to_idx = checkpoint.get("class_to_idx")
            elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
                class_to_idx = checkpoint.get("class_to_idx")
            elif isinstance(checkpoint, dict) and not any(k.startswith("backbone.") for k in checkpoint.keys()):
                # Pode ser apenas state_dict direto
                model.load_state_dict(checkpoint)
            else:
                model.load_state_dict(checkpoint)
                
            logger.info("Pesos carregados com sucesso do checkpoint local.")
        else:
            logger.warning(
                f"Arquivo de pesos especificado não foi encontrado: {p}. "
                "Utilizando pesos inicializados determinísticamente sob a semente fixada."
            )
    else:
        logger.info(
            "Nenhum arquivo de pesos informado. Operando em modo baseline inicializado determinísticamente."
        )

    model.to(device)
    model.eval()
    return model, class_to_idx


def predict_from_manifest(
    manifest_path: Union[str, Path],
    output_predictions_path: Union[str, Path],
    weights_path: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
    device_str: Optional[str] = None,
    logger: Optional[logging.Logger] = None
) -> Path:
    """
    Executa o subcomando `predict`:
    1. Carrega o modelo baseline offline e pesos locais.
    2. Lê as imagens indexadas no manifesto `manifest.jsonl`.
    3. Gera predições em lote calculando scores de confiança via Softmax.
    4. Persiste o arquivo `predictions.jsonl`.
    
    Args:
        manifest_path (str ou Path): Caminho para o manifest.jsonl gerado no prepare.
        output_predictions_path (str ou Path): Caminho de saída para predictions.jsonl.
        weights_path (str ou Path, opcional): Caminho de checkpoint dos pesos.
        batch_size (int): Tamanho do lote de inferência.
        device_str (str, opcional): 'cuda', 'cpu', ou None para seleção automática.
        logger (logging.Logger, opcional): Logger configurado.
        
    Returns:
        Path: Caminho do arquivo predictions.jsonl gerado.
    """
    if logger is None:
        logger = logging.getLogger("PathoShift.Predict")

    manifest = Path(manifest_path).resolve()
    if not manifest.exists():
        raise FileNotFoundError(f"Manifesto não encontrado: {manifest}")

    out_pred = Path(output_predictions_path).resolve()
    out_pred.parent.mkdir(parents=True, exist_ok=True)

    # Configuração de dispositivo (offline, CPU/GPU)
    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Dispositivo de inferência selecionado: {device}")

    # Criação do Dataset a partir do manifesto
    dataset = HistopathologyTileDataset(manifest_path=manifest)
    total_samples = len(dataset)
    logger.info(f"Total de tiles válidos a processar: {total_samples}")

    if total_samples == 0:
        logger.warning("Manifesto vazio. Gerando predictions.jsonl vazio.")
        with open(out_pred, "w", encoding="utf-8") as f:
            pass
        return out_pred

    # DataLoader com prefetch
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # 0 workers garante isolamento determinístico estrito
        pin_memory=(device.type == "cuda")
    )

    num_classes = max(2, len(dataset.class_to_idx))
    model = HistopathologyClassifier(num_classes=num_classes)
    model, saved_class_to_idx = load_model_weights(model, weights_path, device, logger)

    # Sincronização do dicionário de classes
    class_to_idx = saved_class_to_idx or dataset.class_to_idx
    if not class_to_idx:
        class_to_idx = {"classe_0": 0, "classe_1": 1}
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    logger.info(f"Classes ativas no modelo: {idx_to_class}")

    timer = BenchmarkTimer(task_name="Inferência em Lote de Tiles", logger=logger)
    predictions_records: List[Dict[str, Any]] = []

    with timer:
        with torch.no_grad():
            for batch_tensors, batch_ids, batch_paths, _ in dataloader:
                batch_tensors = batch_tensors.to(device)
                logits = model(batch_tensors)
                probs = torch.softmax(logits, dim=1)

                max_probs, preds = torch.max(probs, dim=1)

                for i in range(len(batch_ids)):
                    tile_id = batch_ids[i]
                    img_p = batch_paths[i]
                    pred_idx = preds[i].item()
                    conf = max_probs[i].item()

                    pred_class = idx_to_class.get(pred_idx, f"classe_{pred_idx}")
                    class_probs = {
                        idx_to_class.get(c_idx, f"classe_{c_idx}"): round(probs[i, c_idx].item(), 4)
                        for c_idx in range(probs.size(1))
                    }

                    record = {
                        "tile_id": tile_id,
                        "image_path": img_p,
                        "predicted_class": pred_class,
                        "confidence": round(conf, 4),
                        "probabilities": class_probs
                    }
                    predictions_records.append(record)

    # Persistência das predições em JSON Lines
    with open(out_pred, "w", encoding="utf-8") as f:
        for rec in predictions_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    throughput = timer.throughput(total_samples)
    logger.info(f"Predições salvas com sucesso em: {out_pred}")
    logger.info(f"Throughput computacional: {throughput:.2f} tiles/segundo")

    return out_pred


def train_baseline_supervised(
    manifest_path: Union[str, Path],
    output_weights_dir: Union[str, Path],
    epochs: int = 3,
    lr: float = 1e-4,
    batch_size: int = 16,
    device_str: Optional[str] = None,
    logger: Optional[logging.Logger] = None
) -> Path:
    """
    Função utilitária acadêmica para ajuste supervisionado do modelo baseline
    utilizando exclusivamente os dados anotados no manifest.jsonl local (100% offline).
    
    Salva o checkpoint de pesos em `output_weights_dir/baseline_model.pt`.
    """
    if logger is None:
        logger = logging.getLogger("PathoShift.Train")

    out_dir = Path(output_weights_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dest = out_dir / "baseline_model.pt"

    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset = HistopathologyTileDataset(manifest_path=manifest_path)

    # Filtra apenas amostras anotadas
    labeled_records = [r for r in dataset.records if r.get("label") is not None]
    if len(labeled_records) < 2:
        raise ValueError("Dados insuficientes com rótulos anotados para treinamento supervisionado.")

    dataset.records = labeled_records
    num_classes = max(2, len(dataset.class_to_idx))

    model = HistopathologyClassifier(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    logger.info(f"Iniciando treinamento baseline ({epochs} épocas, {len(dataset)} amostras)...")
    model.train()

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        correct = 0
        total = 0

        for tensors, _, _, labels in dataloader:
            tensors = tensors.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(tensors)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * tensors.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = (correct / total) * 100.0
        logger.info(f"Época [{epoch}/{epochs}] - Loss: {epoch_loss:.4f} | Acurácia: {epoch_acc:.2f}%")

    checkpoint = {
        "state_dict": model.state_dict(),
        "class_to_idx": dataset.class_to_idx,
        "num_classes": num_classes
    }
    torch.save(checkpoint, weights_dest)
    logger.info(f"Pesos do modelo baseline salvos com sucesso em: {weights_dest}")
    return weights_dest
