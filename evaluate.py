"""
PathoShift - Módulo de Avaliação e Análise de Erros
=================================================

Este módulo é responsável por:
1. Comparar as predições geradas (`predictions.jsonl`) com os rótulos reais (`manifest.jsonl`).
2. Calcular métricas por classe (Precision, Recall, F1-Score, Support) e globais (Macro-F1, Acurácia).
3. Gerar e estruturar a Matriz de Confusão.
4. Identificar e categorizar casos de erro (Error Analysis), destacando misclassifications
   com alta confiança para auditoria diagnóstica histopatológica.
5. Persistir os resultados em `metrics.json` de forma auditável.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score


def load_jsonl_records(file_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Carrega uma lista de dicionários a partir de um arquivo JSON Lines (.jsonl)."""
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"Arquivo JSON Lines não encontrado: {p}")
        
    records = []
    with open(p, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"Linha {idx} inválida em {p}: {e}")
    return records


def evaluate_pipeline(
    manifest_path: Union[str, Path],
    predictions_path: Union[str, Path],
    output_metrics_path: Union[str, Path],
    logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """
    Executa a avaliação quantitativa e qualitativa do pipeline (Comando 'evaluate'):
    1. Cruza os dados do manifesto e das predições pelo `tile_id` ou `image_path`.
    2. Calcula relatórios de métricas por classe e Macro-F1 via scikit-learn.
    3. Constrói a matriz de confusão estruturada.
    4. Gera o relatório de análise de erros com ordenação por gravidade/confiança.
    5. Persiste `metrics.json`.
    
    Args:
        manifest_path (str ou Path): Caminho para o manifest.jsonl (ground truth).
        predictions_path (str ou Path): Caminho para predictions.jsonl.
        output_metrics_path (str ou Path): Caminho de saída para metrics.json.
        logger (logging.Logger, opcional): Logger de auditoria.
        
    Returns:
        Dict[str, Any]: Dicionário com todas as métricas calculadas.
    """
    if logger is None:
        logger = logging.getLogger("PathoShift.Evaluate")

    manifest_records = load_jsonl_records(manifest_path)
    predictions_records = load_jsonl_records(predictions_path)

    # Indexação por tile_id (ou fallback para image_path)
    gt_map = {}
    for r in manifest_records:
        t_id = r.get("tile_id")
        label = r.get("label")
        if t_id and label is not None:
            gt_map[t_id] = {
                "ground_truth": str(label),
                "image_path": r.get("image_path"),
                "relative_path": r.get("relative_path"),
                "tissue_ratio": r.get("tissue_ratio")
            }

    if not gt_map:
        raise ValueError(
            "Nenhum rótulo real (ground truth) anotado foi encontrado no arquivo de manifesto. "
            "Certifique-se de que os tiles de entrada possuem anotações de classe."
        )

    matched_y_true: List[str] = []
    matched_y_pred: List[str] = []
    error_instances: List[Dict[str, Any]] = []

    for pred_rec in predictions_records:
        t_id = pred_rec.get("tile_id")
        if t_id in gt_map:
            true_label = gt_map[t_id]["ground_truth"]
            predicted_class = str(pred_rec.get("predicted_class"))
            conf = float(pred_rec.get("confidence", 0.0))
            probs = pred_rec.get("probabilities", {})

            matched_y_true.append(true_label)
            matched_y_pred.append(predicted_class)

            # Detecção de Erro de Classificação (Misclassification)
            if true_label != predicted_class:
                error_instances.append({
                    "tile_id": t_id,
                    "image_path": pred_rec.get("image_path", gt_map[t_id]["image_path"]),
                    "ground_truth": true_label,
                    "predicted_class": predicted_class,
                    "confidence": round(conf, 4),
                    "probabilities": probs,
                    "tissue_ratio": gt_map[t_id]["tissue_ratio"]
                })

    total_evaluated = len(matched_y_true)
    if total_evaluated == 0:
        raise ValueError("Nenhum par correspondente entre manifesto e predições foi encontrado para avaliação.")

    # Ordena os exemplos de erro pela confiança (erros mais confiantes/críticos no topo)
    error_instances.sort(key=lambda x: x["confidence"], reverse=True)

    # Determinação das classes presentes
    unique_labels = sorted(list(set(matched_y_true) | set(matched_y_pred)))

    # Cálculo do classification report via scikit-learn
    clf_report = classification_report(
        y_true=matched_y_true,
        y_pred=matched_y_pred,
        labels=unique_labels,
        output_dict=True,
        zero_division=0
    )

    acc = float(accuracy_score(matched_y_true, matched_y_pred))
    macro_f1 = float(f1_score(matched_y_true, matched_y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(matched_y_true, matched_y_pred, average="weighted", zero_division=0))

    # Matriz de Confusão
    cm = confusion_matrix(matched_y_true, matched_y_pred, labels=unique_labels)
    cm_matrix_list = cm.tolist()

    # Estruturação por classe
    per_class = {}
    for lbl in unique_labels:
        if lbl in clf_report:
            per_class[lbl] = {
                "precision": round(clf_report[lbl]["precision"], 4),
                "recall": round(clf_report[lbl]["recall"], 4),
                "f1_score": round(clf_report[lbl]["f1-score"], 4),
                "support": int(clf_report[lbl]["support"])
            }

    metrics_output = {
        "summary": {
            "total_samples_evaluated": total_evaluated,
            "total_errors": len(error_instances),
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "classes": unique_labels
        },
        "per_class_metrics": per_class,
        "confusion_matrix": {
            "labels": unique_labels,
            "matrix": cm_matrix_list
        },
        "error_analysis": {
            "error_rate": round(len(error_instances) / total_evaluated, 4),
            "total_misclassifications": len(error_instances),
            "top_confident_errors": error_instances[:20],
            "all_errors": error_instances
        }
    }

    # Salva o arquivo metrics.json
    out_path = Path(output_metrics_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics_output, f, indent=2, ensure_ascii=False)

    # Exibição no logger
    logger.info("=" * 65)
    logger.info("RELATÓRIO DE AVALIAÇÃO DE DESEMPENHO (Entrega 1)")
    logger.info("=" * 65)
    logger.info(f"Total avaliado: {total_evaluated} tiles | Acurácia: {acc*100:.2f}% | Macro F1: {macro_f1:.4f}")
    logger.info("-" * 65)
    logger.info(f"{'Classe':<18} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
    logger.info("-" * 65)
    for lbl, m in per_class.items():
        logger.info(f"{lbl:<18} | {m['precision']:<10.4f} | {m['recall']:<10.4f} | {m['f1_score']:<10.4f} | {m['support']:<8}")
    logger.info("-" * 65)
    logger.info(f"Matriz de Confusão (Labels: {unique_labels}):")
    for row_idx, row in enumerate(cm_matrix_list):
        logger.info(f"  {unique_labels[row_idx]:<12}: {row}")
    logger.info(f"Total de erros detectados: {len(error_instances)} ({len(error_instances)/total_evaluated*100:.1f}%)")
    logger.info(f"Relatório detalhado persistido em: {out_path}")
    logger.info("=" * 65)

    return metrics_output
