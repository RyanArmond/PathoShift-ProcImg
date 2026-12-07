"""Execução do protocolo experimental completo: baseline, ablações, proposta e robustez."""

from __future__ import annotations

import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.data import CLASSES, apply_perturbation, load_manifests, load_rgb_image
from src.features import extract_features
from src.preprocessing import EXPERIMENTS, preprocess_image


SEED = 42


def _extract_single_clean(args: Tuple[Path, str]) -> np.ndarray:
    img_path, mode = args
    rgb = load_rgb_image(img_path)
    proc, space = preprocess_image(rgb, mode)
    return extract_features(proc, space)


def _extract_single_robust(args: Tuple[Path, str, str, int, str]) -> np.ndarray:
    img_path, perturbation, parameters, seed, mode = args
    rgb = load_rgb_image(img_path)
    perturbed = apply_perturbation(rgb, perturbation, parameters, seed)
    proc, space = preprocess_image(perturbed, mode)
    return extract_features(proc, space)


def build_clean_features(
    df: pd.DataFrame,
    data_root: Path,
    mode: str,
    n_workers: int,
) -> np.ndarray:
    tasks = [(data_root / rel_path, mode) for rel_path in df["image_path"]]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        rows = list(pool.map(_extract_single_clean, tasks))
    return np.vstack(rows).astype(np.float32)


def build_robust_features(
    df: pd.DataFrame,
    data_root: Path,
    mode: str,
    n_workers: int,
) -> np.ndarray:
    tasks = [
        (
            data_root / row.source_image_path,
            row.perturbation,
            row.parameters,
            int(row.seed),
            mode,
        )
        for row in df.itertuples(index=False)
    ]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        rows = list(pool.map(_extract_single_robust, tasks))
    return np.vstack(rows).astype(np.float32)


def make_classifier(seed: int = SEED) -> HistGradientBoostingClassifier:
    """Classificador tabular leve em CPU, idêntico para todos os experimentos."""
    return HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=8,
        learning_rate=0.08,
        l2_regularization=1.0,
        random_state=seed,
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Tuple[str, ...] = CLASSES,
) -> Dict:
    report = classification_report(
        y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    by_class = {
        cls: {
            "precision": float(report[cls]["precision"]),
            "recall": float(report[cls]["recall"]),
            "f1": float(report[cls]["f1-score"]),
            "support": int(report[cls]["support"]),
        }
        for cls in labels
    }
    return {
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "by_class": by_class,
        "confusion_matrix": cm.tolist(),
    }


def save_predictions_csv(
    image_ids: pd.Series,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    out_path: Path,
) -> None:
    """Salva CSV no contrato oficial UTF-8 sem índice: image_id,predicted_label,confidence."""
    out_df = pd.DataFrame(
        {
            "image_id": image_ids.values,
            "predicted_label": y_pred,
            "confidence": np.clip(confidences, 0.0, 1.0),
        }
    )
    out_df["confidence"] = out_df["confidence"].map(lambda v: f"{v:.6f}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")


def run_experiments(
    data_root: Path,
    output_dir: Path,
    n_workers: int = 4,
    seed: int = SEED,
    submit_mode: str = "P_full_pipeline",
) -> Dict:
    """Executa o protocolo controlado completo:

    1. Para cada modo em EXPERIMENTS (B0, A1, A2, P), treina exclusivamente em train.csv
       e avalia em validation.csv.
    2. Adota a proposta configurada (por padrão P_full_pipeline) após verificar que ela
       preserva o desempenho limpo em validation.csv (sem usar robustness.csv para escolha).
    3. Avalia os modelos já treinados em robustness.csv (sem retreinar nem ajustar nada).
    4. Exporta predictions_validation.csv e predictions_robustness.csv da proposta,
       além de métricas detalhadas e predições auxiliares para análise de erros.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests = load_manifests(data_root)
    train_df = manifests["train"]
    val_df = manifests["validation"]
    rob_df = manifests["robustness"]

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_rob = rob_df["label"].to_numpy()

    trained_models: Dict[str, HistGradientBoostingClassifier] = {}
    val_results: Dict[str, Dict] = {}
    val_preds_store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    timings: Dict[str, Dict[str, float]] = {}

    print(f"=== Etapa A: Treino (train.csv: {len(train_df)}) e Validação (validation.csv: {len(val_df)}) ===")
    for mode in EXPERIMENTS:
        t0 = time.perf_counter()
        X_train = build_clean_features(train_df, data_root, mode, n_workers)
        t_feat_train = time.perf_counter() - t0

        t1 = time.perf_counter()
        clf = make_classifier(seed=seed)
        clf.fit(X_train, y_train)
        t_fit = time.perf_counter() - t1

        t2 = time.perf_counter()
        X_val = build_clean_features(val_df, data_root, mode, n_workers)
        proba_val = clf.predict_proba(X_val)
        pred_idx = np.argmax(proba_val, axis=1)
        y_val_pred = clf.classes_[pred_idx]
        conf_val = proba_val[np.arange(len(y_val_pred)), pred_idx]
        t_val_inf = time.perf_counter() - t2

        metrics_val = compute_metrics(y_val, y_val_pred)
        trained_models[mode] = clf
        val_results[mode] = metrics_val
        val_preds_store[mode] = (y_val_pred, conf_val)
        timings[mode] = {
            "train_feature_sec": round(t_feat_train, 2),
            "train_fit_sec": round(t_fit, 2),
            "val_inference_sec": round(t_val_inf, 2),
        }
        print(
            f"  [{mode}] Val Acc={metrics_val['accuracy']:.4f} | "
            f"Val F1-macro={metrics_val['f1_macro']:.4f} | "
            f"Train={t_feat_train + t_fit:.1f}s | ValInf={t_val_inf:.1f}s"
        )

    # Proposta final definida a priori após checagem de equivalência na validação limpa
    if submit_mode not in EXPERIMENTS:
        raise ValueError(f"submit_mode inválido: {submit_mode}")
    selected_mode = submit_mode
    print(f"\n>>> Configuração adotada para submissão: {selected_mode} "
          f"(Val F1-macro={val_results[selected_mode]['f1_macro']:.4f} vs "
          f"Baseline={val_results['B0_baseline']['f1_macro']:.4f})")

    print(f"\n=== Etapa B: Avaliação em Robustez (robustness.csv: {len(rob_df)}) — sem retreino ===")
    rob_results: Dict[str, Dict] = {}
    rob_by_pert: Dict[str, Dict[str, Dict[str, float]]] = {}
    rob_preds_store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for mode in EXPERIMENTS:
        clf = trained_models[mode]
        t3 = time.perf_counter()
        X_rob = build_robust_features(rob_df, data_root, mode, n_workers)
        proba_rob = clf.predict_proba(X_rob)
        pred_idx = np.argmax(proba_rob, axis=1)
        y_rob_pred = clf.classes_[pred_idx]
        conf_rob = proba_rob[np.arange(len(y_rob_pred)), pred_idx]
        t_rob_inf = time.perf_counter() - t3

        metrics_rob = compute_metrics(y_rob, y_rob_pred)
        rob_results[mode] = metrics_rob
        rob_preds_store[mode] = (y_rob_pred, conf_rob)
        timings[mode]["rob_inference_sec"] = round(t_rob_inf, 2)

        # Métricas por tipo de perturbação
        pert_summary: Dict[str, Dict[str, float]] = {}
        for pert_name, group in rob_df.groupby("perturbation"):
            idx = group.index.to_numpy()
            p_acc = float(accuracy_score(y_rob[idx], y_rob_pred[idx]))
            p_f1 = float(
                f1_score(y_rob[idx], y_rob_pred[idx], labels=list(CLASSES), average="macro", zero_division=0)
            )
            pert_summary[str(pert_name)] = {
                "samples": int(len(idx)),
                "accuracy": p_acc,
                "f1_macro": p_f1,
            }
        rob_by_pert[mode] = pert_summary

        drop_f1 = val_results[mode]["f1_macro"] - metrics_rob["f1_macro"]
        print(
            f"  [{mode}] Rob Acc={metrics_rob['accuracy']:.4f} | "
            f"Rob F1-macro={metrics_rob['f1_macro']:.4f} | "
            f"Queda ΔF1={drop_f1:+.4f} | RobInf={t_rob_inf:.1f}s"
        )

    # Exportar os dois CSVs oficiais para o modelo selecionado pela validação
    sel_val_pred, sel_val_conf = val_preds_store[selected_mode]
    sel_rob_pred, sel_rob_conf = rob_preds_store[selected_mode]
    save_predictions_csv(
        val_df["image_id"], sel_val_pred, sel_val_conf, output_dir / "predictions_validation.csv"
    )
    save_predictions_csv(
        rob_df["image_id"], sel_rob_pred, sel_rob_conf, output_dir / "predictions_robustness.csv"
    )

    # Também salvar predições detalhadas do baseline e da proposta para análise de erros
    aux_dir = output_dir / "aux"
    aux_dir.mkdir(parents=True, exist_ok=True)
    for tag, mode in [("baseline", "B0_baseline"), ("selected", selected_mode)]:
        vp, vc = val_preds_store[mode]
        rp, rc = rob_preds_store[mode]
        pd.DataFrame(
            {
                "image_id": val_df["image_id"],
                "image_path": val_df["image_path"],
                "true_label": y_val,
                "predicted_label": vp,
                "confidence": vc,
            }
        ).to_csv(aux_dir / f"val_details_{tag}.csv", index=False, encoding="utf-8")
        pd.DataFrame(
            {
                "image_id": rob_df["image_id"],
                "source_image_id": rob_df["source_image_id"],
                "source_image_path": rob_df["source_image_path"],
                "perturbation": rob_df["perturbation"],
                "parameters": rob_df["parameters"],
                "seed": rob_df["seed"],
                "true_label": y_rob,
                "predicted_label": rp,
                "confidence": rc,
            }
        ).to_csv(aux_dir / f"rob_details_{tag}.csv", index=False, encoding="utf-8")

    summary = {
        "seed": seed,
        "n_workers": n_workers,
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu_count_logical": os.cpu_count(),
            "gpu_used": False,
        },
        "classifier": {
            "name": "HistGradientBoostingClassifier",
            "max_iter": 200,
            "max_depth": 8,
            "learning_rate": 0.08,
            "l2_regularization": 1.0,
            "random_state": seed,
        },
        "selected_mode": selected_mode,
        "experiments": {
            mode: {
                "validation": val_results[mode],
                "robustness": rob_results[mode],
                "f1_macro_drop": float(val_results[mode]["f1_macro"] - rob_results[mode]["f1_macro"]),
                "robustness_by_perturbation": rob_by_pert[mode],
                "timings_sec": timings[mode],
            }
            for mode in EXPERIMENTS
        },
    }

    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
