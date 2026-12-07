"""Análise exploratória (EDA) e geração de figuras para o relatório e apresentação."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage

from src.data import CLASSES, apply_perturbation, load_manifests, load_rgb_image
from src.preprocessing import EXPERIMENTS, lab_u8_to_rgb, preprocess_image


MODE_LABELS = {
    "B0_baseline": "B0: Baseline\n(RGB bruto)",
    "A1_lab_clahe": "A1: CIELAB\n+ CLAHE",
    "A2_median_rgb": "A2: Mediana 3×3\n(RGB)",
    "P_full_pipeline": "P: Mediana 3×3\n+ CIELAB + CLAHE",
}

PERT_LABELS = {
    "brightness_contrast": "Brilho/Contraste",
    "jpeg": "Compressão JPEG",
    "gaussian_blur": "Desfoque Gaussiano",
    "gaussian_noise": "Ruído Gaussiano",
}


def compute_eda_stats(data_root: Path, output_dir: Path) -> Dict:
    """Inspeciona dimensões, distribuição de classes e estatísticas de cor/foco no treino."""
    manifests = load_manifests(data_root)
    train_df = manifests["train"]
    val_df = manifests["validation"]
    rob_df = manifests["robustness"]

    # Amostra estratificada (50 imagens por classe = 450 tiles) para inspeção de cor/foco
    rng = np.random.default_rng(42)
    class_stats = {}
    shapes = set()
    for cls in CLASSES:
        sub = train_df[train_df["label"] == cls]
        idx = rng.choice(len(sub), size=min(50, len(sub)), replace=False)
        means, stds, lap_vars = [], [], []
        for rel_path in sub.iloc[idx]["image_path"]:
            rgb = load_rgb_image(data_root / rel_path)
            shapes.add(rgb.shape)
            means.append(rgb.mean(axis=(0, 1)))
            stds.append(rgb.std(axis=(0, 1)))
            gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            lap_vars.append(float(ndimage.laplace(gray.astype(np.float32)).var()))
        mean_rgb = np.mean(means, axis=0)
        std_rgb = np.mean(stds, axis=0)
        class_stats[cls] = {
            "mean_r": round(float(mean_rgb[0]), 1),
            "mean_g": round(float(mean_rgb[1]), 1),
            "mean_b": round(float(mean_rgb[2]), 1),
            "mean_std_rgb": round(float(np.mean(std_rgb)), 1),
            "median_laplacian_var": round(float(np.median(lap_vars)), 1),
        }

    eda = {
        "train_total": int(len(train_df)),
        "val_total": int(len(val_df)),
        "rob_total": int(len(rob_df)),
        "train_by_class": train_df["label"].value_counts().sort_index().to_dict(),
        "val_by_class": val_df["label"].value_counts().sort_index().to_dict(),
        "rob_by_perturbation": rob_df["perturbation"].value_counts().sort_index().to_dict(),
        "observed_shapes": [list(s) for s in sorted(shapes)],
        "sample_color_quality_by_class": class_stats,
    }
    with open(output_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda, f, indent=2, ensure_ascii=False)
    return eda


def plot_class_examples(data_root: Path, fig_dir: Path) -> None:
    """Figura 1: Grade 3x3 com exemplos representativos das 9 classes do PathoShift-CRC."""
    manifests = load_manifests(data_root)
    train_df = manifests["train"]

    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.2), dpi=180)
    for ax, cls in zip(axes.ravel(), CLASSES):
        row = train_df[train_df["label"] == cls].iloc[0]
        rgb = load_rgb_image(data_root / row["image_path"])
        ax.imshow(rgb)
        ax.set_title(f"{cls}", fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Exemplos Representativos das 9 Classes — PathoShift-CRC (224×224)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig1_eda_classes.png", bbox_inches="tight")
    plt.close(fig)


def plot_preprocessing_before_after(data_root: Path, fig_dir: Path) -> None:
    """Figura 2: Efeito visual do pré-processamento P sobre imagem limpa e nas 4 perturbações."""
    manifests = load_manifests(data_root)
    val_df = manifests["validation"]
    # Usa um tile de tumor (TUM) rico em textura nuclear e coloração H&E
    sample_row = val_df[val_df["label"] == "TUM"].iloc[2]
    clean = load_rgb_image(data_root / sample_row["image_path"])

    cases = [
        ("Original (Limpa)", clean),
        ("Brilho/Contraste", apply_perturbation(clean, "brightness_contrast", "brightness=0.15;contrast=1.20", 101)),
        ("JPEG (q=35)", apply_perturbation(clean, "jpeg", "quality=35", 102)),
        ("Desfoque (σ=1.2)", apply_perturbation(clean, "gaussian_blur", "sigma=1.2", 103)),
        ("Ruído (σ=12)", apply_perturbation(clean, "gaussian_noise", "stddev=12", 104)),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(11.5, 4.8), dpi=180)
    for col, (title, img) in enumerate(cases):
        lab_proc, _ = preprocess_image(img, "P_full_pipeline")
        vis_proc = lab_u8_to_rgb(lab_proc)

        axes[0, col].imshow(img)
        axes[0, col].set_title(title, fontsize=9.5, fontweight="bold")
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        axes[1, col].imshow(vis_proc)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    axes[0, 0].set_ylabel("Entrada\n(B0: RGB)", fontsize=9.5, fontweight="bold")
    axes[1, 0].set_ylabel("Após Proposta P\n(Med3×3 + LAB/CLAHE)", fontsize=9.5, fontweight="bold")
    fig.suptitle("Comparação Visual Antes e Depois do Pré-processamento (Exemplo: TUM)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "fig2_preprocessing_examples.png", bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(summary: Dict, fig_dir: Path) -> None:
    """Figura 3: Comparação controlada (Validação vs Robustez) entre B0, A1, A2 e P."""
    modes = list(EXPERIMENTS)
    val_f1 = [summary["experiments"][m]["validation"]["f1_macro"] for m in modes]
    rob_f1 = [summary["experiments"][m]["robustness"]["f1_macro"] for m in modes]
    labels = [MODE_LABELS[m] for m in modes]

    x = np.arange(len(modes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=180)
    b1 = ax.bar(x - width / 2, val_f1, width, label="Validação (limpa)", color="#2563eb")
    b2 = ax.bar(x + width / 2, rob_f1, width, label="Robustez (perturbada)", color="#ea580c")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("F1-macro", fontsize=10, fontweight="bold")
    ax.set_title("Comparação Controlada e Ablação — Validação vs. Robustez", fontsize=11.5, fontweight="bold", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.11))
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_ablation_f1.png", bbox_inches="tight")
    plt.close(fig)


def plot_perturbation_breakdown(summary: Dict, fig_dir: Path) -> None:
    """Figura 4: F1-macro por tipo de perturbação comparando todos os experimentos."""
    perts = ["brightness_contrast", "jpeg", "gaussian_blur", "gaussian_noise"]
    pert_names = [PERT_LABELS[p] for p in perts]
    modes = list(EXPERIMENTS)
    colors = ["#64748b", "#0ea5e9", "#10b981", "#7c3aed"]

    x = np.arange(len(perts))
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.0, 4.5), dpi=180)
    for i, mode in enumerate(modes):
        vals = [summary["experiments"][mode]["robustness_by_perturbation"][p]["f1_macro"] for p in perts]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=MODE_LABELS[mode].replace("\n", " "), color=colors[i])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_ylabel("F1-macro", fontsize=10, fontweight="bold")
    ax.set_title("Desempenho em Robustez por Tipo de Perturbação", fontsize=11.5, fontweight="bold", pad=44)
    ax.set_xticks(x)
    ax.set_xticklabels(pert_names, fontsize=9.5)
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16), frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_perturbation_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(summary: Dict, fig_dir: Path) -> None:
    """Figura 5: Matrizes de confusão lado a lado (Validação e Robustez) do modelo selecionado."""
    sel = summary["selected_mode"]
    cm_val = np.asarray(summary["experiments"][sel]["validation"]["confusion_matrix"])
    cm_rob = np.asarray(summary["experiments"][sel]["robustness"]["confusion_matrix"])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180)
    for ax, cm, title in [
        (axes[0], cm_val, f"Validação — {sel}"),
        (axes[1], cm_rob, f"Robustez — {sel}"),
    ]:
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticklabels(CLASSES, fontsize=8.5)
        ax.set_xlabel("Classe Prevista", fontsize=9.5)
        ax.set_ylabel("Classe Real", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        thresh = cm.max() * 0.55
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                ax.text(
                    j, i, str(val),
                    ha="center", va="center",
                    fontsize=7.5,
                    color="white" if val > thresh else "black",
                )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def plot_error_analysis(data_root: Path, output_dir: Path, fig_dir: Path) -> None:
    """Figura 6: Galeria visual de acertos confiantes, erros na validação e falhas por perturbação."""
    aux_dir = output_dir / "aux"
    val_df = pd.read_csv(aux_dir / "val_details_selected.csv")
    rob_df = pd.read_csv(aux_dir / "rob_details_selected.csv")

    # 4 acertos confiantes na validação (classes diferentes)
    correct_val = (
        val_df[val_df["true_label"] == val_df["predicted_label"]]
        .sort_values("confidence", ascending=False)
        .drop_duplicates("true_label")
        .head(4)
    )
    # 4 erros mais confiantes na validação (classes reais diferentes)
    wrong_val = (
        val_df[val_df["true_label"] != val_df["predicted_label"]]
        .sort_values("confidence", ascending=False)
        .drop_duplicates("true_label")
        .head(4)
    )
    # 4 falhas induzidas por perturbação (acertou limpa, errou perturbada — 1 de cada perturbação se possível)
    merged = rob_df.merge(
        val_df[["image_id", "predicted_label"]].rename(columns={"image_id": "source_image_id", "predicted_label": "val_pred"}),
        on="source_image_id",
        how="left",
    )
    induced = merged[
        (merged["val_pred"] == merged["true_label"]) & (merged["predicted_label"] != merged["true_label"])
    ].sort_values("confidence", ascending=False)
    induced_pick = induced.drop_duplicates("perturbation").head(4)
    if len(induced_pick) < 4:
        induced_pick = induced.head(4)

    fig, axes = plt.subplots(3, 4, figsize=(10.5, 8.2), dpi=180)
    row_titles = [
        "Acertos\n(Validação)",
        "Erros\n(Validação)",
        "Falhas por\nPerturbação",
    ]

    for col, (_, r) in enumerate(correct_val.iterrows()):
        img = load_rgb_image(data_root / r["image_path"])
        axes[0, col].imshow(img)
        axes[0, col].set_title(f"Real: {r['true_label']} | Prev: {r['predicted_label']}\nconf={r['confidence']:.2f}", fontsize=8.5, color="#15803d")
        axes[0, col].set_xticks([]); axes[0, col].set_yticks([])

    for col, (_, r) in enumerate(wrong_val.iterrows()):
        img = load_rgb_image(data_root / r["image_path"])
        axes[1, col].imshow(img)
        axes[1, col].set_title(f"Real: {r['true_label']} | Prev: {r['predicted_label']}\nconf={r['confidence']:.2f}", fontsize=8.5, color="#b91c1c")
        axes[1, col].set_xticks([]); axes[1, col].set_yticks([])

    for col, (_, r) in enumerate(induced_pick.iterrows()):
        raw = load_rgb_image(data_root / r["source_image_path"])
        pert_img = apply_perturbation(raw, r["perturbation"], r["parameters"], int(r["seed"]))
        axes[2, col].imshow(pert_img)
        short_p = PERT_LABELS.get(r["perturbation"], r["perturbation"])
        axes[2, col].set_title(f"{short_p}\nReal: {r['true_label']} → Prev: {r['predicted_label']} ({r['confidence']:.2f})", fontsize=8.0, color="#c2410c")
        axes[2, col].set_xticks([]); axes[2, col].set_yticks([])

    for row_idx, label in enumerate(row_titles):
        axes[row_idx, 0].set_ylabel(label, fontsize=9.5, fontweight="bold")

    fig.suptitle("Análise Qualitativa de Acertos, Erros na Validação e Falhas sob Perturbação", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig6_error_analysis.png", bbox_inches="tight")
    plt.close(fig)


def generate_all_artifacts(data_root: Path, output_dir: Path, summary: Dict) -> Dict:
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    eda = compute_eda_stats(data_root, output_dir)
    plot_class_examples(data_root, fig_dir)
    plot_preprocessing_before_after(data_root, fig_dir)
    plot_ablation_comparison(summary, fig_dir)
    plot_perturbation_breakdown(summary, fig_dir)
    plot_confusion_matrices(summary, fig_dir)
    plot_error_analysis(data_root, output_dir, fig_dir)
    return eda
