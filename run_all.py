"""Script principal para reproduzir todo o experimento PathoShift-CRC de ponta a ponta.

Uso:
    python run_all.py --data-root PathoShift-CRC-images --output-dir outputs --workers 4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.analysis import generate_all_artifacts
from src.pipeline import SEED, run_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline completo PathoShift-CRC (Processamento de Imagens)."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("PathoShift-CRC-images"),
        help="Raiz do pacote PathoShift-CRC contendo manifests/ e NCT-CRC-HE-100K-NONORM/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Diretório onde serão salvos CSVs de predição, métricas e figuras.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Número de threads de CPU para pré-processamento e extração de atributos.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Seed fixa para reprodutibilidade.",
    )
    parser.add_argument(
        "--submit-mode",
        type=str,
        default="P_full_pipeline",
        help="Configuração cujas predições são exportadas nos CSVs oficiais.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    summary = run_experiments(
        data_root=args.data_root,
        output_dir=args.output_dir,
        n_workers=args.workers,
        seed=args.seed,
        submit_mode=args.submit_mode,
    )
    print("\n=== Etapa C: Gerando EDA e figuras para o relatório ===")
    generate_all_artifacts(args.data_root, args.output_dir, summary)

    total_sec = time.perf_counter() - t0
    print(f"\nConcluído em {total_sec:.1f}s.")
    print(f"Predições salvas em: {args.output_dir / 'predictions_validation.csv'} e {args.output_dir / 'predictions_robustness.csv'}")


if __name__ == "__main__":
    main()
