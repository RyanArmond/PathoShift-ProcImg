#!/usr/bin/env python3
"""
PathoShift - CLI Principal (Ponto de Entrada)
============================================

Ponto de entrada unificado para o pipeline acadêmico PathoShift (Entrega 1).
Simula o executável do sistema `/pathoshift`.

Comandos suportados:
  prepare   - Executa EDA, rejeição de fundo (HSV) e geração de manifest.jsonl
  predict   - Realiza inferência em lote com modelo baseline e gera predictions.jsonl
  evaluate  - Calcula métricas quantitativas, matriz de confusão e relatório de erros em metrics.json
  train     - (Utilitário) Treinamento supervisionado offline do modelo baseline
"""

import sys
import argparse
from pathlib import Path
from typing import List, Optional

from utils import set_seed, setup_logger, log_system_info, BenchmarkTimer
from data import prepare_dataset_and_manifest
from model import predict_from_manifest, train_baseline_supervised
from evaluate import evaluate_pipeline


def build_argparser() -> argparse.ArgumentParser:
    """Constrói a interface de linha de comando com subcomandos modulares."""
    parser = argparse.ArgumentParser(
        prog="pathoshift",
        description="PathoShift: Pipeline Acadêmico de Processamento de Imagens Histopatológicas (Entrega 1 - Tiles Individuais)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Flags globais de reprodutibilidade e logging
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente pseudo-aleatória global para garantia de reprodutibilidade estrita."
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Caminho para arquivo de log persistente. Se omitido, grava apenas no console."
    )

    subparsers = parser.add_subparsers(
        dest="command",
        title="Comandos Obrigatórios",
        description="Ações disponíveis no pipeline",
        required=True
    )

    # -------------------------------------------------------------
    # 1. Comando prepare
    # -------------------------------------------------------------
    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Executa EDA breve, rejeição justificada de fundo óptico e gera manifest.jsonl",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    prepare_parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Diretório contendo os tiles histopatológicos brutos."
    )
    prepare_parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=str,
        help="Diretório onde serão salvos o manifest.jsonl e o relatório eda_summary.json."
    )
    prepare_parser.add_argument(
        "--min-tissue-ratio",
        type=float,
        default=0.50,
        help="Fração mínima de área de tecido biológico (0.0 a 1.0) para aceitação do tile."
    )

    # -------------------------------------------------------------
    # 2. Comando predict
    # -------------------------------------------------------------
    predict_parser = subparsers.add_parser(
        "predict",
        help="Carrega o modelo baseline offline e gera predições com scores em predictions.jsonl",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    predict_parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Caminho para o arquivo manifest.jsonl gerado no comando prepare."
    )
    predict_parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=str,
        help="Caminho do arquivo predictions.jsonl a ser gerado."
    )
    predict_parser.add_argument(
        "--weights",
        "-w",
        type=str,
        default=None,
        help="Caminho do arquivo de pesos do modelo (.pt). Se não informado, utiliza baseline determinístico."
    )
    predict_parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Tamanho do lote de inferência (batch size)."
    )
    predict_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Dispositivo de computação ('cpu', 'cuda' ou automático)."
    )

    # -------------------------------------------------------------
    # 3. Comando evaluate
    # -------------------------------------------------------------
    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Calcula métricas por classe, Macro-F1, matriz de confusão e análise de erros em metrics.json",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    evaluate_parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Caminho para o manifest.jsonl com os rótulos reais (ground truth)."
    )
    evaluate_parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=str,
        help="Caminho do arquivo de saída metrics.json."
    )
    evaluate_parser.add_argument(
        "--predictions",
        "-p",
        type=str,
        default=None,
        help="Caminho para o arquivo predictions.jsonl (opcional se localizado no mesmo diretório)."
    )

    # -------------------------------------------------------------
    # 4. Comando train (Utilitário complementar offline)
    # -------------------------------------------------------------
    train_parser = subparsers.add_parser(
        "train",
        help="(Utilitário) Realiza treinamento supervisionado do baseline offline usando o manifesto",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    train_parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Caminho para o manifest.jsonl contendo tiles anotados."
    )
    train_parser.add_argument(
        "--output-dir",
        "-o",
        required=True,
        type=str,
        help="Diretório onde o checkpoint baseline_model.pt será salvo."
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Número de épocas de treinamento."
    )
    train_parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Taxa de aprendizado."
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Tamanho do lote de treinamento."
    )

    return parser


def handle_prepare(args: argparse.Namespace, logger) -> int:
    """Trata a execução do comando prepare."""
    with BenchmarkTimer("Comando prepare (EDA e Rejeição de Fundo)", logger=logger):
        manifest_path = prepare_dataset_and_manifest(
            input_dir=args.input,
            output_dir=args.output,
            min_tissue_ratio=args.min_tissue_ratio,
            logger=logger
        )
    logger.info(f"Comando prepare concluído. Manifesto disponível em: {manifest_path}")
    return 0


def handle_predict(args: argparse.Namespace, logger) -> int:
    """Trata a execução do comando predict."""
    with BenchmarkTimer("Comando predict (Inferência de Baseline)", logger=logger):
        out_preds = predict_from_manifest(
            manifest_path=args.input,
            output_predictions_path=args.output,
            weights_path=args.weights,
            batch_size=args.batch_size,
            device_str=args.device,
            logger=logger
        )
    logger.info(f"Comando predict concluído. Predições salvas em: {out_preds}")
    return 0


def handle_evaluate(args: argparse.Namespace, logger) -> int:
    """Trata a execução do comando evaluate com resolução inteligente de caminhos."""
    manifest_p = Path(args.input).resolve()
    metrics_out = Path(args.output).resolve()
    
    # Resolução do arquivo de predições
    preds_p = None
    if args.predictions:
        preds_p = Path(args.predictions).resolve()
    else:
        # Tenta localizar predictions.jsonl em locais previsíveis
        candidates = [
            metrics_out.parent / "predictions.jsonl",
            manifest_p.parent / "predictions.jsonl",
            Path("predictions.jsonl").resolve()
        ]
        for c in candidates:
            if c.exists() and c.is_file():
                preds_p = c
                logger.info(f"Arquivo de predições detectado automaticamente em: {preds_p}")
                break
                
    if preds_p is None or not preds_p.exists():
        logger.error(
            "Arquivo de predições não encontrado. "
            "Especifique explicitamente o arquivo via flag: --predictions <caminho/predictions.jsonl>"
        )
        return 1

    with BenchmarkTimer("Comando evaluate (Métricas e Análise de Erros)", logger=logger):
        evaluate_pipeline(
            manifest_path=manifest_p,
            predictions_path=preds_p,
            output_metrics_path=metrics_out,
            logger=logger
        )
    logger.info(f"Comando evaluate concluído. Métricas persistidas em: {metrics_out}")
    return 0


def handle_train(args: argparse.Namespace, logger) -> int:
    """Trata a execução do comando train."""
    with BenchmarkTimer("Comando train (Ajuste Supervisionado Baseline)", logger=logger):
        weights_path = train_baseline_supervised(
            manifest_path=args.input,
            output_weights_dir=args.output_dir,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            logger=logger
        )
    logger.info(f"Comando train concluído. Pesos salvos em: {weights_path}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Ponto de entrada principal da CLI."""
    parser = build_argparser()
    args = parser.parse_args(argv)

    # 1. Fixação de semente determinística para reprodutibilidade estrita
    set_seed(args.seed)

    # 2. Configuração de Logger com registro de metadados
    log_file = args.log_file
    if log_file is None and hasattr(args, "output"):
        # Se saída for diretório, cria arquivo de log lá dentro
        out_target = Path(args.output)
        if out_target.suffix == "":
            log_file = out_target / "pathoshift_execution.log"
        else:
            log_file = out_target.parent / "pathoshift_execution.log"

    logger = setup_logger(name="PathoShift", log_file=log_file)

    # 3. Auditoria de Ambiente e Configuração
    config_dict = vars(args)
    log_system_info(logger=logger, seed=args.seed, config=config_dict)

    # 4. Roteamento de comandos
    if args.command == "prepare":
        return handle_prepare(args, logger)
    elif args.command == "predict":
        return handle_predict(args, logger)
    elif args.command == "evaluate":
        return handle_evaluate(args, logger)
    elif args.command == "train":
        return handle_train(args, logger)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
