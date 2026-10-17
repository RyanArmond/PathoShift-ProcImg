"""
PathoShift - Módulo de Utilidades, Reprodutibilidade e Logging
============================================================

Este módulo centraliza as operações de reprodutibilidade estrita (fixação de sementes aleatórias),
logging estruturado com auditoria de ambiente (versões de bibliotecas, hardware, flags de execução)
e monitoramento de custo computacional (tempo decorrido e taxa de processamento).

Desenvolvido para conformidade com pipelines acadêmicos e contêineres offline (Linux amd64).
"""

import os
import sys
import time
import random
import hashlib
import logging
import platform
from pathlib import Path
from typing import Optional, Dict, Any, Union


def set_seed(seed: int = 42) -> None:
    """
    Fixa a semente pseudo-aleatória em todas as bibliotecas relevantes para garantir
    reprodutibilidade estrita entre execuções.
    
    Afeta:
      - Python random
      - NumPy
      - PyTorch (CPU e CUDA)
      - PyTorch cuDNN (modo determinístico ativado)
      - Variável de ambiente PYTHONHASHSEED
      
    Args:
        seed (int): Valor inteiro da semente pseudo-aleatória. Default: 42.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    
    # Importações condicionais para resiliência caso os módulos ainda estejam carregando
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # Garantir comportamento determinístico no cuDNN
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def setup_logger(
    name: str = "PathoShift",
    log_file: Optional[Union[str, Path]] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    Configura e retorna um logger padronizado com saída para stdout e,
    opcionalmente, gravação em arquivo com rotação estruturada.
    
    Args:
        name (str): Nome identificador do logger.
        log_file (Path ou str, opcional): Caminho do arquivo onde os logs serão salvos.
        level (int): Nível de severidade do log (ex: logging.INFO, logging.DEBUG).
        
    Returns:
        logging.Logger: Instância configurada do logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Evita duplicação de handlers se a função for invocada múltiplas vezes
    if logger.hasHandlers():
        logger.handlers.clear()
        
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Handler para terminal (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)
    
    # Handler para arquivo se especificado
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)
        
    return logger


def get_environment_metadata() -> Dict[str, Any]:
    """
    Coleta metadados detalhados sobre o ambiente de execução:
    versões de Python, SO, arquitetura, além das bibliotecas principais
    (PyTorch, scikit-learn, scikit-image, numpy, Pillow).
    
    Returns:
        Dict[str, Any]: Dicionário com informações do sistema e pacotes instalados.
    """
    meta = {
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
    }
    
    # Versões das bibliotecas centrais do pipeline
    packages = [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("scikit-learn", "sklearn"),
        ("scikit-image", "skimage"),
        ("numpy", "numpy"),
        ("pillow", "PIL"),
    ]
    
    versions = {}
    for pkg_display, module_name in packages:
        try:
            mod = __import__(module_name)
            versions[pkg_display] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg_display] = "not_installed"
            
    meta["packages"] = versions
    
    # Informações de aceleração por hardware (CUDA/CPU)
    try:
        import torch
        meta["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            meta["cuda_device_count"] = torch.cuda.device_count()
            meta["cuda_device_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        meta["cuda_available"] = False
        
    return meta


def log_system_info(
    logger: logging.Logger,
    seed: int,
    config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Registra no logger institucional as configurações de execução, o seed fixado,
    e a auditoria completa das versões de bibliotecas e hardware.
    
    Args:
        logger (logging.Logger): Logger em que os dados serão registrados.
        seed (int): Semente aleatória utilizada.
        config (dict, opcional): Dicionário de hiperparâmetros ou argumentos CLI.
        
    Returns:
        Dict[str, Any]: Metadados do ambiente registrados.
    """
    env_info = get_environment_metadata()
    logger.info("=" * 70)
    logger.info("PathoShift - Pipeline Acadêmico de Histopatologia (Entrega 1)")
    logger.info("=" * 70)
    logger.info(f"Ambiente: {env_info['os']} ({env_info['architecture']}) | Python {env_info['python_version']}")
    
    pkgs = env_info.get("packages", {})
    pkgs_str = ", ".join([f"{k}=={v}" for k, v in pkgs.items()])
    logger.info(f"Dependências: {pkgs_str}")
    
    if env_info.get("cuda_available"):
        logger.info(f"Aceleração: GPU ativa ({env_info.get('cuda_device_name')})")
    else:
        logger.info("Aceleração: CPU (GPU não detectada ou desativada)")
        
    logger.info(f"Reprodutibilidade: Seed global fixado em {seed}")
    
    if config:
        logger.info(f"Configuração da tarefa: {config}")
        
    logger.info("-" * 70)
    return env_info


def compute_file_checksum(file_path: Union[str, Path], algorithm: str = "md5") -> str:
    """
    Calcula o hash criptográfico de um arquivo em disco em blocos (chunks)
    para garantir integridade dos dados e identificação única sem estourar memória.
    
    Args:
        file_path (str ou Path): Caminho do arquivo a ser verificado.
        algorithm (str): Algoritmo de hash ('md5', 'sha256'). Default: 'md5'.
        
    Returns:
        str: Hexdigest da soma de verificação.
    """
    path = Path(file_path)
    hasher = hashlib.md5() if algorithm == "md5" else hashlib.sha256()
    
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
            
    return hasher.hexdigest()


class BenchmarkTimer:
    """
    Context manager e temporizador para medição rigorosa de custo computacional
    e taxa de transferência (throughput) em operações de processamento e inferência.
    """
    
    def __init__(self, task_name: str = "Operação", logger: Optional[logging.Logger] = None):
        self.task_name = task_name
        self.logger = logger
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed_seconds: float = 0.0
        
    def __enter__(self):
        self.start_time = time.perf_counter()
        if self.logger:
            self.logger.info(f"Iniciando: {self.task_name}...")
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.perf_counter()
        self.elapsed_seconds = self.end_time - self.start_time
        if self.logger:
            self.logger.info(
                f"Concluído: {self.task_name} | Tempo de execução: {self.elapsed_seconds:.3f} s "
                f"({self.elapsed_seconds / 60:.2f} min)"
            )
            
    def throughput(self, total_items: int) -> float:
        """
        Calcula a taxa de processamento em itens/segundo.
        """
        if self.elapsed_seconds > 0:
            return total_items / self.elapsed_seconds
        return 0.0
