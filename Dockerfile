# syntax=docker/dockerfile:1
FROM --platform=linux/amd64 python:3.12-slim AS base

# Metadados de identificação
LABEL maintainer="PathoShift ML Engineering Team"
LABEL description="Pipeline acadêmico offline de processamento histopatológico (Entrega 1 - Tiles)"
LABEL version="1.0.0"

# Evita geração de .pyc desnecessários e ativa flush imediato no stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=42 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Instala dependências de sistema mínimas necessárias para processamento de imagem
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Instala dependências do Python em camada cacheada
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copia código-fonte do pipeline
COPY utils.py data.py model.py evaluate.py cli.py pathoshift ./

# Concede permissão de execução e cria link simbólico global /pathoshift
RUN chmod +x cli.py pathoshift && \
    ln -s /app/pathoshift /pathoshift && \
    ln -s /app/pathoshift /usr/local/bin/pathoshift

# Ponto de entrada padrão
ENTRYPOINT ["/pathoshift"]
CMD ["--help"]
