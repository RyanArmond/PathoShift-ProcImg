# PathoShift: Pipeline Acadêmico de Processamento Histopatológico
## Entrega 1: Processamento de Tiles Individuais e Infraestrutura Base

---

### 1. Visão Geral e Escopo da Entrega 1

O **PathoShift** é um pipeline modular e reprodutível desenvolvido para a análise, pré-processamento, inferência e avaliação de imagens histopatológicas coradas com Hematoxilina e Eosina (H&E).

O escopo desta **Entrega 1** é estritamente focado no nível de **tiles individuais** (patches microscópicos de alta resolução) e na infraestrutura base de engenharia de software e machine learning:
- **Offline-ready**: Operação sem qualquer dependência de rede externa para inferência, transforms ou pesos.
- **Reprodutibilidade Estrita**: Sementes pseudo-aleatórias globais fixadas (Python, NumPy, PyTorch CPU/CUDA, cuDNN determinístico e hash seeds).
- **Auditoria e Logging Contínuo**: Registro automatizado de configurações, metadados do ambiente, versões de dependências, hardware e benchmarks de custo computacional (tempo decorrido e throughput em tiles/s).
- **Conteinerização**: Pronto para Docker Linux (`amd64`).

---

### 2. Estrutura de Diretórios Recomendada

```text
ProcImg/
├── cli.py                     # Ponto de entrada CLI unificado (simula executável /pathoshift)
├── pathoshift                 # Wrapper executável shell para simulação no SO
├── data.py                    # EDA, segmentação óptica HSV, rejeição de fundo e Dataset PyTorch
├── model.py                   # Baseline CNN (ResNet18 offline), inferência em lote e persistência
├── evaluate.py                # Métricas por classe, Macro-F1, Matriz de Confusão e Error Analysis
├── utils.py                   # Reprodutibilidade (set_seed), auditoria de ambiente e temporização
├── Dockerfile                 # Contêiner Docker para plataforma linux/amd64 (100% offline)
├── requirements.txt           # Dependências congeladas com versões testadas
└── README.md                  # Especificações técnicas e guia de execução
```

---

### 3. Justificativa Teórica do Pré-Processamento Histopatológico

#### **Rejeição de Fundo Baseada em Saturação e Luminância (Espaço HSV)**
Em lâminas histopatológicas digitais coradas com Hematoxilina e Eosina (H&E):
1. **Física da Microscopia Óptica e Vidro da Lâmina**: O feixe luminoso do scanner digital atravessa desobstruído as áreas vazias da lâmina de vidro. O meio transparente/vidro possui absorção luminosa nula, gerando pixels acromáticos com luminância quase máxima ($V \to 1.0$, $R, G, B > 240$) e ausência quase total de saturação cromática ($S < 0.08$).
2. **Cromóforos do Tecido Biológico**:
   - A **Hematoxilina** cora estruturas basofílicas (núcleos ricos em ácidos nucleicos) em tons de azul/púrpura profundo, gerando alta absorção luminosa (baixo $V$) e marcada saturação de cor.
   - A **Eosina** cora o citoplasma e a matriz extracelular colágena em tons de rosa avermelhado, apresentando saturação cromática bem delimitada ($S \ge 0.10$).
3. **Impacto em Modelos de Deep Learning**: Tiles predominantemente compostos por vidro/fundo de lâmina não possuem conteúdo diagnóstico e funcionam como ruído de alta frequência e falsos positivos/negativos, enviesando o aprendizado de representações em Redes Convolucionais.
4. **Algoritmo Implementado**:
   - Conversão de cada tile para o espaço de cor HSV.
   - Identificação do fundo vítreo acromático: $(S < 0.08) \land (V > 0.90)$.
   - Definição da máscara de tecido: $\text{TissueMask} = \neg \text{IsGlass}$.
   - Aplicação de fechamento morfológico (`skimage.morphology.closing`) com elemento estruturante em disco para fechar vacúolos microscópicos.
   - Cálculo da proporção de tecido celular: $\text{tissue\_ratio} = \frac{1}{HW} \sum \text{TissueMask}$.
   - Se $\text{tissue\_ratio} < 0.50$ (ou limiar configurável), o tile é rejeitado e categorizado como artefato na EDA, não integrando o manifesto analítico.

---

### 4. Guia de Uso da Linha de Comando (CLI)

O pipeline pode ser executado diretamente através do executável `./pathoshift` ou via `python cli.py`.

#### **4.1. Preparação dos Dados e EDA (`prepare`)**
Analisa os tiles brutos, extrai estatísticas, aplica a rejeição de fundo de lâmina e gera o `manifest.jsonl`:

```bash
./pathoshift prepare --input <diretório_tiles> --output <diretório_saida> [--min-tissue-ratio 0.50] [--seed 42]
```

**Artefatos gerados no diretório de saída:**
- `manifest.jsonl`: Linhas JSON com metadados de cada tile aprovado (`tile_id`, `image_path`, `label`, `width`, `height`, `channels`, `tissue_ratio`, `checksum` MD5 e `status`).
- `eda_summary.json`: Distribuição de classes, extensões, resoluções, estatísticas de cor e contagem detalhada de artefatos rejeitados.
- `pathoshift_execution.log`: Log auditável da execução.

#### **4.2. Inferência Baseline (`predict`)**
Carrega os tiles indexados no manifesto e gera predições com scores de confiança via Softmax:

```bash
./pathoshift predict --input <manifest.jsonl> --output <predictions.jsonl> [--weights <baseline_model.pt>] [--batch-size 32] [--device cpu|cuda]
```

**Artefato gerado:**
- `predictions.jsonl`: Cada linha contém `tile_id`, `image_path`, `predicted_class`, `confidence` e dicionário completo de `probabilities` por classe.

#### **4.3. Avaliação Quantitativa e Análise de Erros (`evaluate`)**
Cruza o manifesto com as predições, calcula métricas e identifica as instâncias de erro mais graves:

```bash
./pathoshift evaluate --input <manifest.jsonl> --output <metrics.json> [--predictions <predictions.jsonl>]
```

**Artefato gerado (`metrics.json`):**
- `summary`: Acurácia, Macro-F1, F1 Ponderado e Total de amostras.
- `per_class_metrics`: Precision, Recall, F1-Score e Support para cada classe.
- `confusion_matrix`: Matriz 2D associada à lista ordenada de classes.
- `error_analysis`: Taxa de erro, total de misclassifications e listagem dos erros ranqueados pelos mais confiantes (high-confidence failures).

#### **4.4. Utilitário Offline de Treinamento (`train`)**
Permite ajustar o modelo baseline de forma supervisionada nos dados anotados do manifesto (sem internet):

```bash
./pathoshift train --input <manifest.jsonl> --output-dir <diretório_modelos> [--epochs 3] [--lr 0.0001]
```

---

### 5. Especificação dos Formatos de Saída

#### **Exemplo: `manifest.jsonl`**
```json
{"tile_id": "tile_normal_001_29c2e299", "image_path": "/caminho/normal/tile_001.png", "relative_path": "normal/tile_001.png", "label": "normal", "width": 256, "height": 256, "channels": 3, "tissue_ratio": 1.0, "checksum": "29c2e299331ebeb383ecf402fbaa9096", "status": "valid"}
```

#### **Exemplo: `predictions.jsonl`**
```json
{"tile_id": "tile_tumor_002_c45a7b12", "image_path": "/caminho/tumor/tile_002.png", "predicted_class": "tumor", "confidence": 0.9412, "probabilities": {"normal": 0.0588, "tumor": 0.9412}}
```

#### **Exemplo: `metrics.json`**
```json
{
  "summary": {
    "total_samples_evaluated": 10,
    "total_errors": 1,
    "accuracy": 0.9000,
    "macro_f1": 0.8989,
    "weighted_f1": 0.9000,
    "classes": ["normal", "tumor"]
  },
  "per_class_metrics": {
    "normal": { "precision": 1.0, "recall": 0.8, "f1_score": 0.8889, "support": 5 },
    "tumor": { "precision": 0.8333, "recall": 1.0, "f1_score": 0.9091, "support": 5 }
  },
  "confusion_matrix": {
    "labels": ["normal", "tumor"],
    "matrix": [[4, 1], [0, 5]]
  },
  "error_analysis": {
    "error_rate": 0.10,
    "total_misclassifications": 1,
    "top_confident_errors": [
      {
        "tile_id": "tile_normal_003_0a7d6ab3",
        "image_path": "/caminho/normal/tile_003.png",
        "ground_truth": "normal",
        "predicted_class": "tumor",
        "confidence": 0.7850,
        "probabilities": { "normal": 0.2150, "tumor": 0.7850 }
      }
    ]
  }
}
```

---

### 6. Conteinerização (Docker Linux amd64)

Para construir e executar a imagem em contêiner Linux `amd64`:

```bash
# Construção da imagem Docker
docker build --platform linux/amd64 -t pathoshift:latest .

# Execução do comando prepare montando os volumes locais
docker run --rm -v $(pwd)/data:/data -v $(pwd)/output:/output pathoshift:latest prepare --input /data --output /output

# Execução do predict
docker run --rm -v $(pwd)/output:/output pathoshift:latest predict --input /output/manifest.jsonl --output /output/predictions.jsonl

# Execução do evaluate
docker run --rm -v $(pwd)/output:/output pathoshift:latest evaluate --input /output/manifest.jsonl --output /output/metrics.json
```
