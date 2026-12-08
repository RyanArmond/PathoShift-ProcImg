# PathoShift-CRC — Processamento Robusto de Imagens Histopatológicas

Pipeline leve, reproduzível e **100% executável em CPU** (sem GPU e sem serviços externos) para classificação das 9 classes de tecido colorretal do pacote oficial **PathoShift-CRC** (`NCT-CRC-HE-100K-NONORM`), comparando um baseline em RGB bruto contra pré-processamento clássico de imagens (**Filtro Mediano 3×3 + CIELAB + CLAHE próprio**).

> **Aviso:** Trabalho estritamente acadêmico sobre dados públicos e anonimizados. Não possui finalidade clínica, diagnóstica ou médica.

**Repositório GitHub:** https://github.com/RyanArmond/PathoShift-ProcImg.git
**Link do Drive:** https://drive.google.com/drive/folders/12ToljZZ73FIbTNjaGqC4fq-dKkIeTVEI?usp=drive_link

---

## 1. Estrutura do Projeto

```text
.
├── README.md                      # Este guia de reprodução
├── requirements.txt               # Dependências Python mínimas
├── run_all.py                     # Executa todo o experimento (B0, A1, A2, P) + figuras
├── predictions_validation.csv     # Predições oficiais em validation.csv (Proposta P)
├── predictions_robustness.csv     # Predições oficiais em robustness.csv (Proposta P)
├── relatorio_pathoshift.pdf       # Relatório final (5 páginas, incluindo referências)
├── src/
│   ├── data.py                    # Leitura dos manifestos e perturbações determinísticas
│   ├── preprocessing.py           # Filtro Mediano 3×3, sRGB->CIELAB (D65) e CLAHE próprio
│   ├── features.py                # Extrator de 87 descritores (cor, Sobel, Laplaciano, LBP)
│   ├── pipeline.py                # Treino, ablação controlada, robustez e exportação CSV
│   └── analysis.py                # EDA e geração das 6 figuras do relatório
└── outputs/
    ├── metrics_summary.json       # Métricas completas, tempos e hardware
    ├── eda_summary.json           # Estatísticas exploratórias
    ├── eval_validation.json       # Saída oficial do evaluate_pathoshift_crc.mjs (validação)
    ├── eval_robustness.json       # Saída oficial do evaluate_pathoshift_crc.mjs (robustez)
    └── figures/                   # Figuras PNG usadas no relatório
```

---

## 2. Requisitos do Ambiente

- **Python:** 3.10+ (testado em Python 3.14.7)
- **Node.js:** 18+ (testado em v24.20.0, necessário apenas para rodar `evaluate_pathoshift_crc.mjs`)
- **Hardware mínimo:** CPU 4 núcleos, 8 GiB RAM, sem GPU.

Instalação das dependências Python:

```bash
pip install -r requirements.txt
```

---

## 3. Configuração Principal e Reprodutibilidade

- **Seed fixa:** `seed = 42` (`HistGradientBoostingClassifier` e amostragem da EDA). As perturbações de `robustness.csv` utilizam a coluna `seed` individual de cada linha do manifesto oficial.
- **Partições oficiais:** treino exclusivo em `manifests/train.csv` (9.000 tiles), validação em `manifests/validation.csv` (2.250 tiles) e teste de robustez em `manifests/robustness.csv` (2.250 perturbações determinísticas, **sem retreino nem seleção de hiperparâmetros**).
- **Experimentos controlados** (mesmo extrator de 87 atributos + mesmo classificador `HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.08, l2_regularization=1.0, random_state=42)`):
  - `B0_baseline`: RGB bruto (sem pré-processamento)
  - `A1_lab_clahe`: Conversão `sRGB -> CIELAB (D65)` + `CLAHE` próprio no canal `L*` (`grid_size=(4, 4)`, `clip_limit=2.0`)
  - `A2_median_rgb`: Filtro Mediano 3×3 em RGB
  - `P_full_pipeline` *(proposta submetida)*: Filtro Mediano 3×3 → `sRGB -> CIELAB (D65)` → `CLAHE` próprio em `L*`

---

## 4. Como Reproduzir o Experimento

Coloque o pacote oficial da disciplina (`PathoShift-CRC-images/`, contendo `manifests/` e `NCT-CRC-HE-100K-NONORM/`) na raiz do projeto (ou informe o caminho em `--data-root`) e execute:

```bash
python run_all.py --data-root PathoShift-CRC-images --output-dir outputs --workers 4 --seed 42
```

Os arquivos `outputs/predictions_validation.csv` e `outputs/predictions_robustness.csv` serão gerados no contrato UTF-8 sem índice (`image_id,predicted_label,confidence`).

### Validação no Avaliador Oficial da Disciplina

Para validar diretamente os CSVs já entregues na raiz do projeto (comandos em linha única, compatíveis com PowerShell e Bash):

```bash
node PathoShift-CRC-images/evaluate_pathoshift_crc.mjs --manifest PathoShift-CRC-images/manifests/validation.csv --predictions predictions_validation.csv --output outputs/eval_validation.json
node PathoShift-CRC-images/evaluate_pathoshift_crc.mjs --manifest PathoShift-CRC-images/manifests/robustness.csv --predictions predictions_robustness.csv --output outputs/eval_robustness.json
```

*(Caso tenha reexecutado `run_all.py` acima, os arquivos recém-gerados ficam em `outputs/predictions_validation.csv` e `outputs/predictions_robustness.csv` — basta apontar `--predictions` para eles.)*

---

## 5. Resumo dos Resultados (CPU, 4 threads, sem GPU)

| Experimento | Val F1-macro | Rob F1-macro | Queda ΔF1 | Brilho/Ctr | JPEG | Desfoque | Ruído | Inf. Robustez |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_baseline` (RGB bruto) | **0,9605** | 0,6666 | -0,2939 | 0,463 | **0,936** | 0,591 | 0,624 | 12,4 s |
| `A1_lab_clahe` (CIELAB + CLAHE) | 0,9602 | 0,6956 | -0,2646 | 0,641 | 0,899 | 0,615 | 0,592 | 18,6 s |
| `A2_median_rgb` (Mediana 3×3) | 0,9574 | 0,6829 | -0,2745 | 0,465 | 0,868 | 0,602 | **0,775** | 26,6 s |
| **`P_full_pipeline` (Submetido)** | 0,9580 | **0,7751** | **-0,1829** | **0,713** | 0,920 | **0,729** | 0,696 | 28,8 s |

- **Treino da proposta `P`:** 128,5 s (~2,1 min) em 4 threads de CPU.
- **Inferência da proposta `P`:** 33,3 s na validação e 28,8 s na robustez (limite máximo do enunciado: 10 min).
- **Hardware medido:** Windows 11, CPU 12 threads lógicos (executado com 4 threads), 32 GiB RAM, **GPU não utilizada**.

---

## 6. Fonte dos Dados

Kather, Jakob Nikolas; Halama, Niels; Marx, Alexander (2018). *100,000 histological images of human colorectal cancer and healthy tissue*. Zenodo. https://doi.org/10.5281/zenodo.1214456
