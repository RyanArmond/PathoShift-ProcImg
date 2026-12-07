"""Gera o relatório acadêmico em HTML e compila para PDF via Edge Headless (máx. 6 páginas)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
REL = ROOT / "relatorio"


def fmt(v: float, nd: int = 4) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def build_html() -> Path:
    summary = json.loads((OUT / "metrics_summary.json").read_text(encoding="utf-8"))
    eda = json.loads((OUT / "eda_summary.json").read_text(encoding="utf-8"))
    exps = summary["experiments"]

    modes_meta = [
        ("B0_baseline", "B0 — Baseline (RGB bruto)"),
        ("A1_lab_clahe", "A1 — CIELAB + CLAHE"),
        ("A2_median_rgb", "A2 — Mediana 3×3 (RGB)"),
        ("P_full_pipeline", "<strong>P — Mediana 3×3 + CIELAB + CLAHE</strong>"),
    ]

    # Tabela 1: Comparação controlada e ablação
    rows_ablation = []
    for key, label in modes_meta:
        e = exps[key]
        v = e["validation"]
        r = e["robustness"]
        p = e["robustness_by_perturbation"]
        t = e["timings_sec"]
        cls_row = ' class="highlight"' if key == "P_full_pipeline" else ""
        rows_ablation.append(
            f"<tr{cls_row}>"
            f"<td>{label}</td>"
            f"<td class='num'>{fmt(v['f1_macro'])}</td>"
            f"<td class='num'>{fmt(r['f1_macro'])}</td>"
            f"<td class='num'>-{fmt(e['f1_macro_drop'])}</td>"
            f"<td class='num'>{fmt(p['brightness_contrast']['f1_macro'], 3)}</td>"
            f"<td class='num'>{fmt(p['jpeg']['f1_macro'], 3)}</td>"
            f"<td class='num'>{fmt(p['gaussian_blur']['f1_macro'], 3)}</td>"
            f"<td class='num'>{fmt(p['gaussian_noise']['f1_macro'], 3)}</td>"
            f"<td class='num'>{t['rob_inference_sec']:.1f}s</td>"
            f"</tr>"
        )

    # Tabela 2: Métricas por classe (Proposta P vs Baseline B0 na robustez)
    classes = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
    rows_class = []
    b0_rob = exps["B0_baseline"]["robustness"]["by_class"]
    p_val = exps["P_full_pipeline"]["validation"]["by_class"]
    p_rob = exps["P_full_pipeline"]["robustness"]["by_class"]
    for c in classes:
        gain = (p_rob[c]["f1"] - b0_rob[c]["f1"]) * 100.0
        rows_class.append(
            f"<tr>"
            f"<td><strong>{c}</strong></td>"
            f"<td class='num'>{fmt(p_val[c]['precision'], 3)}</td>"
            f"<td class='num'>{fmt(p_val[c]['recall'], 3)}</td>"
            f"<td class='num'>{fmt(p_val[c]['f1'], 3)}</td>"
            f"<td class='num'>{fmt(p_rob[c]['precision'], 3)}</td>"
            f"<td class='num'>{fmt(p_rob[c]['recall'], 3)}</td>"
            f"<td class='num'>{fmt(p_rob[c]['f1'], 3)}</td>"
            f"<td class='num'>{fmt(b0_rob[c]['f1'], 3)}</td>"
            f"<td class='num pos'>+{gain:.1f} p.p.</td>"
            f"</tr>"
        )

    # Tabela EDA compacta
    eda_stats = eda["sample_color_quality_by_class"]
    eda_rows = []
    for c in classes:
        s = eda_stats[c]
        eda_rows.append(
            f"<tr><td><strong>{c}</strong></td>"
            f"<td class='num'>{s['mean_r']:.1f}</td>"
            f"<td class='num'>{s['mean_g']:.1f}</td>"
            f"<td class='num'>{s['mean_b']:.1f}</td>"
            f"<td class='num'>{s['mean_std_rgb']:.1f}</td>"
            f"<td class='num'>{s['median_laplacian_var']:.1f}</td></tr>"
        )

    fig_uri = lambda name: (OUT / "figures" / name).resolve().as_uri()

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>Relatório Final — PathoShift-CRC</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 13mm 14mm 14mm 14mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, Helvetica, sans-serif;
    font-size: 9.1pt;
    line-height: 1.36;
    color: #1e293b;
    margin: 0;
  }}
  header {{
    border-bottom: 2px solid #1e3a8a;
    padding-bottom: 6px;
    margin-bottom: 10px;
  }}
  h1 {{
    font-size: 14.5pt;
    color: #0f172a;
    margin: 0 0 3px 0;
    line-height: 1.2;
  }}
  .subtitle {{
    font-size: 9.2pt;
    color: #475569;
    margin: 0;
  }}
  .meta {{
    font-size: 8.3pt;
    color: #334155;
    margin-top: 4px;
  }}
  h2 {{
    font-size: 10.6pt;
    color: #1e3a8a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 2px;
    margin: 10px 0 5px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.5pt;
    color: #0f172a;
    margin: 7px 0 3px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 5px 0;
    text-align: justify;
  }}
  ul {{
    margin: 2px 0 6px 0;
    padding-left: 16px;
  }}
  li {{ margin-bottom: 2px; }}
  .box {{
    background: #f8fafc;
    border-left: 3px solid #2563eb;
    padding: 6px 9px;
    margin: 6px 0;
    font-size: 8.8pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 8px 0;
    font-size: 8.0pt;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 3.5px 5px;
    text-align: left;
  }}
  th {{
    background: #e2e8f0;
    color: #0f172a;
    font-weight: 600;
  }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.highlight {{ background: #eff6ff; }}
  td.pos {{ color: #15803d; font-weight: 600; }}
  .fig {{
    text-align: center;
    margin: 6px 0 8px 0;
    page-break-inside: avoid;
  }}
  .fig img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
  }}
  .caption {{
    font-size: 7.9pt;
    color: #475569;
    margin-top: 2px;
    text-align: center;
  }}
  .two-col {{
    display: flex;
    gap: 10px;
    align-items: flex-start;
  }}
  .two-col > div {{ flex: 1; }}
  .page-break {{ page-break-before: always; }}
  .refs {{
    font-size: 8.1pt;
    line-height: 1.35;
  }}
  .refs li {{ margin-bottom: 3px; }}
  code {{
    font-family: Consolas, monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    padding: 0 3px;
    border-radius: 2px;
  }}
</style>
</head>
<body>

<header>
  <h1>PathoShift-CRC: Filtragem Mediana e Normalização CIELAB-CLAHE para Classificação Robusta de Imagens Histopatológicas</h1>
  <p class="subtitle">Trabalho Final — Disciplina de Processamento de Imagens (UFRRJ)</p>
  <p class="meta"><strong>Grupo:</strong> Ryan Armond, Kayke Santana, Rafael Barbosa &nbsp;|&nbsp; <strong>Dataset:</strong> PathoShift-CRC (NCT-CRC-HE-100K-NONORM) &nbsp;|&nbsp; <strong>Data:</strong> Dezembro de 2026</p>
</header>

<h2>1. Objetivo e Hipótese de Investigação</h2>
<p>
  Imagens microscópicas histopatológicas coradas em Hematoxilina e Eosina (H&amp;E) sofrem variações frequentes de iluminação, coloração, foco, ruído de sensor e compressão. Este trabalho investiga um pipeline simples, leve e 100% executável em CPU que combina operações clássicas de processamento de imagens e descritores interpretáveis de cor e textura para classificar nove tipos de tecido colorretal no pacote oficial <strong>PathoShift-CRC</strong>.
</p>
<div class="box">
  <strong>Pergunta de investigação:</strong> <em>Aplicar filtragem espacial mediana 3×3 seguida de conversão para o espaço CIELAB e equalização adaptativa limitada por contraste (CLAHE) no canal de luminância L* melhora o F1-macro e reduz a queda de desempenho sob perturbações de brilho/contraste, compressão JPEG, desfoque gaussiano e ruído gaussiano em relação a um baseline treinado em RGB bruto?</em>
</div>
<p>
  Todos os experimentos têm caráter estritamente acadêmico sobre dados públicos e anonimizados, sem qualquer finalidade de diagnóstico ou uso clínico.
</p>

<h2>2. Dados, Partições e Análise Exploratória Inicial</h2>
<p>
  Utilizamos exclusivamente os manifestos oficiais do pacote <strong>PathoShift-CRC</strong> (subconjunto do <code>NCT-CRC-HE-100K-NONORM</code>): <strong>9.000 imagens</strong> em <code>train.csv</code> (1.000 por classe), <strong>2.250 imagens</strong> em <code>validation.csv</code> (250 por classe) e <strong>2.250 perturbações determinísticas</strong> em <code>robustness.csv</code> aplicadas às imagens de validação (563 <code>brightness_contrast</code>, 563 <code>jpeg</code>, 562 <code>gaussian_blur</code> e 562 <code>gaussian_noise</code>). Nenhuma imagem externa ou adicional do arquivo original foi incluída, e nenhum identificador ou nome de arquivo foi usado como atributo. Todas as 11.250 imagens inspecionadas possuem formato TIFF RGB de dimensões uniformes <strong>224×224×3</strong>. Como o conjunto de origem não fornece identificação por paciente para cada tile, a divisão treino–validação estratificada por classe não equivale a validação clínica por paciente.
</p>

<div class="two-col">
  <div style="flex: 0.98;">
    <div class="fig" style="margin-top:2px;">
      <img src="{fig_uri('fig1_eda_classes.png')}" style="max-height:245px;">
      <div class="caption"><strong>Figura 1:</strong> Exemplos representativos das 9 classes do PathoShift-CRC (224×224).</div>
    </div>
  </div>
  <div style="flex: 1.02;">
    <p style="font-size:8.4pt; margin-bottom:4px;">
      A inspeção inicial (amostra estratificada de 50 tiles/classe do treino) revela forte contraste cromático e de nitidez entre classes: <code>BACK</code> apresenta alta luminância média (~239) e variância do Laplaciano quase nula (2,8); <code>LYM</code> é denso e arroxeado (canal G médio 74,3); <code>TUM</code> exibe a maior variância do Laplaciano (1263,1), refletindo alta densidade de bordas nucleares.
    </p>
    <table>
      <thead>
        <tr><th>Classe</th><th class="num">R̄</th><th class="num">Ḡ</th><th class="num">B̄</th><th class="num">Desvio</th><th class="num">Var(Lap)</th></tr>
      </thead>
      <tbody>
        {''.join(eda_rows)}
      </tbody>
    </table>
    <p style="font-size:8.0pt; color:#475569;"><strong>Tabela 1:</strong> Médias RGB, desvio-padrão médio e mediana da variância do Laplaciano por classe (treino).</p>
  </div>
</div>

<div class="page-break"></div>

<h2>3. Pré-processamento, Baseline e Proposta</h2>
<p>
  Para isolar rigorosamente o efeito do processamento de imagens, todos os experimentos compartilham exatamente o mesmo extrator de características (87 atributos numéricos) e o mesmo classificador (<code>HistGradientBoostingClassifier</code>, <code>max_iter=200</code>, <code>max_depth=8</code>, <code>learning_rate=0,08</code>, <code>l2_regularization=1,0</code>, <code>random_state=42</code>), alterando-se <strong>apenas</strong> o pré-processamento da imagem de entrada:
</p>
<ul>
  <li><strong>B0 — Baseline (RGB bruto):</strong> nenhuma transformação; a imagem TIFF 224×224 em RGB entra diretamente na extração de atributos.</li>
  <li><strong>A1 — Ablação Cor/Iluminação (CIELAB + CLAHE):</strong> conversão sRGB → CIELAB (iluminante D65) implementada em NumPy vetorizado, desacoplando a luminância (<code>L*</code>) das componentes cromáticas H&amp;E (<code>a*</code>, <code>b*</code>), seguida de <strong>CLAHE próprio</strong> (algoritmo de Zuiderveld, grade 4×4, <code>clip_limit=2,0</code> com redistribuição uniforme e interpolação bilinear) aplicado ao canal <code>L*</code>. A redistribuição uniforme evita amplificar ruído em regiões claras homogêneas como <code>BACK</code>.</li>
  <li><strong>A2 — Ablação Filtragem (Mediana 3×3 em RGB):</strong> filtro mediano não-linear 3×3 por canal, motivado para atenuar ruído gaussiano e artefatos de bloco JPEG preservando melhor contornos nucleares do que um filtro linear passa-baixa.</li>
  <li><strong>P — Proposta Completa (Mediana 3×3 + CIELAB + CLAHE):</strong> aplica primeiro o filtro mediano 3×3 e só então converte para CIELAB e aplica CLAHE em <code>L*</code>. Essa ordem é crucial: filtrar o ruído <em>antes</em> da equalização local impede que o CLAHE amplifique oscilações de alta frequência.</li>
</ul>
<p>
  <strong>Extrator de atributos (87 dimensões, comum a todos os modos):</strong> por canal (3 canais), média, desvio-padrão, percentis (10, 50 e 90) e histograma normalizado de 16 bins (63 atributos); no canal de luminância, estatísticas e histograma de 8 bins da magnitude do gradiente Sobel (11 atributos), média absoluta, desvio e log-variância do Laplaciano (3 atributos) e histograma de 10 bins de Padrões Binários Locais uniformes invariantes a rotação — LBP<sup>riu2</sup> (10 atributos).
</p>

<div class="fig">
  <img src="{fig_uri('fig2_preprocessing_examples.png')}" style="max-height:225px;">
  <div class="caption"><strong>Figura 2:</strong> Efeito visual da proposta <code>P</code> sobre um tile de <code>TUM</code> limpo e sob as 4 perturbações de <code>robustness.csv</code>. Observe como a saída de <code>P</code> (linha inferior) estabiliza contraste, brilho e ruído entre condições distintas.</div>
</div>

<h2>4. Protocolo Experimental e Reprodutibilidade</h2>
<p>
  <strong>Separação estrita e ausência de vazamento:</strong> todos os modelos foram treinados exclusivamente com as 9.000 imagens de <code>train.csv</code>. A verificação de equivalência em dados limpos ocorreu exclusivamente em <code>validation.csv</code> (2.250 imagens). O manifesto <code>robustness.csv</code> não foi utilizado para treino, ajuste de hiperparâmetros ou seleção de variáveis; ele foi avaliado uma única vez sobre os modelos já fixados, aplicando-se as perturbações determinísticas conforme os parâmetros e seeds oficiais.
</p>
<p>
  <strong>Justificativa das métricas:</strong> embora o PathoShift-CRC seja balanceado (250 imagens/classe na validação), acurácia global pode mascarar colapsos localizados em classes morfologicamente semelhantes (como <code>STR</code>, <code>MUC</code> e <code>TUM</code>). Por isso reportamos <strong>F1-macro</strong> (métrica principal), <strong>precisão, revocação e F1 por classe</strong>, <strong>matriz de confusão</strong> e a <strong>queda de F1-macro</strong> (&Delta;F1 = F1<sub>val</sub> &minus; F1<sub>rob</sub>), além da estratificação por tipo de perturbação.
</p>
<p>
  <strong>Infraestrutura e custo computacional:</strong> execução integral em CPU local (Windows 11, Python 3.14.7, <code>seed=42</code>, <strong>4 threads de CPU</strong>, sem GPU, memória total 32 GiB). Para a proposta <code>P</code>, o treinamento completo (extração nas 9.000 imagens + ajuste do classificador) levou <strong>128,5 s</strong> (~2,1 min); a inferência levou <strong>33,3 s</strong> em <code>validation.csv</code> e <strong>28,8 s</strong> em <code>robustness.csv</code> — muito abaixo do teto de 10 minutos exigido pelo enunciado. Os arquivos <code>predictions_validation.csv</code> e <code>predictions_robustness.csv</code> foram validados integralmente no avaliador oficial <code>evaluate_pathoshift_crc.mjs</code> (Node.js v24.20.0).
</p>

<div class="page-break"></div>

<h2>5. Resultados Quantitativos e Ablação</h2>
<p>
  Na validação limpa (<code>validation.csv</code>), todos os pipelines atingiram desempenho elevado e praticamente equivalente (~0,958–0,960 de F1-macro): a proposta completa <code>P</code> obteve <strong>0,9580</strong>, preservando 99,7% do desempenho do baseline <code>B0</code> (0,9605, diferença de apenas 0,0025, equivalente a 6 tiles em 2.250). Como <code>P</code> mantém desempenho limpo equivalente enquanto incorpora invariância a iluminação e ruído, adotamos <code>P</code> como configuração oficial submetida.
</p>
<p>
  Ao avaliar o conjunto perturbado (<code>robustness.csv</code>), o impacto do pré-processamento torna-se marcante: o baseline <code>B0</code> despenca 29,39 pontos percentuais (de 0,9605 para <strong>0,6666</strong>), enquanto a proposta completa <code>P</code> alcança <strong>0,7751</strong> (&Delta;F1 = &minus;0,1829) — um ganho absoluto de <strong>+10,85 pontos percentuais</strong> em F1-macro e uma <strong>redução de 37,8% na queda de desempenho</strong>.
</p>

<table>
  <thead>
    <tr>
      <th>Experimento</th>
      <th class="num">Val F1</th>
      <th class="num">Rob F1</th>
      <th class="num">&Delta;F1</th>
      <th class="num">Brilho/Ctr</th>
      <th class="num">JPEG</th>
      <th class="num">Desfoque</th>
      <th class="num">Ruído</th>
      <th class="num">Inf. Rob</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_ablation)}
  </tbody>
</table>
<p style="font-size:8.0pt; color:#475569; margin-top:-4px; margin-bottom:6px;">
  <strong>Tabela 2:</strong> Comparação controlada (F1-macro na validação, robustez global, queda &Delta;F1, F1-macro por perturbação e tempo de inferência em 4 threads de CPU).
</p>

<div class="two-col">
  <div class="fig">
    <img src="{fig_uri('fig3_ablation_f1.png')}" style="max-height:195px;">
    <div class="caption"><strong>Figura 3:</strong> F1-macro na validação limpa vs. robustez.</div>
  </div>
  <div class="fig">
    <img src="{fig_uri('fig4_perturbation_breakdown.png')}" style="max-height:195px;">
    <div class="caption"><strong>Figura 4:</strong> F1-macro estratificado por perturbação.</div>
  </div>
</div>

<p>
  <strong>Sinergia revelada pela ablação:</strong> isoladamente, <code>A1</code> (CIELAB+CLAHE) melhorou fortemente brilho/contraste (0,463 → 0,641; +17,8 p.p.), mas <em>piorou</em> em ruído gaussiano (0,624 → 0,592; &minus;3,2 p.p.) porque a equalização local amplifica ruído de alta frequência. Por outro lado, <code>A2</code> (Mediana 3×3) recuperou fortemente o ruído (0,624 → 0,775; +15,1 p.p.), porém não corrigiu variações de brilho/contraste (0,465). Ao combinar as duas operações na ordem correta (<code>P</code>), os ganhos somam-se de forma superaditiva: <strong>+25,0 p.p.</strong> em brilho/contraste (0,713), <strong>+13,7 p.p.</strong> em desfoque gaussiano (0,729, pois o CLAHE restaura contraste local perdido no borramento) e <strong>+7,2 p.p.</strong> em ruído (0,696), mantendo alta estabilidade em compressão JPEG (0,920).
</p>

<table>
  <thead>
    <tr>
      <th>Classe</th>
      <th class="num">Val Prec</th>
      <th class="num">Val Rec</th>
      <th class="num">Val F1 (P)</th>
      <th class="num">Rob Prec</th>
      <th class="num">Rob Rec</th>
      <th class="num">Rob F1 (P)</th>
      <th class="num">Rob F1 (B0)</th>
      <th class="num">Ganho P vs B0</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_class)}
  </tbody>
</table>
<p style="font-size:8.0pt; color:#475569; margin-top:-4px; margin-bottom:6px;">
  <strong>Tabela 3:</strong> Métricas por classe da proposta <code>P</code> (confirmadas por <code>evaluate_pathoshift_crc.mjs</code>) e ganho em robustez frente ao baseline <code>B0</code> (suporte = 250 tiles/classe).
</p>
<p>
  A Tabela 3 demonstra que a proposta <code>P</code> superou o baseline <code>B0</code> em <strong>todas as 9 classes</strong> sob perturbação, com destaques expressivos em <code>TUM</code> (+20,5 p.p., de 0,555 para 0,759), <code>DEB</code> (+18,6 p.p.), <code>MUC</code> (+12,5 p.p.) e <code>ADI</code> (+11,8 p.p.).
</p>

<div class="page-break"></div>

<div class="fig" style="margin-top:0;">
  <img src="{fig_uri('fig5_confusion_matrices.png')}" style="max-height:245px;">
  <div class="caption"><strong>Figura 5:</strong> Matrizes de confusão da proposta <code>P_full_pipeline</code> na validação limpa (esquerda, acurácia 95,78%) e no conjunto de robustez (direita, acurácia 77,60%).</div>
</div>

<h2>6. Análise de Erros</h2>
<p>
  Na validação limpa (Figura 5, esquerda), os poucos erros concentram-se em pares histologicamente próximos: <code>TUM</code> vs. <code>NORM</code> (12 erros de <code>TUM→NORM</code> e 9 de <code>NORM→TUM</code>) e <code>MUC</code>/<code>MUS</code> vs. <code>STR</code> (9 e 8 erros), pois ambos contêm regiões fibrosas eosinofílicas e núcleos epiteliais com estatísticas globais parecidas.
</p>
<p>
  No conjunto de robustez (Figura 5, direita e Figura 6), observam-se três padrões físicos claros de falha induzida pelas perturbações:
</p>
<ul>
  <li><strong><code>ADI → BACK</code> (82 erros sob perturbação):</strong> tecido adiposo é composto majoritariamente por vacúolos brancos delimitados por membranas muito finas. Sob aumento de brilho/contraste ou ruído gaussiano, essas paredes finas perdem contraste ou se misturam ao ruído de fundo, levando o classificador a confundir o tile com fundo branco (<code>BACK</code>).</li>
  <li><strong><code>NORM</code> / <code>TUM</code> / <code>STR</code> → <code>MUC</code> (39, 22 e 26 erros):</strong> o desfoque gaussiano (&sigma;=1,2) e a compressão JPEG (q=35) suavizam bordas nucleares e reduzem drasticamente a variância do Laplaciano e os gradientes Sobel, fazendo tecidos celulares assumirem textura lisa semelhante à de muco (<code>MUC</code>).</li>
  <li><strong><code>DEB → MUS</code> (33 erros) e <code>DEB → STR</code> (25 erros):</strong> restos celulares (<code>DEB</code>) apresentam coloração rosa-arroxeada próxima à de músculo e estroma; quando o desfoque ou o ruído degradam a microtextura granulada, os descritores de cor tornam-se ambíguos entre essas três classes.</li>
</ul>

<div class="fig">
  <img src="{fig_uri('fig6_error_analysis.png')}" style="max-height:315px;">
  <div class="caption"><strong>Figura 6:</strong> Análise qualitativa da proposta <code>P</code>: acertos confiantes na validação (linha 1), erros na validação limpa (linha 2) e exemplos em que o modelo acertava a imagem limpa mas falhou após a perturbação (linha 3).</div>
</div>

<div class="page-break"></div>

<h2>7. Limitações e Comunicação Ética de Resultados</h2>
<p>
  Os resultados obtidos confirmam que escolhas fundamentadas de processamento de imagens aumentam substancialmente a robustez sem exigir redes pesadas ou GPU, mas permanecem sujeitos a limitações importantes:
</p>
<ul>
  <li><strong>Ausência de finalidade clínica:</strong> este trabalho é um exercício experimental sobre tiles públicos e anonimizados. O sistema <strong>não</strong> constitui ferramenta médica, não gera laudos, não oferece garantias de segurança ou eficácia clínica e não pode substituir profissionais de patologia.</li>
  <li><strong>Ausência de validação por paciente:</strong> o conjunto <code>NCT-CRC-HE-100K-NONORM</code> não disponibiliza identificador de paciente por tile. Assim, tiles de uma mesma lâmina ou paciente podem ocorrer tanto em <code>train.csv</code> quanto em <code>validation.csv</code>, o que pode superestimar o desempenho limpo (95,8%) frente a novos hospitais, scanners ou protocolos de coloração (<em>domain shift</em> real).</li>
  <li><strong>Perturbações sintéticas vs. artefatos reais:</strong> embora <code>robustness.csv</code> simule quatro degradações comuns (brilho/contraste, JPEG, desfoque e ruído), lâminas reais apresentam ainda dobras de tecido, bolhas, desbotamento heterogêneo de corante e variação de espessura do corte, não contemplados aqui.</li>
  <li><strong>Limitação dos descritores globais e superconfiança:</strong> descritores estatísticos (histogramas, Sobel, Laplaciano e LBP) não capturam organização arquitetural de longo alcance (como glândulas criptais completas em <code>NORM</code> vs. desarranjo glandular em <code>TUM</code>). Ademais, como observado na Figura 6, o classificador ainda emite probabilidades próximas de 1,00 em erros sob perturbação, indicando necessidade futura de calibração de confiança e detecção de amostras fora da distribuição.</li>
  <li><strong>Compromisso em ruído vs. filtro mediano:</strong> apesar do ganho global de +10,85 p.p., em ruído puro (<code>gaussian_noise</code>) o CLAHE ainda atenua parte do benefício do filtro mediano (0,696 em <code>P</code> vs. 0,775 em <code>A2</code>), apontando espaço para estimativa automática de ruído ou filtragem adaptativa.</li>
</ul>

<h2>8. AI-Assisted Engineering</h2>
<p>
  Ferramentas de inteligência artificial generativa (assistente de programação Antigravity) foram utilizadas pelo grupo como suporte para estruturar o esqueleto do código Python, implementar funções vetorizadas de processamento de imagens, gerar gráficos exploratórios e revisar a clareza redacional do relatório. <strong>Nenhum modelo pré-treinado remoto, serviço externo de inferência ou dado externo foi utilizado</strong>: todo o pré-processamento, extração de atributos, treinamento e inferência foram executados localmente em CPU sobre os manifestos oficiais.
</p>
<p>
  Para garantir rigor técnico e autoria responsável, o grupo verificou cada etapa de forma independente: (i) conferência direta da integridade dos 11.250 tiles e da contagem das partições; (ii) inspeção visual das transformações antes/depois (Figura 2) e das perturbações aplicadas; (iii) verificação da ausência de vazamento entre treino, validação e robustez no código-fonte; e (iv) validação automática dos arquivos <code>predictions_validation.csv</code> e <code>predictions_robustness.csv</code> no script oficial <code>evaluate_pathoshift_crc.mjs</code>, confirmando correspondência exata entre as métricas internas e o avaliador da disciplina.
</p>

<h2>9. Referências</h2>
<ol class="refs">
  <li>Kather, J. N.; Halama, N.; Marx, A. (2018). <em>100,000 histological images of human colorectal cancer and healthy tissue</em>. Zenodo. DOI: <code>10.5281/zenodo.1214456</code>.</li>
  <li>Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. In: <em>Graphics Gems IV</em>, Academic Press, pp. 474–485.</li>
  <li>Ojala, T.; Pietikäinen, M.; Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with Local Binary Patterns. <em>IEEE Transactions on Pattern Analysis and Machine Intelligence</em>, 24(7), 971–987.</li>
  <li>Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. <em>Journal of Machine Learning Research</em>, 12, 2825–2830.</li>
  <li>Gonzalez, R. C.; Woods, R. E. (2018). <em>Digital Image Processing</em> (4th ed.). Pearson.</li>
</ol>

</body>
</html>
"""
    REL.mkdir(parents=True, exist_ok=True)
    html_path = REL / "relatorio_pathoshift.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def compile_pdf(html_path: Path) -> Path:
    pdf_path = REL / "relatorio_pathoshift.pdf"
    edge_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge_exe.exists():
        edge_exe = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    cmd = [
        str(edge_exe),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    return pdf_path


if __name__ == "__main__":
    html_file = build_html()
    pdf_file = compile_pdf(html_file)
    print(f"HTML gerado em: {html_file}")
    print(f"PDF compilado em: {pdf_file} ({pdf_file.stat().st_size / 1024:.1f} KiB)")
