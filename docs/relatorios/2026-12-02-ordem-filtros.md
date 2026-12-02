# Relatório: ordem dos filtros do indicador de foco (gaussiana × mediana)

02/12/2026 · Branch `feat/ordem-filtros-foco` · Script: `scripts/tese_cap7/ordem_filtros.py` ·
Tabela: `scripts/tese_cap7/saida/ordem_filtros.csv` · Runs: `data/results/tese_cap7_ordem_filtros/`

## Pergunta

O indicador de foco passa por uma gaussiana (σ = 3,5) e depois por uma mediana 5×5. A
mediana existe para tirar picos isolados (reflexo especular), mas, aplicada depois da
gaussiana, encontra os picos já espalhados. A ordem inversa faz mais sentido? A mediana
ainda é necessária com σ = 3,5?

## Código

`multifocus.focus_measure.preprocessing.filter_order`: `smooth_median` (padrão, ordem
histórica, saída idêntica bit a bit) ou `median_smooth`.

## Desenho

Configuração final (laplaciano k9, W^em híbrido, ζ = 0,3) com só o pré-processamento
variando: ordem × janela da mediana (3/5) × σ (2,5/3,5/5,0), mais só-gaussiana e
só-mediana. 11 variantes × 4 conjuntos = 44 runs completos, todos ok. G35_M5 é a final
(run existente do Ehints).

## Resultados: r da altura (objeto)

| variante | C1 | C2 | C3 | média C1–C3 | C4 |
|---|---|---|---|---|---|
| **G35_M5 (final)** | 0,9853 | 0,9875 | 0,9700 | 0,9809 | 0,772 |
| G35_M3 | 0,9852 | 0,9875 | 0,9701 | 0,9809 | 0,773 |
| M5_G35 | 0,9840 | 0,9877 | 0,9711 | 0,9809 | 0,785 |
| M3_G35 | 0,9846 | 0,9873 | 0,9710 | 0,9810 | 0,775 |
| G35 (sem mediana) | 0,9853 | 0,9875 | 0,9702 | 0,9810 | 0,774 |
| M5 (sem gaussiana) | 0,9633 | 0,9815 | 0,9702 | 0,9717 | 0,810 |
| G25_M5 | 0,9852 | 0,9871 | 0,9727 | **0,9817** | 0,787 |
| M5_G25 | 0,9824 | 0,9870 | 0,9731 | 0,9808 | 0,792 |
| G25 | 0,9843 | 0,9868 | 0,9727 | 0,9813 | 0,791 |
| G50_M5 | 0,9832 | 0,9875 | 0,9614 | 0,9774 | 0,744 |
| M5_G50 | 0,9821 | 0,9873 | 0,9636 | 0,9777 | 0,755 |
| G50 | 0,9831 | 0,9876 | 0,9620 | 0,9776 | 0,746 |

NRMSE (σ = 3,5): final 0,171 / 0,158 / 0,243; M5_G35 0,178 / 0,156 / 0,239; G35 0,171 / 0,158 / 0,242.
r do Z^em isolado em C1: final 0,969; M5_G35 0,954; G35 0,967; M5 0,495.

## Leitura

- **A ordem não importa.** Com σ = 3,5, a mediana antes da gaussiana dá −0,0013 em C1,
  +0,0002 em C2 e +0,0011 em C3: empate pela regra do sweep (|Δr| < 0,005), e a média
  C1–C3 é a mesma (0,9809). Em C1 o Z^em piora (0,969 → 0,954). Em C4 sobe 0,013.
- **Com σ = 3,5, a mediana é redundante.** Só gaussiana (G35) dá o mesmo r da final
  (diferença ≤ 0,0002 em C1–C3). A vantagem da mediana no A1 (sweep v2) foi medida com
  o kernel binomial 3×3 (σ ≈ 0,7); com uma gaussiana larga ela não acrescenta nada.
- **O filtro essencial é a gaussiana.** Só mediana derruba C1 (0,963; Z^em 0,49).
- **σ = 2,5 empata com 3,5** (média 0,9817 contra 0,9809; C3 +0,0027, NRMSE −4,6 %),
  apesar de o Z^em isolado ser bem pior (C1: 0,91 contra 0,97). O pico em 3,5 do A2 foi
  medido com ζ = 1 e o W^em antigo; com ζ = 0,3 o ótimo parece ter descido um pouco,
  mas a diferença fica dentro do empate. σ = 5 piora C3 (−0,009).
- C4 não tem textura: o Z^em é ruído e as variações refletem só quanto W^em residual
  vaza para as âncoras. Não serve para escolher o filtro.

## Recomendação

Nenhuma mudança de ordem. A configuração final fica como está; para o texto da tese, é
mais simples e igualmente correto descrever só a gaussiana (ou registrar que a mediana,
herdada da configuração histórica, é neutra com σ = 3,5).
