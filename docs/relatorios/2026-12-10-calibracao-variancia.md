# Relatório: escores calibrados como inversos da variância (eliminar ζ)

10/12/2026 · Branch `feat/calibracao-variancia` · Script: `scripts/tese_cap7/calibracao_variancia.py` ·
Tabelas: `scripts/tese_cap7/saida/calibracao_variancia.csv` (r × ζ'),
`calibracao_variancia_diag.csv` (erros, escalas e razões de peso por conjunto),
`calibracao_variancia_curvas.csv` (σ(escore) calibrada) · Runs:
`data/results/tese_cap7_calibracao_variancia/`

## Pergunta

Hipótese (`docs/ideias/2026-11-28-calibracao-por-variancia.md`): se cada peso do integrador
for o inverso da variância do erro da sua equação, então (1) ζ fica desnecessário (ótimo em
ζ' ≈ 1, a estimativa de máxima verossimilhança) e (2) o peso das âncoras cai justamente nas
cenas em que o EF já é quase exato.

## Código

Só um script novo; nada em `src/` mudou. Ele parte da configuração final (etapa F,
`sweep_v2/F/<ds>/hibrida_uh1_hw0.3`) e troca apenas os pesos, por meio de pastas-fonte
sintéticas (o mesmo padrão de `ablacao.py`) e de um rerun a partir da integração:

- `confidence_map.npy` ← w^G = 1/σ_G²(W^ef);
- canal 1 de `zMos_with_confidence.fni` ← w^Z = 1/σ_Z²(W^em) (0 onde Z^em é NaN);
- os dois pesos são divididos pelo mesmo K (mediana de w^G), o que não muda a solução;
- `hints_weight` = ζ', o multiplicador que a hipótese prevê ≈ 1.

Medição do erro nas unidades do solver, só no objeto e fora da faixa de escala:

- e_G = inclinação do EF − inclinação do GT, as duas tiradas de normais (−n_xy/n_z ×
  pixel_size, corte em 1000 como no solver, orientação do y pela regra da avaliação),
  com média quadrática dos 2 eixos;
- e_Z = Z^em − Z^ref, com Z^ref = α·hAvg + d. α vem da regressão da altura reconstruída
  sobre o GT (run final em d1–d3, EF sem âncoras em d4) e d da mediana de Z^em − α·hAvg.

σ²(escore) é a média de e² em 24 faixas de quantis do escore, com ajuste não crescente
(PAV) e interpolação linear.

Uma tentativa descartada: tirar α das próprias normais do GT (diferença de hAvg entre
células × inclinação). Não funciona, porque o hAvg é quantizado em passos de 256 (em d1 e
d4 a razão sai exatamente 256), e o α resultante errava por um fator de cerca de 2. O α da
regressão confere com o da regressão do Z^em sobre o GT (d1 0,003673 × 0,003752;
d2 0,001456 × 0,001467; d3 0,0008533 × 0,0008486).

## Desenho

- Conjuntos d1–d4 (C1–C4), configuração final da etapa F, métrica r de Pearson da altura
  no objeto.
- Calibração `oraculo`: σ²(·) medida no próprio conjunto (limite superior do princípio).
- Calibração `loo`: σ²(·) medida nos outros três conjuntos agrupados (o uso real).
- ζ' ∈ {0,1; 1; 10; 10²; 10³; 10⁴; 10⁵} × 2 calibrações × 4 conjuntos = 56 reruns da
  integração, todos ok. A grade foi ampliada além de 10 porque o diagnóstico indicou, antes
  dos runs, âncoras de 10² a 10⁵ vezes mais fracas que as atuais.
- Referência: curva de ζ ordinal da etapa F (runs existentes).

## Resultados

### Diagnóstico dos erros por equação

| | d1 | d2 | d3 | d4 |
|---|---|---|---|---|
| \|e_G\| mediano (unid./px) | 9,9e-6 | 7,2e-6 | 2,1e-5 | 8,7e-6 |
| e_G RMS | 1,27 | 0,87 | 0,28 | 1,26 |
| \|e_Z\| mediano | 2,55 | 0,74 | 0,55 | 0 |
| e_Z RMS | 20,0 | 7,5 | 6,8 | 57,7 |
| razão Σw^Z/Σw^G, ordinal ζ = 0,3 | 0,032 | 0,059 | 0,061 | 0,00093 |
| razão Σw^Z/Σw^G, oráculo (ζ' = 1) | 9,8e-7 | 4,0e-6 | 8,5e-4 | 1,5e-8 |
| ζ ordinal equivalente, oráculo | 9,1e-6 | 2,0e-5 | 4,2e-3 | 4,8e-6 |
| ζ ordinal equivalente, LOO | 4,5e-4 | 1,3e-3 | 1,1e-4 | 9,0e-4 |

O EF é quase exato por equação nos quatro conjuntos: o erro mediano da inclinação fica em
torno de 1e-5, com uma cauda pesada (o RMS é 10⁴–10⁵ vezes o mediano), concentrada nas
faixas de W^ef baixo. Na faixa de W^ef ≈ 0,9999, σ_G é cerca de 0,006, contra σ_Z de 4 a
9 unidades (d1). Por isso a calibração dá às âncoras um peso de 10² a 10⁵ vezes menor que
o de ζ = 0,3.

### r da altura × ζ' (média de d1–d3 na última coluna)

| esquema | ζ / ζ' | d1 | d2 | d3 | d4 | média |
|---|---|---|---|---|---|---|
| ordinal | 0 (sem âncoras) | 0,8021 | 0,8023 | 0,8161 | 0,8067 | 0,8068 |
| ordinal | 0,1 | 0,9772 | 0,9841 | 0,9718 | 0,8254 | 0,9777 |
| **ordinal (final)** | **0,3** | **0,9842** | **0,9868** | **0,9725** | **0,7909** | **0,9812** |
| ordinal | 1 | 0,9848 | 0,9856 | 0,9689 | 0,7445 | 0,9798 |
| oráculo | 0,1 | 0,8449 | 0,8750 | 0,8567 | 0,7932 | 0,8589 |
| **oráculo** | **1** | 0,8638 | 0,9091 | 0,9180 | 0,7837 | 0,8970 |
| oráculo | 10 | 0,8697 | 0,9196 | 0,9584 | 0,5867 | 0,9159 |
| oráculo | 10² | 0,8794 | 0,9448 | **0,9691** | −0,145 | 0,9311 |
| oráculo | 10³ | 0,9172 | 0,9742 | 0,9556 | −0,139 | 0,9490 |
| oráculo | 10⁴ | 0,9637 | 0,9788 | 0,9398 | −0,130 | **0,9608** |
| oráculo | 10⁵ | **0,9732** | **0,9793** | 0,9267 | −0,109 | 0,9597 |
| LOO | 0,1 | 0,8160 | 0,8870 | 0,9154 | **0,8065** | 0,8728 |
| **LOO** | **1** | 0,8536 | 0,9367 | 0,9563 | 0,8007 | 0,9155 |
| LOO | 10 | 0,8889 | 0,9747 | **0,9627** | 0,6739 | 0,9421 |
| LOO | 10² | 0,9433 | **0,9817** | 0,9515 | 0,2348 | 0,9588 |
| LOO | 10³ | **0,9769** | 0,9810 | 0,9433 | −0,119 | **0,9671** |
| LOO | 10⁴ | 0,9751 | 0,9796 | 0,9431 | −0,129 | 0,9659 |
| LOO | 10⁵ | 0,9635 | 0,9778 | 0,9454 | −0,106 | 0,9622 |

Ótimo de ζ' por conjunto: oráculo ≥ 10⁵ (d1), 10⁵ (d2), 10² (d3), ≤ 0,1 (d4); LOO 10³,
10², 10 e ≤ 0,1.

## Conclusão

**Hipótese refutada nas duas partes.**

1. **ζ não fica desnecessário.** Com ζ' = 1 o r médio em d1–d3 cai de 0,9812 (final) para
   0,8970 (oráculo) e 0,9155 (LOO), perto do EF sem âncoras (0,8068). O ótimo de ζ' varia
   de 10 a 10⁵ entre os conjuntos com textura, uma faixa muito mais larga que a do ζ
   ordinal (0,3–0,5), e nem a melhor escolha por conjunto alcança a final em nenhum dos
   três (melhor caso: 0,9732 / 0,9817 / 0,9691 contra 0,9842 / 0,9868 / 0,9725). A
   calibração troca um hiperparâmetro estável por outro instável.
2. **O peso das âncoras cai, mas em todas as cenas, e isso piora o resultado.** O EF é
   quase exato por equação nos quatro conjuntos, então a calibração reduz as âncoras de 10²
   a 10⁵ vezes em todos eles, e não só onde as âncoras atrapalham. Em d4, o único conjunto
   em que reduzir as âncoras ajuda, a calibração empata com o ordinal (0,78–0,81 contra
   0,79) e não traz ganho.

**Causa provável:** a variância por equação não mede o que as âncoras corrigem. O erro do EF
que importa é o da altura integrada, em baixa frequência: poucas equações muito erradas
(descontinuidades, a cauda do e_G), espalhadas pela integração, fazem o EF sozinho dar
r = 0,80 apesar do erro mediano de 1e-5. Esse erro é espacialmente correlacionado, e o
modelo de ruído independente por equação, que justificaria ζ' = 1, não vale aqui. A
calibração de w^G melhora o EF sozinho (0,80 → 0,86–0,92 com âncoras quase desligadas),
mas não o bastante.

**Decisão:** ζ ordinal = 0,3 continua como padrão. A calibração por variância por equação
fica descartada. Nada mudou em `src/`.

## Pendências

- Variante com mais chance: calibrar w^Z contra a variância do erro da **altura integrada
  pelo EF** (Z^ef − Z^ref, em baixa frequência), não contra a do erro de inclinação por
  aresta. É o que entra de fato na troca entre âncora e EF.
- Para a tese (cap. 8), registrar o resultado negativo e a explicação da correlação
  espacial como justificativa para manter ζ como hiperparâmetro.
