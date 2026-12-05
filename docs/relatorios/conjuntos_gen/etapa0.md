# Etapa 0: verificação contra o d1 e teste de amostragem

Nota: os níveis de foco passaram de 6·12·24 para 9·12·24. O renderizador exige plano de foco com Z ≥ 0 e, com 6 focos na cena Q, o primeiro plano ficaria em Z = −12.

## 1. Regeneração da base vs. d1 (hs01-kr07, sem uniformGloss)

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| d1 (F final) | 0.9842 | 1695.1105 | 0.8758 | 4623.6334 | 0.2977 | 2.7276 |
| regenerado | 0.8825 | 4909.8089 | 0.8948 | 4661.2896 | 0.7444 | 0.9494 |
| dif. relativa | 10.33 % | 189.65 % | 2.17 % | 0.81 % | 150.01 % | 65.19 % |

Veredito (tolerância 2 %): REPROVADO. Primeira suspeita: a textura melon14 reconstruída (texturas.py) difere da original.

## 2. Amostragem (uniformGloss)

| conjunto | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse | geração (s) |
|---|---|---|---|---|---|---|---|
| hs01-kr07 | n/d | n/d | n/d | n/d | n/d | n/d | n/d |
| hs02-kr07 | n/d | n/d | n/d | n/d | n/d | n/d | n/d |
| hs02-kr10 | n/d | n/d | n/d | n/d | n/d | n/d | n/d |


## Estado: PARADO na verificação (Etapa 0, passo 1)

A regeneração reprovou e a seção 2 (amostragem) não foi executada. Observações:

- `gerar.comando` fixa `-pixSampling 2 -dirSampling 7` (linha 46, e o teste `test_conjuntos_gerar` confere esse texto), ignorando
  `Conjunto.hs` e `Conjunto.kr`. Portanto a "regeneração hs01-kr07" foi renderizada com hs=2, kr=7, e a verificação NÃO compara
  como deveria; o mesmo defeito invalidaria o teste de amostragem (os três conjuntos sairiam com hs=2, kr=7 e só o nome mudaria).
  É a primeira coisa a corrigir antes de repetir o passo 1.
- Segunda suspeita: a textura melon14 reconstruída (texturas.py) difere da original. As métricas do EM isolado (r_em, rmse_em_gt)
  batem com o d1 (2,2 % e 0,8 %), então a seleção de foco e a geometria estão coerentes; divergem a integração final e as normais
  fotométricas (ângulo médio 0,30° contra 0,74°), que dependem do sombreamento.
- Tempo de geração (hs efetivo 2, kr 7, sem uniformGloss, 12 luzes em paralelo, máquina carregada): 1207 s.
