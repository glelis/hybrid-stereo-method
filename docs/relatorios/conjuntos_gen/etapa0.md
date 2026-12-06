# Etapa 0: verificação contra o d1 e teste de amostragem

Nota: os níveis de foco passaram de 6·12·24 para 9·12·24. O renderizador exige plano de foco com Z ≥ 0 e, com 6 focos na cena Q, o primeiro plano ficaria em Z = −12.

## 1. Regeneração da base vs. d1 (hs01-kr07, sem uniformGloss)

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| d1 (F final) | 0.9842 | 1695.1105 | 0.8758 | 4623.6334 | 0.2977 | 2.7276 |
| regenerado | 0.8828 | 4905.3582 | 0.8904 | 4753.7633 | 0.7450 | 0.9691 |
| dif. relativa | 10.31 % | 189.38 % | 1.66 % | 2.81 % | 150.21 % | 64.47 % |

Veredito (tolerância 2 %): REPROVADO. A textura melon14 reconstruída, a ordem, a quantização e o gAMA foram testados e não explicam a diferença (ver decisão abaixo).

### Decisão (usuário, 2026-12-06)

A reprovação foi aceita. O d1 não é reprodutível bit a bit com JSLIBS@9667161: sharp/hAvg e sharp/sNrm são idênticos, mas sharp/sVal difere em cerca de 2,5 % (correlação 0,9967) e a versão ou o comando originais são desconhecidos. O novo gerador (JSLIBS@9667161 + patch) passa a ser a referência dos conjuntos sintéticos; o d1 permanece no capítulo como conjunto externo. Diferenças pequenas na imagem produzem diferenças grandes nas métricas (normais 0,30° contra 0,75°, rmse_syn ×2,9), e a baseline do pipeline foi confirmada: o d1 original reproduz o F final com 0,00 %.

## 2. Amostragem (uniformGloss)

| conjunto | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse | geração (s) |
|---|---|---|---|---|---|---|---|
| hs01-kr07 | 0.8828 | 4905.3582 | 0.8904 | 4753.7633 | 0.7450 | 0.9691 | 334.0 |
| hs02-kr07 | 0.8825 | 4909.8089 | 0.8948 | 4661.2896 | 0.7444 | 0.9494 | 888.9 |
| hs02-kr10 | 0.8819 | 4922.7454 | 0.8971 | 4612.2112 | 0.7462 | 0.9369 | 1244.7 |

Diferença relativa em relação a hs02-kr10:

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| hs01-kr07 | 0.10 % | 0.35 % | 0.76 % | 3.07 % | 0.16 % | 3.43 % |
| hs02-kr07 | 0.07 % | 0.26 % | 0.26 % | 1.06 % | 0.24 % | 1.33 % |

Diferença relativa hs01-kr07 em relação a hs02-kr07 (efeito do ruído de amostragem):

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| hs01 vs hs02 (kr07) | 0.03 % | 0.09 % | 0.50 % | 1.98 % | 0.08 % | 2.08 % |

## 3. Recomendação

hs02-kr07 difere pouco de hs02-kr10 (máx. 1.33 %, tolerância 2 %); hs01-kr07 difere até 3.43 % de hs02-kr10. Recomendo **hs02-kr07**. 

**Decisão do usuário (2026-12-06): hs02-kr07, 512×384.** HS, KR = 2, 7 já é o valor em catalogo.py; sem mudança de código.
