# Etapa 0: verificação contra o d1 e teste de amostragem

Nota: os níveis de foco passaram de 6·12·24 para 9·12·24. O renderizador exige plano de foco com Z ≥ 0 e, com 6 focos na cena Q, o primeiro plano ficaria em Z = −12.

## 1. Regeneração da base vs. d1 (hs01-kr07, sem uniformGloss)

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| d1 (F final) | 0.9842 | 1695.1105 | 0.8758 | 4623.6334 | 0.2977 | 2.7276 |
| regenerado | 0.8828 | 4905.3582 | 0.8904 | 4753.7633 | 0.7450 | 0.9691 |
| dif. relativa | 10.31 % | 189.38 % | 1.66 % | 2.81 % | 150.21 % | 64.47 % |

Veredito (tolerância 2 %): REPROVADO. Primeira suspeita: a textura melon14 reconstruída (texturas.py) difere da original.

## 2. Amostragem (uniformGloss)

| conjunto | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse | geração (s) |
|---|---|---|---|---|---|---|---|
| hs01-kr07 | n/d | n/d | n/d | n/d | n/d | n/d | n/d |
| hs02-kr07 | n/d | n/d | n/d | n/d | n/d | n/d | n/d |
| hs02-kr10 | n/d | n/d | n/d | n/d | n/d | n/d | n/d |


## Estado: PARADO na verificação (Etapa 0, passo 1), segunda tentativa

Com `gerar.comando` já usando hs e kr (hs01-kr07 de fato), a regeneração continua reprovada; a amostragem não foi executada.
Tempo de geração do hs01-kr07 sem uniformGloss (12 luzes em paralelo): 371 s.

Diagnóstico (luz L000, comparação direta com o dataset d1 original):
- `sharp/hAvg.png` e `sharp/sNrm.png` são idênticos bit a bit: geometria, normais e luzes estão corretos.
- `sharp/sVal.png` difere: erro absoluto médio 2,8 níveis, desvio da diferença 4,2 contra desvio da imagem 51 (correlação 0,9967,
  inclinação 0,974). A diferença está só no albedo/textura: a melon14 reconstruída (texturas.py) não é idêntica à original.
- Efeito nas métricas: o EM isolado (focos) tolera (r_em 1,7 %, rmse_em_gt 2,8 %), mas a integração com âncoras e as normais
  fotométricas, sensíveis ao albedo, divergem muito (ângulo médio 0,30° contra 0,75°).
Próximo passo possível: obter a textura melon14 original (ou recuperá-la do sVal/pixel-data do d1) em vez de reconstruí-la.
