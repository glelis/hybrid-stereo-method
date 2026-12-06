# Etapa 0: verificação contra o d1 e teste de amostragem

Nota: os níveis de foco passaram de 6·12·24 para 9·12·24. O renderizador exige plano de foco com Z ≥ 0 e, com 6 focos na cena Q, o primeiro plano ficaria em Z = −12.

Nota sobre a avaliação: as métricas abaixo excluem as 38 linhas da faixa de escala do topo dos PNGs (como no d1). O pipeline só as exclui se o nome da pasta do dataset tiver WxH; por isso `Conjunto.nome()` inclui 0512x0384 (ver Diagnóstico). Os valores "antes da correção" são de uma primeira rodada com nomes sem WxH.

## 1. Regeneração da base vs. d1 (hs01-kr07, sem uniformGloss)

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| d1 (F final) | 0.9842 | 1695.1105 | 0.8758 | 4623.6334 | 0.2977 | 2.7276 |
| regenerado, antes da correção do nome (faixa não excluída) | 0.8828 | 4905.3582 | 0.8904 | 4753.7633 | 0.7450 | 0.9691 |
| regenerado (faixa excluída) | 0.9841 | 1699.4636 | 0.9047 | 4081.0788 | 0.2891 | 2.4014 |
| dif. relativa, antes da correção | 10.31 % | 189.38 % | 1.66 % | 2.81 % | 150.21 % | 64.47 % |
| dif. relativa (faixa excluída) | 0.01 % | 0.26 % | 3.30 % | 11.73 % | 2.90 % | 11.96 % |

Veredito (tolerância 2 %), com a faixa excluída: REPROVADO, mas só nas métricas de foco/normais e no ganho; a integração final (r_syn, rmse_syn_gt) reproduz o d1.

### Decisão (usuário, 2026-12-06)

A reprovação foi aceita. O d1 não é reprodutível bit a bit com JSLIBS@9667161: sharp/hAvg e sharp/sNrm são idênticos, mas sharp/sVal difere em cerca de 2,5 % (correlação 0,9967) e a versão ou o comando originais são desconhecidos. O novo gerador (JSLIBS@9667161 + patch) passa a ser a referência dos conjuntos sintéticos; o d1 permanece no capítulo como conjunto externo. A aceitação foi dada com a avaliação sem excluir a faixa de escala; com ela excluída a verificação melhora muito (ver Diagnóstico), e a baseline do pipeline foi confirmada: o d1 original reproduz o F final com 0,00 %.

## 2. Amostragem (uniformGloss)

| conjunto | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse | geração (s) |
|---|---|---|---|---|---|---|---|
| hs01-kr07 | 0.9841 | 1699.4636 | 0.9047 | 4081.0788 | 0.2891 | 2.4014 | 334.0 |
| hs02-kr07 | 0.9844 | 1683.7452 | 0.9097 | 3977.0820 | 0.2885 | 2.3620 | 888.9 |
| hs02-kr10 | 0.9846 | 1675.6900 | 0.9119 | 3931.6211 | 0.2903 | 2.3463 | 1244.7 |

Diferença relativa em relação a hs02-kr10:

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| hs01-kr07 | 0.04 % | 1.42 % | 0.79 % | 3.80 % | 0.42 % | 2.35 % |
| hs02-kr07 | 0.02 % | 0.48 % | 0.24 % | 1.16 % | 0.63 % | 0.67 % |

Diferença relativa hs01-kr07 em relação a hs02-kr07 (efeito do ruído de amostragem):

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| hs01 vs hs02 (kr07) | 0.03 % | 0.93 % | 0.55 % | 2.61 % | 0.21 % | 1.67 % |

## 3. Recomendação

hs02-kr07 difere pouco de hs02-kr10 (máx. 1.16 %, tolerância 2 %); hs01-kr07 difere até 3.80 % de hs02-kr10. Recomendo **hs02-kr07**. 

**Decisão do usuário (2026-12-06): hs02-kr07, 512×384.** HS, KR = 2, 7 já é o valor em catalogo.py; sem mudança de código.

## 4. -uniformGloss com gloss 0

Base Q hs01-kr07, luz L000, quadro de foco 148, renderizado com e sem -uniformGloss (gloss 0).

| arquivo | diferença máxima | MAE |
|---|---|---|
| sharp/sVal | 0 | 0 |
| sharp/hAvg | 0 | 0 |
| sharp/sNrm | 0 | 0 |
| sharp/hDev | 0 | 0 |
| quadro/sVal | 0 | 0 |
| quadro/hAvg | 0 | 0 |
| quadro/sNrm | 0 | 0 |
| quadro/shrp | 0 | 0 |
| quadro/hDev | 0 | 0 |

Conclusão: idênticos bit a bit; com gloss 0 a opção não altera nada, e os conjuntos com gloss 0 são equivalentes aos gerados sem ela.

## 5. Diagnóstico da queda do híbrido

Nos três níveis de amostragem a avaliação original dava r_syn ≈ 0,88 e ganho < 1 (o d1 tem 0,98 e 2,73). Esta seção mostra de onde vem a queda.

### 5.1 A pilha de imagens

Comparação do d1 original com o _verif-d1 (mesma geometria e luzes), por quadro de foco.

| quadro | MAE sVal | corr sVal | MAE shrp |
|---|---|---|---|
| L000/zf007.2000 | 2.651 | 0.99698 | 0.000 |
| L000/zf109.6000 | 1.865 | 0.99844 | 0.000 |
| L000/zf288.8000 | 0.972 | 0.99945 | 0.000 |
| L006/zf007.2000 | 1.136 | 0.99910 | 0.000 |
| L006/zf109.6000 | 0.831 | 0.99947 | 0.000 |
| L006/zf288.8000 | 0.431 | 0.99982 | 0.000 |

A pilha é praticamente igual (correlação ≥ 0,997; shrp, o mapa de nitidez, idêntico). As imagens não explicam a queda.

### 5.2 A calibração

Run final do _verif-d1 refeito com pixel_size 1,80 e sy −1 (valores do F final do d1), comparado ao run com a calibração própria (1,78), ambos com a avaliação original (sem excluir a faixa):

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| d1 | 0.9842 | 1695.1105 | 0.8758 | 4623.6334 | 0.2977 | 2.7276 |
| regenerado, pixel_size 1,78 | 0.8828 | 4905.3582 | 0.8904 | 4753.7633 | 0.7450 | 0.9691 |
| regenerado, pixel_size 1,80 | 0.8828 | 4905.4130 | 0.8904 | 4753.7633 | 0.7450 | 0.9691 |

A calibração não explica a queda: 1,78 e 1,80 dão as mesmas métricas (diferença < 0,01 % em r_syn).

### 5.3 A avaliação: a faixa de escala

A diferença está na avaliação, não na reconstrução. Os PNGs da libmultifok têm 38 linhas de escala de cinza no topo (altura GT de 0 a 65535, sem relação com a cena). O pipeline as exclui só quando o nome da pasta do dataset tem WxH (ex.: 0512x0384): no d1 `scale_band_rows` = 38; nos conjuntos gerados (nomes sem WxH) valeu 0, então as 38 linhas entraram nas métricas de altura (fração válida 0.9175 contra 1,0; desvio padrão do GT 10442 contra 9580). Essas linhas têm alturas GT absurdas e o erro delas domina o rmse. Refazendo os runs com 0512x0384 no nome (Conjunto.nome(); as pastas foram renomeadas, sem regerar as imagens), o resultado do híbrido volta ao do d1:

| | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| d1 | 0.9842 | 1695.1105 | 0.8758 | 4623.6334 | 0.2977 | 2.7276 |
| regenerado, faixa excluída | 0.9841 | 1699.4636 | 0.9047 | 4081.0788 | 0.2891 | 2.4014 |
| dif. relativa | 0.01 % | 0.26 % | 3.30 % | 11.73 % | 2.90 % | 11.96 % |

Conclusão em palavras simples: o híbrido não perdeu qualidade. A queda de r_syn de 0,98 para 0,88 e o ganho < 1 eram um artefato de avaliação (as linhas de escala contadas como cena). Com a faixa excluída, r_syn e rmse_syn_gt ficam a menos de 0,2 % do d1 e as normais a menos de 3 %. O que ainda difere são as métricas do EM isolado (r_em +3,3 %, rmse_em_gt −11,7 %: o EM regenerado é um pouco melhor), que dependem do detalhe da imagem (a textura regenerada difere cerca de 2,5 % no sVal); por isso o ganho (2.40 contra 2.73) fica abaixo do d1, mas bem acima de 1: o híbrido supera o EM.

Correção necessária antes de gerar os 36 conjuntos: incluir 0512x0384 no nome da pasta de cada conjunto (ou fazer a avaliação receber a faixa por configuração). Sem isso, todas as métricas de altura dos conjuntos sintéticos saem erradas.

### 5.4 Amostragem com a avaliação original (sem excluir a faixa)

| conjunto | r_syn | rmse_syn_gt | r_em | rmse_em_gt | ang_media_graus | ganho_rmse |
|---|---|---|---|---|---|---|
| hs01-kr07 | 0.8828 | 4905.3582 | 0.8904 | 4753.7633 | 0.7450 | 0.9691 |
| hs02-kr07 | 0.8825 | 4909.8089 | 0.8948 | 4661.2896 | 0.7444 | 0.9494 |
| hs02-kr10 | 0.8819 | 4922.7454 | 0.8971 | 4612.2112 | 0.7462 | 0.9369 |

