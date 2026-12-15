# Conjuntos sintéticos controlados — resultados (cap. 7)

Fonte: `scripts/tese_cap7/conjuntos/saida/conjuntos_metricas.csv` (36 conjuntos × {final, ef_only} = 72 linhas;
`faltando.txt` vazio, nenhuma calibração falhou). Análise: `scripts/tese_cap7/conjuntos/analise.py`.

## Definições

- **EM** = `rmse_em_gt` do run final; **EF** = `rmse_syn_gt` do run `ef_only`; **híbrido** = `rmse_syn_gt` do run final.
  Todos são RMSE de altura após ajuste afim, sobre o objeto.
- **ganho_rmse** = razão EM / híbrido dos RMSE pós-ajuste afim (campo `hybrid_gain_object` do metrics.json). Acima de 1, o híbrido melhora o EM.
- **Unidades.** As alturas estão em unidades do pipeline (PNG de 16 bits do GT), não em mm. Por isso
  `rmse_*_norm` = RMSE / `z_faixa_mm` (como pede a especificação) não é adimensional e tem valores de 0,02 a 368.
  Acrescentei `*_rel` = RMSE / desvio padrão do GT (`gt_std`), adimensional, e as figuras usam esse.
  O `gt_std` varia com o número de focos (7953 / 9579 / 11673 para 9 / 12 / 24), porque o GT é escalado pela faixa dos focos; o RMSE absoluto não é comparável entre esses níveis.
- **Erro angular** = `ang_media_graus`, das normais fotométricas. Não depende da técnica de profundidade: nos 36 conjuntos, os runs final e ef_only dão o mesmo valor. É um único número por conjunto.
- Níveis de planos de foco: **9 · 12 · 24** (Ruling 6; com 6 o zf_min em Q seria negativo). O d1 não é reprodutível bit a bit com a JSLIBS (ver `etapa0.md`); os conjuntos aqui foram todos gerados com a mesma versão.
- Base: cena Q, contraste 1, gloss 0, ambiente 0, 12 focos.

## Figuras e tabelas

- `fig_curva_contraste.pdf`, `fig_curva_gloss.pdf`, `fig_curva_ambiente.pdf`, `fig_curva_n_focos.pdf`: à esquerda, RMSE/gt_std de EM, EF e híbrido contra o nível do fator (em `n_focos`, o painel da esquerda é o RMSE absoluto e o RMSE/gt_std vem num painel central, por causa do `gt_std` que muda com o fator); à direita, o erro angular (run final cheio, ef_only tracejado, coincidentes).
- `fig_mapa_calor_ganho.pdf`: `ganho_rmse` na grade 4×4 contraste × gloss.
- `tabela_cenas.csv`: por cena, RMSE, `*_norm`, `*_rel`, `gt_std`, erro angular e ganho.
- `replicas_F.csv`: 10 réplicas da cena F (semente NA e 1 a 9; n = 10), média e IC95 por técnica, e diferenças pareadas.

## Conjunto degenerado: cena D (excluída das comparações)

A cena D tem EM = EF = híbrido ≈ 8, r_syn = −0,08 e erro angular 0,00. O motivo está no GT: `sharp/hAvg.png`
(região sem a faixa de escala) tem só valores de 0 a 16 em 65535, 91 mil pixels em 0 e 104 mil em 16 (o resto, ruído de quantização).
O disco é plano e paralelo ao plano da imagem, com degrau de 0,02 % da escala (Q chega a 44783). O `gt_std` é 7,97 e o RMSE é igual a ele (RMSE/gt_std = 1,00 para as três técnicas):
o ajuste afim só devolve a média, e a correlação não tem o que medir. A D não diz nada sobre os métodos e fica fora das comparações e das conclusões abaixo (a linha aparece em `tabela_cenas.csv` por transparência).

## Resultados

**Por cena (RMSE/gt_std; EM, EF, híbrido).** Veja `tabela_cenas.csv`.

| cena | EM | EF | híbrido |
|---|---|---|---|
| Q (base) | 0,42 | 0,60 | 0,18 |
| B | 0,20 | 0,36 | 0,09 |
| C | 0,28 | 0,006 | 0,045 |
| P | 0,48 | 0,006 | 0,034 |
| R | 0,16 | 0,040 | 0,011 |
| F | 0,43 | 0,84 | 0,33 |
| T | 0,31 | 0,92 | 0,24 |

O híbrido é melhor que EM e EF em Q, B, R, F e T. Em C e P o EF sozinho é muito melhor que o híbrido (RMSE absoluto 95 contra 671 em C, 43 contra 264 em P); o híbrido
ainda melhora o EM nessas cenas (ganho 6,1 e 14,2). Em F e T o ganho sobre o EM é pequeno (1,29 e 1,32).

**Réplicas da cena F (n = 10).** Média ± IC95 (t de Student), RMSE absoluto em unidades do pipeline (o `gt_std` varia entre as réplicas, de 16,3 mil a 19,2 mil; não afeta o teste pareado, que compara técnicas na mesma réplica):

| técnica | média ± IC95 |
|---|---|
| EM | 7159 ± 171 |
| EF | 14281 ± 642 |
| híbrido | 5170 ± 318 |

Diferenças pareadas (híbrido − outro): contra EM, −1989 (IC95 [−2203, −1775]), Wilcoxon W = 0, p = 0,0020, n = 10; contra EF, −9111 (IC95 [−9557, −8664]), W = 0, p = 0,0020, n = 10.
Com n = 10 o menor p bilateral possível do Wilcoxon é 2/1024 = 0,00195, atingido aqui: o híbrido foi melhor que cada técnica em todas as 10 réplicas.

**Contraste.** Em gloss 0 e ambiente 0, o EM piora ao reduzir o contraste (3977 em c = 1, 4584 em 0,5, 5341 em 0,25, 9551 em 0) e o híbrido acompanha (1684, 2069, 2621, 5798). O EF quase não muda (5708, 5713, 5692, 5753). Em c = 0 (sem textura) o EM falha (9551, perto do desvio do GT, 9579)
e o híbrido (5798) fica igual ao EF (5753): o híbrido recupera o EF, mas não faz melhor que ele.

**Gloss.** Com c = 1 o gloss de 0 a 0,9 sobe o EF de 5708 para 6433 (+13 %) e o híbrido de 1684 para 1789 (+6 %); o EM fica em torno de 3900. O erro angular sobe de 0,29° para 2,95°.

**Ambiente.** O erro angular sobe de 0,29° (a = 0) para 4,62° (a = 0,1) e 6,73° (a = 0,25). O RMSE do híbrido não acompanha: 1684, 1546, 1519 (queda de 10 %). O EM também melhora um pouco (3977, 3866, 3774) e o EF piora (5708, 6302, 6680).
O que os números sustentam: a altura do híbrido segue o EM (a razão híbrido/EM fica entre 0,40 e 0,42 em a = 0 a 0,25), e a perda angular não se propagou à altura do híbrido nesta faixa (a do EF subiu 17 %, de 5708 para 6680). Os dados não separam por que o EM melhora com o ambiente, e não atribuo causa. O mesmo vale para o gloss: o erro angular multiplica por 10 e o híbrido muda 6 %.

**Número de focos.** A leitura depende da normalização. O RMSE absoluto do híbrido é 1510 (9), 1684 (12) e 1810 (24), isto é, sobe com o número de planos. Mas o `gt_std` também muda (7953, 9579, 11673), e em RMSE/gt_std o híbrido desce: 0,190, 0,176, 0,155 (EM: 0,57, 0,42, 0,33; EF: 0,61, 0,60, 0,58). A comparação entre níveis está confundida pela escala do GT, e não conclui se mais planos ajudam. A fração de quadros com erro de foco ≤ 1 cai de 94 % (9) para 92 % (12) e 81 % (24).

**Grade contraste × gloss.** Dentro da grade o ganho vai de 2,36 (base) a 1,20 (c = 0, gloss 0,9); o ponto de 2,50 (c = 1, a = 0,1) está no eixo do ambiente, fora da grade. Para cada gloss, o ganho cai quando o contraste cai (gloss 0: 2,36, 2,22, 2,04, 1,65; gloss 0,9: 2,18, 1,95, 1,62, 1,20).

## Complementaridade EM × EF

O argumento central é a complementaridade: o EM falha sem textura, o EF é sensível ao gloss, e o híbrido cobre os dois casos. Os dados confirmam em parte. Note que o EF já é pior que o EM com gloss 0 (Q, c = 1: 5708 contra 3977); com gloss ele piora de forma modesta (5708 → 6433, +13 %), sem colapsar.

- Confirma: sem textura o EM falha (9551) e o híbrido (5798) deixa de falhar, com a ajuda do EF. Com textura, o híbrido (1684) fica bem abaixo de EM (3977) e EF (5708) na base. Em F, o híbrido é melhor que ambos em 10 de 10 réplicas.
- Não confirma: com c = 0 e gloss crescente, o híbrido deixa de acompanhar o EF: gloss 0,25, híbrido 5977 contra EF 5931; gloss 0,5, 6739 contra 6103; gloss 0,9, **7905 contra 6368** (+24 % pior que o EF). Aqui o híbrido é pior que a melhor das duas técnicas (n = 1 por ponto; a causa não foi investigada).
  Nesses conjuntos o EF também piora com o gloss, só que menos (+11 %); o híbrido piora +36 %.
- Também contra: em C e P o EF sozinho é 7 e 6 vezes melhor que o híbrido.
- Com textura e gloss alto (c = 1, gloss 0,9), o EF é 6433 e o híbrido 1789: o híbrido não herda a piora do EF (+13 % no EF, +6 % no híbrido).

## O que isso diz sobre o método

- Com textura, o híbrido reduz o RMSE do EM em 1,3 a 14 vezes nas cenas válidas e é o melhor ou o único bom em Q, B, F, T e R.
- Sem textura, o híbrido não é melhor que o EF e, com gloss, é pior. O híbrido fica pior que o EF em c = 0 com gloss ≥ 0,5 (6739 contra 6103; 7905 contra 6368; n = 1 por ponto). A causa não foi investigada.
- Nas cenas C e P, o EF isolado vence o híbrido por 6 a 7 vezes. O ganho sobre o EM não implica ganho sobre o EF.
- O erro angular das normais cresce com ambiente e gloss, mas não se traduz em erro de altura proporcional do híbrido nesta faixa de níveis (o EF sobe 17 % com o ambiente e 13 % com o gloss).
- Os efeitos por fator vêm de uma só semente (as réplicas só existem para F); os níveis de contraste, gloss, ambiente e focos têm n = 1 por ponto.
  Só as diferenças da cena F têm teste estatístico.
  Referência de ruído de render (etapa 0, §2): em Q, `rmse_syn` varia cerca de 1 % (0,93 %) entre hs01 e hs02. O efeito do gloss (+6 %) e o do ambiente (−10 %) no híbrido ficam acima desse ruído; ele é distinto da variação de geometria entre as réplicas da F.
