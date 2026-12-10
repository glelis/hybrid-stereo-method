# Conjuntos sintéticos controlados para o cap. 7: design

Data: 2026-12-05. Status: revisado (builder check); aguardando aprovação do usuário.

## Por quê

O cap. 7 avalia o método híbrido (EM + EF) em quatro conjuntos (d1–d4) feitos pelo Stolfi. Quatro cenas parecem
pouco, e os conjuntos estão **confundidos**: o d2 muda o brilho *e* o espaçamento dos focos; o d3 muda a cena *e* os
focos; o d4 muda a textura *e* os raios por pixel. Hoje não dá para dizer qual fator explica cada ganho ou perda.

O usuário quer resultados mais estruturados, com dois objetivos:

1. **Entender**: variar um fator de cada vez numa cena fixa, para ver onde o EM, o EF e o híbrido ganham e perdem.
2. **Generalizar**: mais cenas com objetos diferentes, para mostrar que o resultado não depende da cena Q.

## Metas, não metas, anti-metas

- **Meta**: um conjunto de cenas geradas pelo mesmo gerador, que difiram só no fator estudado. Rodar todas com a
  configuração final do cap. 7 e produzir tabelas e figuras que mostrem cada fator em separado, a interação
  textura × brilho e estatística sobre réplicas (média ± IC e teste pareado do híbrido contra o EM e o EF sozinhos).
- **Não meta**: reajustar a configuração do método para cada conjunto. A configuração é a da etapa F (commit
  7e0eb0c: laplaciano k9, gaussiana σ 2,5, interpolação quadrática, W^em = agudeza × c1, ζ = 0,3, Z^syn inicial = Z^em),
  igual para todos. Só a calibração geométrica por conjunto (pixel_size, sy) é medida, como já se faz hoje.
- **Não meta**: substituir os d1–d4. Eles continuam no capítulo como conjuntos externos.
- **Anti-meta**: conjuntos novos que ainda misturem dois fatores. Também falha se o d1 regenerado não reproduzir o
  d1 original (sinal de que a geração ou a conversão está errada).

## Restrições e fatos medidos

- Gerador: `JSLIBS/libmultifok`, programa `tests/0100_scene_make_frame/test_mfok_scene_make_frame` com o driver
  `make_images.py`. O sparse clone em `data/raw/datasets/_sources/github/JSLIBS` tem só as texturas; é preciso o
  código de `libjs`, `libgeo`, `libimg`, `libgausol` e `libmultifok`. Ele compila com gcc 13 `-O2` ligando um `.a`
  com todos os objetos que compilam (alguns arquivos não relacionados falham e não fazem falta). Não usa o
  `GENERIC*.make` do Stolfi.
- Tempo medido (1 núcleo, 512×384, cena Q): pilha de 12 focos de uma luz em hs01-kr07 leva 151 s; um quadro em hs02
  custa ≈ 2,8× um em hs01; brilho 0,9 quase não muda o tempo. As luzes são independentes → um processo por luz
  (máquina com 14 núcleos). Pipeline completo ≈ 6 min por run.
- A saída do gerador já tem o formato que o pipeline lê (`<cena>/<res-hs-kr>/L###/zf…-df…/` + `sharp/`); falta só
  copiar o `lights.npy` padrão (12×3, md5 78702c7c…, as mesmas 12 direções do `make_images.py`).
- PNG com Y invertido e 38 linhas de escala no topo (o pipeline já trata). Textura melon14 = noise01 × noise04
  (`make_noise_melon.sh` / `multiply_gray_textures.sh`).
- Cenas R, F e T usam zMax = zMin + 50, enquanto Q usa zMin + 2·384/3 ≈ 276: a faixa de Z muda com o tipo de cena,
  e portanto o passo dos focos (que é (zMax − zMin)/10) e o pixel_size calibrado também mudam.
- As cenas F e T sorteiam a posição dos objetos com semente fixa no código (`seed = 461517` e depois `463417` em
  `test_mfok_scene_make_frame.c`). É preciso expor a semente como parâmetro (`-seed`) para gerar réplicas.
- No gerador original, a mesma imagem de textura modula o albedo **e** o brilho (`patternGlo` = `patternLam`;
  `multifok_scene_object.c:470` mistura `bgGlo` = 0 e `fgGlo` pelo valor da textura). O brilho efetivo é ≈
  gloss × textura.

## Patch do gerador (decidido)

Um patch, guardado como `.patch` no repositório e aplicado sobre um commit fixo do JSLIBS, com duas opções. Com elas
desligadas, o programa se comporta exatamente como o original:

1. `-seed <n>`: substitui as duas sementes fixas (posição/cor dos objetos e ruído de renderização), por exemplo
   n e n + 1902.
2. `-uniformGloss`: o brilho passa a ser `fgGlo` em toda a superfície (patternGlo ≡ 1) e a textura modula só o
   albedo. **Decisão do usuário: usar nos conjuntos novos**, para que textura e brilho sejam fatores independentes.
   Consequência aceita: com essa opção, o d2 do Stolfi não é reproduzível, e "brilho g" não é o mesmo que nos
   conjuntos dele. A verificação contra o d1 (brilho 0) não é afetada.

## Abordagens consideradas

| | Ideia | Conjuntos | Por que sim / não |
|---|---|---|---|
| A. Um fator por vez | base fixa + uma curva por fator + tipos de cena | ~20 | curvas claras; não mostra interações |
| B. Fatorial completo | textura × brilho × ambiente × focos | ~100 | mostra tudo, mas é difícil de apresentar e analisar |
| **C. A + grade textura × brilho + réplicas** | ver abaixo | ~36 | **escolhida pelo usuário** |

A C foi escolhida porque as curvas de um fator explicam ganhos e perdas, a grade textura × brilho testa a
complementaridade (que é o argumento central do híbrido: o EM falha sem textura, o EF falha com brilho) e as réplicas
transformam "mais cenas" em estatística.

Decisão do usuário: **os raios por pixel não são um fator**. Ficam fixos num valor alto, escolhido depois de um teste
prévio que mostre se fazem diferença.

## O experimento

**Base**: cena Q, textura melon14 com contraste total, lambertiana (brilho 0), ambiente 0, 12 focos (passo 25,6,
df = 2·passo, como no `make_images.py`), 12 luzes padrão, 512×384, amostragem fixa (ver etapa 0).

**Etapa 0, teste de amostragem.** Gerar a base em hs01-kr07, hs02-kr07 e hs02-kr10 e rodar o pipeline nos três.
Se as métricas (r_syn, RMSE, erro angular das normais, ganho) mudarem pouco entre hs02-kr07 e hs02-kr10, fixar
**hs02-kr07** (175 raios/px, a do white01); senão, usar o maior. "Pouco" fica a critério do builder, que deve
reportar os números para o usuário confirmar antes de gerar o resto.

**Verificação contra o d1.** A base em hs01-kr07, sem `-seed` (sementes originais) e com textura melon14, tem de
reproduzir o d1 original: métricas do pipeline dentro de ~2 % (não se exige igualdade byte a byte, porque compilador
e libc diferentes mudam os últimos bits). Se falhar, parar e mostrar ao usuário antes de gerar os demais conjuntos.
Essa verificação é feita sem `-uniformGloss`; com brilho 0, a opção não muda nada, e o builder confirma isso
comparando as imagens com e sem ela.

**Curvas de um fator** (tudo o mais na base):

| Fator | Níveis | Observação |
|---|---|---|
| Contraste da textura | 0 · 0,25 · 0,5 · 1 | textura' = m + c·(melon14 − m), m = média da melon14: o albedo médio fica fixo e só o contraste muda. c = 0 é uniforme cinza (não branca como o white01; o d4 não serve de verificação). *Decisão minha.* |
| Brilho (gloss) | 0 · 0,25 · 0,5 · 0,9 | |
| Luz ambiente | 0 · 0,1 · 0,25 | |
| Número de focos | 6 · 12 · 24 | o passo e o df escalam juntos (df = 2·passo) |

**Grade textura × brilho**: os 4 × 4 níveis acima (16 conjuntos, 7 deles já estão nas curvas).

**Tipos de cena** (na base): D disco, B bola, C cone, P pirâmide, R rampa, F mistos sem sobreposição, T mistos com
sobreposição, além do Q.

**Faixa de Z por tipo de cena (decisão do usuário)**: manter o padrão do gerador. Cada cena recebe os 12 focos na
própria faixa de Z (≈ 50 para R/F/T, 256 para Q, 384 para D/B/C/P), o que mantém constante a resolução relativa em Z.
O pixel_size é calibrado por conjunto. Na tabela por tipo de cena, reportar os erros de altura também normalizados
pela faixa de Z (zMax − zMin), para que as cenas sejam comparáveis.

**Réplicas**: cena F com 10 sementes (a original + 9) na base, para estatística. A semente varia a posição e a cor
dos objetos **e** o ruído de renderização, então o IC cobre geometria e ruído. *Decisão minha.* As réplicas F ficam
na faixa de Z delas (≈ 50), e não na escala da base Q. A estatística delas se lê dentro da própria cena F.

Total de conjuntos novos ≈ 36 mais os 3 da etapa 0. Contagem: 1 base + 3 + 3 + 2 + 2 das curvas, 9 que só a grade
acrescenta, 7 tipos de cena e 9 sementes.

**Runs por conjunto**: o run final (híbrido, ζ = 0,3) e o run de integração sem âncoras (EF puro, como o
`hibrida_uh0_initzero` da etapa F). O EM puro já sai do run final (Z^em). Métricas: as do `coleta_metricas.py`.

**Análise**: uma figura por curva (métrica × nível, com EM, EF e híbrido); um mapa de calor do ganho do híbrido na
grade; uma tabela por tipo de cena; nas réplicas, média ± IC 95 % e teste pareado (Wilcoxon) do híbrido contra o EM e
o EF.

## Decisões do builder (sugestões, não exigências)

- Onde guardar: conjuntos gerados em `data/raw/datasets/hybrid/gen/` (nome no padrão do gerador mais um sufixo de
  fator); código do gerador fixado num commit do JSLIBS, com o patch da semente guardado como `.patch` no repositório;
  scripts em `scripts/tese_cap7/conjuntos/`.
- Como orquestrar (um processo por luz, fila de conjuntos), como calibrar o pixel_size por conjunto
  (`scripts/calibrate_dataset.py`), formato das tabelas e das figuras.
- Fluxo git: branch própria a partir da main e um commit squash na entrega.
