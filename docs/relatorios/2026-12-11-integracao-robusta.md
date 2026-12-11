# Relatório: integração robusta (IRLS) no híbrido

11/12/2026 · branch `feat/integracao-robusta` · script `scripts/tese_cap7/integracao_robusta.py` · tabelas
`scripts/tese_cap7/saida/integracao_robusta.csv`, `integracao_robusta_conjuntos.csv`,
`integracao_robusta_replicas_F.csv` · painéis `scripts/tese_cap7/figs/integracao_robusta/` · runs em
`data/results/tese_cap7_integracao_robusta/`

## Pergunta

O híbrido perde para o EF quando o EM deixa passar ruído, e os anéis nas bordas dos objetos dominam o erro
(caps. 7 e 8). Uma técnica geral, sem ajuste por cena, resolve os dois? A técnica testada foi a repesagem
robusta (IRLS) das equações do integrador: equações com resíduo grande, de inclinação (EF) ou de âncora (EM),
perdem peso, e o sistema é resolvido de novo.

Spec: `docs/superpowers/specs/2026-12-11-integracao-robusta-design.md`. Plano:
`docs/superpowers/plans/2026-12-11-integracao-robusta.md`.

## Código

- `src/hybrid_stereo_method/hybrid/robust.py` (novo):
  - pesos de Tukey (c = 4,685) e de Huber (k = 1,345);
  - escala s = 1,4826·MAD, uma por cena e por família;
  - resíduos das âncoras (H − Z) e das inclinações (‖G − ∇Z‖ por célula);
  - leitura do sistema que o C gravou (`level-00/beg-G.fni`, `beg-H.fni`);
  - laço `robust_integrate`: até 5 iterações, piso de peso 0,001, fatores sempre aplicados sobre os pesos
    base.
- `hybrid/stages.py`: `run_integration_stage` lê `hybrid.integration.robust`. Com o bloco ligado, roda o laço
  depois da integração normal e grava:
  - `height_map_irls0.npy` (altura antes do laço);
  - `robust_weights_G.npy` e `robust_weights_Z.npy` (fatores finais);
  - `robust_log.json` (escala, fração de equações cortadas e mudança máxima, por iteração).
- `configs/hb_experiment.yaml`: bloco `robust` com **`enabled: false`**, o padrão mantido.
- Testes: `test_robust_weights.py` (7), `test_robust_roundtrip.py` (4) e `test_robust_loop.py` (9). O
  roundtrip confirma que reintegrar o sistema gravado reproduz a altura. Um teste de mutação fixa a convenção
  de sinais dos resíduos (_SX = _SY = +1).

## Desenho

- **Variantes:** família {anchors, gradients, both} × função {tukey, huber}. A base é o híbrido atual, com a
  melhor config (sweep v2).
- **Escolha:** só em d1 e d2. Vence a maior média de r; no empate (|Δr| < 0,005 e ΔRMSE < 2 % em cada
  conjunto), vence a variante mais simples.
- **Teste congelado:** d3, d4 e 37 conjuntos controlados. A cena D fica fora, por ser degenerada.
  - Nos conjuntos, a base foi reavaliada com o código novo e conferida contra a coleta original.
  - Nas 10 réplicas de gF foi aplicado o teste de Wilcoxon.
- **Métricas:**
  - r de Pearson e RMSE afim da altura;
  - RMSE nas regiões de descontinuidade e no interior (máscara de `figuras`, em unidades de cena);
  - nos conjuntos, RMSE/σ_GT.
- **Critério de sucesso (declarado antes dos runs):**
  1. empate ou melhora em d1 e d2;
  2. em d3, ganho além do empate, ou empate com queda do RMSE nas descontinuidades;
  3. robusto ≤ EF em C, P e Q c0 g0.9, ou diferença para o EF reduzida;
  4. nenhuma piora além do empate em cena com textura.

## Resultados

### Fase dev (d1, d2)

| variante | d1 r | d1 RMSE | d2 r | d2 RMSE | média r |
|---|---|---|---|---|---|
| base | 0,9842 | 1695,1 | 0,9868 | 2772,8 | 0,9855 |
| anchors_huber | 0,9691 | 2363,6 | 0,9664 | 4394,7 | 0,9678 |
| anchors_tukey | 0,8719 | 4691,8 | 0,8970 | 7558,0 | 0,8845 |
| gradients_huber | 0,9746 | 2144,1 | 0,9793 | 3459,2 | 0,9770 |
| gradients_tukey | 0,9397 | 3277,1 | 0,9747 | 3819,9 | 0,9572 |
| both_huber | 0,9865 | 1568,3 | 0,9867 | 2775,2 | 0,9866 |
| **both_tukey** | **0,9873** | **1520,0** | **0,9881** | **2625,2** | **0,9877** |

A variante congelada é both_tukey. both_huber fica fora do empate, porque seu RMSE em d1 é 3,2 % maior que o de both_tukey (1568,3 contra 1520,0).
Repesar só uma família piora tudo: cortar só as âncoras deixa o EF sem referência, e cortar só as inclinações
deixa o ruído do EM sem contrapeso.

### d1–d4 (base × both_tukey)

| | r base | r robusto | RMSE base | RMSE robusto | descont. base → robusto | interior base → robusto |
|---|---|---|---|---|---|---|
| d1 (dev) | 0,9842 | 0,9873 | 1695,1 | 1520,0 | 24,84 → 24,98 | 5,15 → 4,24 |
| d2 (dev) | 0,9868 | 0,9881 | 2772,8 | 2625,2 | 13,69 → 13,52 | 2,46 → 2,11 |
| d3 (teste) | 0,9725 | 0,9728 | 3913,6 | 3893,7 | 7,75 → 7,70 | 2,68 → 2,67 |
| d4 (teste, sem textura) | 0,7909 | **0,6487** | 5862,6 | **7290,5** | 35,95 → 33,80 | 20,17 → **25,60** |

### Conjuntos controlados (RMSE/σ_GT; menor é melhor)

- A base reavaliada reproduz a coleta original em 38 de 38 conjuntos (tolerância relativa 1e-6).
- O robusto melhora 30 dos 37 conjuntos e piora 7.
- **Réplicas gF (n = 10):** o robusto melhora as 10. RMSE médio 4954,8 contra 5170,2 (−4,2 %); Wilcoxon
  W = 0, p = 0,0020.

| cena | EM | EF | híbrido | robusto | Δ robusto/híbrido |
|---|---|---|---|---|---|
| B | 0,201 | 0,357 | 0,088 | 0,086 | −2,7 % |
| T | 0,314 | 0,915 | 0,238 | 0,227 | −4,6 % |
| F sNA | 0,429 | 0,837 | 0,333 | 0,319 | −4,1 % |
| Q c1 g0 (base) | 0,415 | 0,596 | 0,176 | 0,160 | −9,2 % |
| Q c1 f24 | 0,329 | 0,582 | 0,155 | 0,137 | −11,5 % |
| Q c0.5 g0.9 | 0,463 | 0,659 | 0,237 | 0,214 | −9,8 % |
| Q c0.25 g0 | 0,558 | 0,594 | 0,274 | 0,273 | −0,1 % |
| **C** | 0,276 | **0,006** | 0,045 | 0,049 | **+9,1 %** |
| **P** | 0,483 | **0,006** | 0,034 | 0,051 | **+49,2 %** |
| **R** | 0,164 | 0,040 | 0,011 | 0,014 | **+21,8 %** |
| **Q c0 g0** | 0,997 | 0,601 | 0,605 | 0,701 | **+15,8 %** |
| **Q c0 g0.25** | 0,996 | 0,619 | 0,624 | 0,721 | **+15,6 %** |
| **Q c0 g0.5** | 0,992 | 0,637 | 0,703 | 0,885 | **+25,8 %** |
| **Q c0 g0.9** | 0,988 | 0,665 | 0,825 | 0,896 | **+8,6 %** |

Nos demais conjuntos Q, com c ≥ 0,25, o robusto melhora de −1,7 % a −11,5 %. A lista completa está em
`integracao_robusta_conjuntos.csv`.

### O que as imagens mostram

Painéis de 8 quadros:
- linha de cima: GT, híbrido atual, híbrido robusto e |erro| robusto − |erro| atual;
- linha de baixo: |erro| atual, |erro| robusto, fator final das inclinações e fator final das âncoras.

1. **Anéis (d1, Q c1 g0):** o anel largo do cilindro plano (canto superior direito) afina muito. A diferença
   mostra um anel azul forte nesse objeto. Nos outros três objetos os anéis ficam mais finos, mas com picos
   mais concentrados. Por isso o RMSE da região de descontinuidade quase não muda (24,84 → 24,98) e o ganho
   aparece todo como "interior". O anel não some, só fica mais estreito.
2. **O fator das inclinações zera o interior inteiro dos objetos** em d1, Q, d4 e Q c0, e não só as bordas. A
   escala s é uma só por cena, e o fundo plano, onde o resíduo é quase zero, a puxa para baixo. Assim, toda
   inclinação de um objeto inclinado ou curvo parece aberrante, e o EM passa a mandar no interior. Isso
   aparece nos topos com manchas granulares na altura robusta de d1 e Q.
3. **Sem textura (d4, Q c0):** com as inclinações cortadas no interior, as âncoras do EM, que estão erradas,
   passam a dominar. O erro do interior sobe (cilindros e pirâmide ficam vermelhos na diferença). É o
   mecanismo da queda de d4 (0,79 → 0,65).
4. **C e P (onde o EF vence):**
   - o fator das inclinações cai ao longo de filamentos finos no fundo plano;
   - o fator das âncoras fica salpicado;
   - o fundo ganha um erro granular (manchas vermelhas espalhadas na diferença);
   - os pontos isolados do EM, que eram o alvo, continuam lá: a repesagem não os isolou como aberrantes,
     porque a escala baixa também corta inclinações boas à volta deles.

### Tempo

O critério de parada (mudança máxima < 0,01) nunca dispara: os pixels perto do corte do Tukey oscilam a cada
iteração. O laço sempre roda 5 iterações, ou seja, cerca de 6 integrações por run (≈ 230 s em d1 e ≈ 600 s
nos conjuntos 512×384).

## Conclusão

Critério de sucesso, item a item:

| item | resultado |
|---|---|
| 1. empate ou melhora em d1 e d2 | **atingido**: melhora nos dois |
| 2. ganho em d3, ou queda do RMSE nas descontinuidades | **não atingido**: empate (0,9725 → 0,9728) e descontinuidades 7,75 → 7,70 |
| 3. robusto ≤ EF em C, P e Q c0 g0.9, ou diferença reduzida | **não atingido**: a diferença aumenta nas três |
| 4. nenhuma piora em cena com textura | **não atingido**: R piora 21,8 % |

- **Decisão:** a integração robusta fica no código, **desligada por padrão** (`enabled: false`). Ela não entra
  como método da tese na forma atual.
- **Ganho real:** −4 % a −11 % no RMSE nas cenas texturizadas em que o híbrido já vence o EF (30 de 37
  conjuntos; réplicas F com p = 0,002).
- **Perdas:** ela piora justamente os dois casos que motivaram o ciclo:
  - as cenas em que o EF vence (C, P, R);
  - as cenas sem textura (d4 e Q c0).
- **Anéis:** afinam, mas não somem.
- **Causa nas imagens:** uma escala MAD única por cena não serve para resíduos de inclinação, porque o
  resíduo esperado cresce com a inclinação e com a curvatura. Com essa escala, o "robusto" corta as
  inclinações boas do interior dos objetos e entrega a altura ao EM, que é o oposto do que se queria.
- **Descartadas:** a repesagem de uma família só e as variantes Huber.

## Pendências

- **Escala local ou heteroscedástica:** a escala do resíduo de inclinação teria que ser local (MAD em janela)
  ou normalizada pelo peso W^ef ou pela inclinação. A hipótese é que isso preserva o interior dos objetos e
  mantém o corte nas bordas. É o próximo ciclo natural, e pede um spec novo.
- **Âncoras do EM:** cortar âncoras pelo resíduo não isola os pontos isolados do EM. Um filtro na entrada, antes
  da integração (por exemplo, a consistência local da profundidade do EM), deve atacar isso melhor do que o
  IRLS.
- **Laço:** trocar o critério de parada por uma mudança relativa ou pela RMS da mudança, ou fixar 2–3
  iterações, para cortar o custo.
- **Cena D:** continua fora da análise, por ser degenerada.
