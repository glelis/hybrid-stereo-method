# Integração robusta (repesagem iterativa das equações): design

Data: 2026-12-11. Branch: `feat/integracao-robusta`. Status: aguardando aprovação do usuário.

## Por quê

O objetivo é melhorar os resultados dos caps. 7 e 8 da tese com uma técnica geral, não ajustada a uma cena.
A sintonia de parâmetros já se esgotou: ordem dos filtros, σ, refoco e confiança mudam o r em menos de 0,005.
O ζ é instável, e a calibração por variância foi refutada em 10/12/2026.

Os painéis de imagem dos conjuntos controlados (`relatorio_final/img/`) mostram dois mecanismos de erro:

1. **Pontos isolados do EM.** O Z^em tem manchas pequenas com altura errada e W^em alto. As âncoras levam essas
   manchas para o híbrido. Por isso o EF sozinho vence em C e P (RMSE 95 contra 671 em C). Esta é a leitura do
   usuário: o EM deixa passar ruído.
2. **Anéis nas bordas dos objetos.** Este é o erro dominante em Q, F e d1–d3, e o pior caso é c = 0 com brilho.
   O EM borra o degrau e o EF não mede a altura dele, então a integração o transforma numa rampa. Sem textura,
   o Z^em só tem sinal nos contornos, e as âncoras entram ali, erradas. Nos dados: o RMSE nas descontinuidades é
   3 a 5 vezes o do interior.

Os dois vêm do mesmo ponto. A integração é um único mínimos quadrados, e uma equação muito errada puxa a solução
com força proporcional ao quadrado do erro. O usuário priorizou os anéis, mas pediu que os dois sejam atacados com
uma técnica que melhore tudo.

## Metas, não metas, anti-metas

- **Meta:** uma opção `hybrid.integration.robust` que repesa as equações pelo resíduo em relação à solução
  corrente (estimador M por mínimos quadrados repesados iterativamente, IRLS). Ela deve ser avaliada com a
  configuração final do cap. 7 (etapa F) em d1–d4 e nos 36 conjuntos controlados, com números e painéis de
  imagem.
- **Meta:** mapas de peso final (onde a repesagem cortou), salvos por run e lidos junto com os painéis de altura e
  erro.
- **Não meta:** mexer no `gus_integrate_recursive` (C), nos estágios EM ou EF, ou reajustar ζ. ζ = 0,3 fica fixo
  em todas as variantes.
- **Não meta:** detectar bordas com limiares (abordagem B) ou trocar o integrador (abordagem C). B fica para um
  ciclo seguinte, se os anéis resistirem; C fica como trabalho futuro no cap. 8.
- **Anti-meta (solução viciada):**
  - qualquer parâmetro escolhido por cena ou com olhar nos conjuntos de teste;
  - qualquer uso do GT dentro do método;
  - constantes ajustadas fora das da literatura sem registro.
  Também é falha se a opção desligada não reproduzir a etapa F bit a bit.

## Abordagens consideradas

- **A. Repesagem robusta em volta do integrador atual (escolhida pelo usuário).** É geral e tem justificativa
  estatística padrão. Cabe num ciclo sem tocar no C e ataca os dois mecanismos com uma regra só.
  - Risco: num degrau grande, a solução borrada pode tornar a rampa "coerente" e a repesagem não a desfazer.
- **B. Detectar descontinuidades e cortar a integração ali.** É mais direta nos anéis, mas depende de limiares de
  detecção, que são o maior risco de vício.
- **C. Integrador variacional que preserva degraus** (Quéau, Durou e Aujol, 2018: TV, Mumford–Shah). É o mais
  elegante, mas exige um solver novo. É o mais caro.

## Como funciona

As equações que o integrador já resolve, com os pesos de hoje:

- **Inclinação (EF), por célula p (H×W):** peso base w^G₀[p] = W^ef[p] (4º canal das normais,
  `confidence_map.npy`).
- **Âncoras (EM), por vértice v ((H+1)×(W+1)):** peso base w^Z₀[v] = W^em[v] (canal de peso do
  `zMos_with_confidence.fni`), multiplicado por ζ dentro do C.

Laço, para k = 1 … K:

1. Integra com os pesos correntes e obtém Z_k (vértices).
2. Resíduos:
   - r_Z[v] = Z^em[v] − Z_k[v], nas âncoras válidas (Z^em finito, peso base > 0);
   - r_G[p] = ‖g^EF[p] − ∇Z_k[p]‖. A g^EF é a inclinação tirada das normais com a mesma conversão que o C usa
     (−n_x/n_z, −n_y/n_z, escala `slopes_scale` e orientação). O ∇Z_k[p] é a diferença média dos dois pares de
     vértices da célula em cada eixo.
3. Escala por família: s = 1,4826 · MAD dos resíduos com peso base > 0, recalculada a cada iteração.
4. Fator robusto: φ(r/s), com Tukey (c = 4,685) ou Huber (k = 1,345). São as constantes de eficiência de 95 % sob
   ruído gaussiano, fixas e não ajustadas.
5. Pesos novos: w = w₀ · max(φ, ε), com ε = 1e-3. O piso evita regiões desconectadas no sistema. A conferência da
   implementação deve garantir que o piso não muda o resultado de forma relevante.
6. Para quando a mudança relativa máxima dos fatores ficar abaixo de `tol` (1e-2), ou em K = `max_iter` (5).

Família repesada: `anchors` (só âncoras), `gradients` (só inclinação) ou `both`. Por que as duas famílias:

- **Pontos do EM:** a âncora discorda do EF e da vizinhança, ganha r_Z alto e perde peso.
- **Anéis:** a rampa forçada pela integração dá r_G alto nas células do degrau (o EF diz "plano", a solução diz
  "rampa"). As âncoras borradas da borda dão r_Z alto. Repesar as duas famílias é a única forma de soltar o
  degrau. Os experimentos dizem quanto disso acontece.

### Código

- `src/hybrid_stereo_method/hybrid/robust.py`: funções puras e testáveis, sem E/S: `tukey_weights`,
  `huber_weights`, `mad_scale`, `anchor_residuals`, `slope_residuals` (inclui a conversão normal → inclinação
  igual à do C) e `robust_factors`.
- `run_integration_stage` (`hybrid/stages.py`): se `robust.enabled`, roda o laço. A cada iteração grava normais
  e âncoras com os pesos novos em FNI temporários (um FNI de hints derivado, com o canal de peso trocado; nunca
  sobrescreve o do multifocus) e chama `integrate_normals_to_height` como hoje. Saídas novas em `integration/`:
  - `robust_weights_G.npy` e `robust_weights_Z.npy` (fatores finais);
  - `robust_log.json` (por iteração: s_G, s_Z, fração com fator < 0,5, mudança máxima).
  `height_map.npy` é o da última iteração.
- Config, com padrão desligado:
  `hybrid.integration.robust: {enabled: false, family: both, function: tukey, c: null, max_iter: 5, tol: 0.01, floor: 0.001}`.
  Com `c: null` vale a constante padrão da função. `configs/sweep_v2/base.yaml` e a etapa F não mudam.
- O `rerun.py` não precisa mudar: `robust` fica a jusante do fotométrico. Confirmar que o `check_upstream_compatible`
  aceita a chave nova em `hybrid.integration`.
- **Testes:**
  - unitários das funções de peso e da escala MAD;
  - `slope_residuals` contra uma superfície analítica (plano inclinado, resíduo ≈ 0), conferindo a convenção de
    sinal;
  - integração de um plano com 1 % de âncoras aberrantes: a solução robusta deve ficar mais perto do plano que a
    não robusta;
  - regressão: `enabled: false` gera o mesmo `height_map.npy` da integração atual.

### Experimento

Script `scripts/tese_cap7/integracao_robusta.py`, no padrão de `calibracao_variancia.py`: rerun a partir da
integração (`hybrid.rerun --from_stage integration`), com runs em `data/results/tese_cap7_integracao_robusta/`.

- **Origem:** etapa F (`sweep_v2/F/<ds>/hibrida_uh1_hw0.3`) para d1–d4, e os runs dos 36 conjuntos em
  `data/results/conjuntos_gen/`.
- **Variantes:** base (desligada) + {anchors, gradients, both} × {tukey, huber} = 7.
- **Fase 1, desenvolvimento (só d1 e d2):**
  - rodar as 6 variantes;
  - escolher uma pela regra do sweep: maior média de r; empate se |Δr| < 0,005 e ΔRMSE < 2 %; no empate vence a
    mais simples, na ordem anchors < gradients < both e huber < tukey;
  - registrar a escolha e congelar.
- **Fase 2, teste:**
  - só a variante congelada (e a base), sem nenhum ajuste, em d3, d4 e nos 36 conjuntos;
  - as outras 5 variantes também rodam em d3 e d4 e entram no relatório como análise de sensibilidade,
    explicitamente fora da escolha.
- **Métricas (as do avaliador):**
  - r e RMSE com ajuste afim no objeto;
  - RMSE nas descontinuidades e no interior (mesmo recorte de `ablacao_regioes_cap7.csv`);
  - nos conjuntos: RMSE/gt_std de EM, EF e híbrido, com o híbrido robusto como coluna nova;
  - teste pareado de Wilcoxon nas 10 réplicas de F, robusto contra o híbrido atual;
  - custo: tempo por run e número de iterações até convergir.
- **Imagens:**
  - para d1–d4 e para as cenas Q, C, P, F (sNA) e Q c0 g0,9: painel com Z, |erro| do híbrido atual e do robusto
    e os dois mapas de fator final (G e Z);
  - eu leio os painéis e descrevo no relatório o que mudou (anéis mais finos? pontos sumiram? apareceu artefato
    novo?), junto com os números.

### Critério de sucesso (declarado antes dos runs)

- Na fase 1, a variante congelada empata ou melhora d1–d2.
- Em d3, ganho além do empate, ou empate com queda do RMSE nas descontinuidades.
- Nos conjuntos:
  - o híbrido robusto fica ≤ EF em C, P e Q c0 g0,9, ou reduz a diferença;
  - não piora além do empate em nenhuma cena com textura.
- Resultado negativo ou parcial é relatado como saiu, com os painéis.

## Restrições e fatos

- O integrador é um subprocesso (`gus_integrate_recursive`). K iterações custam ≈ K vezes a integração atual.
- O hAvg é quantizado em 256 níveis e as alturas estão em unidades do pipeline. Os resíduos só usam saídas do
  método, nunca o GT.
- d4 e c = 0 não têm textura, e W^em é quase zero ali. O laço não pode dividir por zero nem reativar âncoras de
  peso base 0.
- Os runs dos conjuntos foram gerados pelo código da branch `feat/conjuntos-sinteticos` (worktree
  `hybrid-stereo-method-conjuntos`, ainda não integrada à main). O rerun só precisa da pasta do run e da config.
  **Chamada minha:** não integrar aquela branch antes. Com o código desta branch, reavaliar primeiro a variante
  base de cada conjunto e conferir se reproduz o `conjuntos_metricas.csv` (r e RMSE). Se não reproduzir, a
  comparação usa a base reavaliada, e a diferença vai para o relatório.
- O relatório do ciclo vai em `docs/relatorios/2026-12-11-integracao-robusta.md` (ou na data de entrega), seguindo
  o CLAUDE.md.

## O que fica para quem implementa

- O formato exato dos FNI temporários e onde ficam.
- Se o laço reaproveita Z_k como chute inicial (só se o C aceitar sem mudança; o padrão é manter `initial`
  = Z^em como na etapa F).
- O layout dos painéis, desde que tenha os elementos listados.
