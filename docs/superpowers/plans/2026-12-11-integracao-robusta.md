# Integração robusta (IRLS) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** opção `hybrid.integration.robust` que repesa iterativamente as equações de inclinação (EF) e de âncora (EM)
pelo resíduo contra a solução corrente, mais o experimento do cap. 7 (fase de desenvolvimento em d1–d2, teste
congelado em d3, d4 e nos 36 conjuntos, com painéis de imagem).

**Architecture:** a 1ª integração é a de hoje (normais + zMos). O C grava em `integration/height-iters/level-00/`
o sistema que resolveu: `beg-G.fni` (inclinações já escaladas + peso) e `beg-H.fni` (âncoras + peso). As iterações
seguintes reintegram com `integrate_slopes_to_height` a partir desses arrays, com os pesos multiplicados pelos
fatores robustos. Assim nenhuma conversão normal → inclinação é reimplementada em Python. Funções puras em
`hybrid/robust.py`; o laço é chamado por `run_integration_stage`.

**Tech Stack:** Python 3, numpy, scipy (wilcoxon, ndimage), matplotlib, pytest; binário `gus_integrate_recursive`
(sem mudanças).

**Spec:** `docs/superpowers/specs/2026-12-11-integracao-robusta-design.md`

## Global Constraints

- Funções robustas: Tukey c = 4,685; Huber k = 1,345 (constantes padrão, não ajustadas); escala s = 1,4826 · MAD.
- Config padrão: `robust: {enabled: false, family: both, function: tukey, c: null, max_iter: 5, tol: 0.01, floor: 0.001}`.
- `enabled: false` → `height_map.npy` idêntico ao atual (nenhuma linha do caminho atual muda de comportamento).
- ζ = 0,3 fixo em todas as variantes; nada no método usa o GT; o binário C não é alterado.
- Escolha da variante só com d1 e d2, pela regra do sweep: maior média de r; empate se |Δr| < 0,005 e ΔRMSE < 2 %;
  no empate, a mais simples (anchors < gradients < both; huber < tukey).
- Fluxo git do CLAUDE.md: commits na branch `feat/integracao-robusta`; mensagens em português, com corpo em
  tópicos e a linha `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Âncoras com peso base 0 ou Z^em NaN (d4, c = 0, sem textura) nunca podem ser reativadas pelo laço; sem nenhuma
   âncora válida, a família Z é pulada em silêncio (teste na Task 3).
2. Resíduos todos nulos (MAD = 0) não podem dividir por zero: com s = 0, os fatores ficam 1 (teste na Task 1).
3. Datasets com sy = −1 (todos os do Stolfi): o resíduo de inclinação precisa dar ≈ 0 numa superfície integrável
   também com sy = −1 (teste na Task 2).
4. Run sem âncoras (`use_hints: false`, como o `ef_only`) com `family: both`: o laço só repesa inclinações e não
   falha (teste na Task 3).
5. Disco: as iterações do laço não gravam mapas intermediários (`report_step` 0) e não apagam os arquivos da 1ª
   integração (teste na Task 3).

---

### Task 1: funções puras de repesagem

**Files:**
- Create: `src/hybrid_stereo_method/hybrid/robust.py`
- Test: `tests/test_robust_weights.py`

**Interfaces:**
- Produces:
  - `mad_scale(r: np.ndarray, mask: np.ndarray) -> float` (1,4826 · mediana de |r − mediana(r)| em `mask`).
  - `tukey_weights(u: np.ndarray, c: float = 4.685) -> np.ndarray` ((1 − (u/c)²)² para |u| < c, senão 0).
  - `huber_weights(u: np.ndarray, k: float = 1.345) -> np.ndarray` (1 para |u| ≤ k, senão k/|u|).
  - `robust_factors(r: np.ndarray, mask: np.ndarray, function: str, c: float | None, floor: float) -> tuple[np.ndarray, float]`:
    devolve (fator em [floor, 1] dentro de `mask`, 1 fora; escala s). Com s = 0 ou não finito, fator 1 em tudo.
  - `anchor_residuals(H: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: H (Hv, Wv, 2), canal 0
    altura, canal 1 peso; Z (Hv, Wv). Devolve (r = H₀ − Z, máscara = peso > 0 & finito).
  - `slope_residuals(G: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: G (H, W, 3) com dZ/dX,
    dZ/dY e peso, tal como lido de `beg-G.fni` por `read_fni_to_image_array`; Z (H+1, W+1). Devolve
    (r = ‖G[..., :2] − ∇Z‖, máscara = peso > 0 & finito). ∇Z na célula = média das duas diferenças de vértices
    de cada eixo. O sinal de cada eixo no frame do array lido é fixado pelo teste da Task 2: deixe-o em
    constantes de módulo `_SX`, `_SY` (±1).
  - `max_change(new: np.ndarray, old: np.ndarray, mask: np.ndarray) -> float` (máx |new − old| em `mask`).

- [ ] **Step 1: Write the failing tests**

```python
def test_mad_scale_gaussian():          # n = 200_000, σ = 2 → mad_scale ≈ 2 (rel. 1e-2)
def test_tukey_shape():                 # w(0) == 1; w(4.685) == 0; w(10) == 0; monotona em [0, c]
def test_huber_shape():                 # w(1.0) == 1; w(2.69) ≈ 0.5
def test_factors_floor_and_outside():   # outlier 100σ → fator == floor (0.001); fora da máscara → 1
def test_factors_zero_scale():          # r todo zero → fatores todos 1, s == 0
def test_anchor_residuals_mask():       # peso 0 ou NaN → fora da máscara
def test_slope_residuals_plane():       # Z = a·x + b·y em vértices, G = (a·_SX, b·_SY) → r ≈ 0 (1e-12)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_robust_weights.py -v`
Expected: FAIL (ModuleNotFoundError: hybrid_stereo_method.hybrid.robust)

- [ ] **Step 3: Implement the functions in `src/hybrid_stereo_method/hybrid/robust.py`**

Puras, vetorizadas, sem E/S. `_SX = 1`, `_SY = 1` provisórios até a Task 2.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_robust_weights.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/hybrid_stereo_method/hybrid/robust.py tests/test_robust_weights.py
git commit   # feat: funções de repesagem robusta (Tukey, Huber, MAD, resíduos)
```

### Task 2: ida e volta pelo sistema gravado pelo C (fixa convenções)

**Files:**
- Modify: `src/hybrid_stereo_method/hybrid/robust.py`
- Test: `tests/test_robust_roundtrip.py` (marca `needs_binary`, como em `tests/test_integration_units.py`)

**Interfaces:**
- Consumes: `slope_residuals`, `anchor_residuals` (Task 1); `integrate_normals_to_height`,
  `integrate_slopes_to_height`, `IntegrateRecursiveConfig` (`hybrid/integrate.py`).
- Produces: `load_solved_system(iters_dir: Path) -> tuple[np.ndarray, np.ndarray | None]`: lê
  `level-00/beg-G.fni` (H, W, 3) e, se existir, `level-00/beg-H.fni` (H+1, W+1, 2). Devolve (G, H ou None).

- [ ] **Step 1: Write the failing tests**

```python
@needs_binary
@pytest.mark.parametrize("sy", [1.0, -1.0])
def test_reintegrate_from_solved_system_reproduces_height(tmp_path, sy):
    # normais de uma paraboloide 32×32 + hints = altura verdadeira com ruído, peso 0.5, ζ = 0.3,
    # slopes_scale (1.8, 1.8*sy), initial "hints"
    # Z1 = integrate_normals_to_height(...); G, H = load_solved_system(.../"r-iters")
    # Z2 = integrate_slopes_to_height(G, ..., config com slopes_scale (1, 1), hints_map=H, hints_weight=0.3)
    assert np.allclose(Z1, Z2, atol=1e-6 * np.ptp(Z1))

@needs_binary
@pytest.mark.parametrize("sy", [1.0, -1.0])
def test_slope_residual_zero_on_integrable_field(tmp_path, sy):
    # mesma paraboloide, sem hints; Z = integrate_normals_to_height(...); G, _ = load_solved_system(...)
    r, m = slope_residuals(G, Z)
    assert np.median(r[m]) < 1e-3 * np.median(np.linalg.norm(G[..., :2], axis=-1)[m])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_robust_roundtrip.py -v`
Expected: FAIL (load_solved_system não definida)

- [ ] **Step 3: Implement `load_solved_system` and fix `_SX`/`_SY`**

Leia os FNI com `read_fni_to_image_array`. Ajuste `_SX`/`_SY` até o 2º teste passar nos dois sinais de sy. Se o
1º teste falhar porque `beg-H.fni` já traz o peso multiplicado por ζ, ou não traz o canal de peso, documente o
achado no docstring e corrija aqui (passe `hints_weight` = 1 ou reconstrua H a partir do zMos expandido). O teste
de ida e volta é o critério.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_robust_roundtrip.py tests/test_robust_weights.py -v`
Expected: PASS (4 + 7)

- [ ] **Step 5: Commit**

```bash
git commit   # feat: leitura do sistema resolvido pelo C e convenção de sinais dos resíduos
```

### Task 3: laço IRLS, config e integração no estágio

**Files:**
- Modify: `src/hybrid_stereo_method/hybrid/robust.py`
- Modify: `src/hybrid_stereo_method/hybrid/stages.py` (`run_integration_stage`, após a integração atual)
- Modify: `configs/hb_experiment.yaml` (bloco `robust` com `enabled: false` e comentário apontando para o spec)
- Test: `tests/test_robust_loop.py`

**Interfaces:**
- Consumes: Tasks 1–2; `integrate_slopes_to_height`.
- Produces:
  - `@dataclass(frozen=True) RobustConfig(enabled: bool = False, family: str = "both", function: str = "tukey", c: float | None = None, max_iter: int = 5, tol: float = 0.01, floor: float = 0.001)`.
  - `parse_robust_config(d: dict | None) -> RobustConfig`: ValueError se `family` ∉ {anchors, gradients, both},
    `function` ∉ {tukey, huber}, `max_iter` < 1, `tol` ≤ 0 ou `floor` ∉ (0, 1).
  - `robust_integrate(iters_dir: Path, out_dir: Path, config: IntegrateRecursiveConfig, hints_weight: float, rc: RobustConfig) -> RobustResult`.
  - `@dataclass RobustResult(height: np.ndarray, factors_G: np.ndarray, factors_Z: np.ndarray | None, log: list[dict])`;
    cada item do log tem `iter`, `s_G`, `s_Z`, `frac_G_lt_0.5`, `frac_Z_lt_0.5`, `max_change`.
  - Arquivos novos em `integration/`: `robust_weights_G.npy`, `robust_weights_Z.npy` (se houver âncoras),
    `robust_log.json`, `height_map_irls0.npy` (cópia da 1ª integração). `height_map.npy` passa a ser o final.

Algoritmo de `robust_integrate` (o que a assinatura não determina):

```
G0, H0 = load_solved_system(iters_dir); Z = altura da 1ª integração (level-00/end-Z.npy)
fG = 1; fZ = 1
para k = 1..rc.max_iter:
    se family em (gradients, both): fG_novo, sG = robust_factors(slope_residuals(G0, Z)..., rc)
    se family em (anchors, both) e H0 tem âncora válida: fZ_novo, sZ = robust_factors(anchor_residuals(H0, Z)..., rc)
    G = G0 com peso·fG_novo; H = H0 com peso·fZ_novo
    Z = integrate_slopes_to_height(G, out_dir/"irls-k", config com slopes_scale (1,1) e report_step 0,
                                   hints_map=H, hints_weight)
    registrar log; parar se max_change(fG, fZ) < rc.tol
```

Os fatores são sempre recalculados a partir dos pesos BASE (G0, H0), nunca compostos entre iterações.

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_defaults_and_validation():     # {} → enabled False, both, tukey, 5, 0.01, 0.001; family "x" → ValueError
@needs_binary
def test_outlier_anchors_rejected(tmp_path):  # plano 48×48, normais exatas, hints = plano com 1 % de pontos +500
    # (peso 1), ζ = 0.3: RMSE(robusto anchors/tukey) < 0.5 × RMSE(1ª integração); fZ nos pontos ruins < 0.01
@needs_binary
def test_no_valid_anchors_skips_Z(tmp_path):  # hints com peso todo 0 e family both → factors_Z None, sem exceção
@needs_binary
def test_without_hints_gradients_only(tmp_path):  # sem -hints, family both → roda, factors_Z None
@needs_binary
def test_loop_keeps_first_integration_files(tmp_path):  # level-00/end-Z.npy da 1ª integração ainda existe;
    # nenhuma pasta irls-k/height-iters com it-*.fni
def test_stage_disabled_is_identical(...):    # run_integration_stage com robust ausente e com enabled False:
    # height_map.npy byte-idêntico (fixture pequena; reutilize a de tests/test_integration_outputs.py)
def test_rerun_accepts_robust_key():          # check_upstream_compatible(novo com robust, origem sem, "integration") == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_robust_loop.py -v`
Expected: FAIL (parse_robust_config / robust_integrate não definidas)

- [ ] **Step 3: Implement `RobustConfig`, `parse_robust_config`, `robust_integrate`; wire into `run_integration_stage`**

No estágio: `rc = parse_robust_config(integration_params.get("robust"))` antes da integração (config ruim falha
cedo); se `rc.enabled`, depois de gravar `height_map_irls0.npy`, chame `robust_integrate` com
`integration_output/"height-iters"`, troque `height_map` pelo resultado, grave os arquivos novos e registre no log
a última linha do `robust_log`. Com `enabled: false`, o código atual roda sem nenhuma diferença.

- [ ] **Step 4: Run the whole suite**

Run: `pytest -q`
Expected: tudo PASS (os testes antigos não mudam)

- [ ] **Step 5: Commit**

```bash
git commit   # feat: laço IRLS na integração (hybrid.integration.robust, desligado por padrão)
```

### Task 4: experimento, fase 1 (desenvolvimento em d1–d2) e congelamento

**Files:**
- Create: `scripts/tese_cap7/integracao_robusta.py`
- Output: `scripts/tese_cap7/saida/integracao_robusta.csv`, `integracao_robusta_regioes.csv`; runs em
  `data/results/tese_cap7_integracao_robusta/<ds>/<variante>/`

**Interfaces:**
- Consumes: `ablacao.py` (`AB.params_base`, `AB.run_final`, `AB.ultimo`, `AB.RAIZ`, `AB.SAIDA`) com a origem da
  etapa F (`sweep_v2/F/<ds>/hibrida_uh1_hw0.3`); `coleta_metricas.metricas_run`; `figuras.mascara_descont`.
  Padrão de `executar` igual ao de `calibracao_variancia.py` (rerun `--from_stage integration`,
  threads por env, `_run.log`, pula se já feito).
- Produces:
  - `VARIANTES = [(fam, fn) for fam in ("anchors","gradients","both") for fn in ("huber","tukey")]` e rótulo
    `f"{fam}_{fn}"`.
  - `CONGELADA: tuple[str, str] | None` (constante de módulo, preenchida no Step 4).
  - CLI: `python scripts/tese_cap7/integracao_robusta.py {dev,teste,conjuntos,coleta,paineis} [-j N] [--threads T]`.
  - CSV: `dataset, variante, r, rmse, rmse_descont, rmse_interior, n_iter, tempo_s`, com a linha `base`
    lida do run da etapa F.

- [ ] **Step 1: Implement `dev` (6 variantes × d1, d2) e `coleta` (CSV + regiões)**

- [ ] **Step 2: Run the dev phase**

Run: `python scripts/tese_cap7/integracao_robusta.py dev -j 6 --threads 2 && python scripts/tese_cap7/integracao_robusta.py coleta`
Expected: 12 runs "ok"; o CSV tem 14 linhas (12 + 2 bases)

- [ ] **Step 3: Apply the selection rule (Global Constraints) and print the decision**

O script imprime a tabela d1/d2 e a variante escolhida pela regra, com a justificativa (média, empates).

- [ ] **Step 4: Freeze**

Grave a escolha em `CONGELADA`. Depois deste commit, nenhum parâmetro do método muda até o fim do ciclo.

- [ ] **Step 5: Commit**

```bash
git commit   # feat: experimento da integração robusta, fase dev em d1-d2 e variante congelada
```

### Task 5: fase de teste (d3, d4 e 36 conjuntos) e estatística

**Files:**
- Modify: `scripts/tese_cap7/integracao_robusta.py` (subcomandos `teste`, `conjuntos`)
- Output: `saida/integracao_robusta.csv` (linhas d3, d4), `saida/integracao_robusta_conjuntos.csv`,
  `saida/integracao_robusta_replicas_F.csv`

**Interfaces:**
- Consumes: `CONGELADA`; runs dos conjuntos em `data/results/conjuntos_gen/<conj>/<ts>_<conj>/`. A origem é o
  run com `hybrid.integration.use_hints: true` no `config.yaml` (o "final"); o run do EF é o outro. Excluir
  `_verif-d1` e a cena D (degenerada).
- Produces: colunas `conjunto, rmse_em, rmse_ef, rmse_hib, rmse_hib_reaval, rmse_rob, r_hib, r_rob, gt_std`
  (RMSE = `rmse_syn_gt`/`rmse_em_gt` de `metricas_run`).

- [ ] **Step 1: Implement `teste`** — a variante congelada em d3 e d4, mais as outras 5 como sensibilidade
  (coluna `papel` = `teste` | `sensibilidade`).
- [ ] **Step 2: Implement `conjuntos`**:
  1. reavaliação da base: rerun da integração com `robust.enabled: false` → `rmse_hib_reaval`;
  2. a variante congelada → `rmse_rob`;
  3. teste de Wilcoxon pareado (`scipy.stats.wilcoxon`), robusto × híbrido atual, nas 10 réplicas de F.
- [ ] **Step 3: Run**

Run: `python scripts/tese_cap7/integracao_robusta.py teste -j 6 && python scripts/tese_cap7/integracao_robusta.py conjuntos -j 7 --threads 2 && python scripts/tese_cap7/integracao_robusta.py coleta`
Expected:
- todos "ok";
- `rmse_hib_reaval` igual a `rmse_syn_gt` do `conjuntos_metricas.csv` (rel. 1e-6). Se diferir, relatar a
  diferença e comparar contra a base reavaliada (decisão do spec).

- [ ] **Step 4: Commit**

```bash
git commit   # feat: fase de teste da integração robusta (d3, d4, 36 conjuntos, réplicas F)
```

### Task 6: painéis de imagem e leitura

**Files:**
- Modify: `scripts/tese_cap7/integracao_robusta.py` (subcomando `paineis`)
- Output: `scripts/tese_cap7/figs/integracao_robusta/<cena>.png`

**Interfaces:**
- Consumes: runs base e robusto; GT por `evaluation.loaders.find_sharp_dir` (hAvg, sem a faixa de escala);
  `robust_weights_{G,Z}.npy`.
- Produces: um painel por cena (d1–d4; Q, C, P, F sNA, Q c0 g0,9).
  - Linha 1: GT, Z base, Z robusto.
  - Linha 2: |erro| base, |erro| robusto, fator G, fator Z.
  - Erros após ajuste afim, com a mesma escala de cor nos dois painéis de erro; RMSE no título.

- [ ] **Step 1: Implement and run `paineis`**

Run: `python scripts/tese_cap7/integracao_robusta.py paineis`
Expected: 9 PNGs

- [ ] **Step 2: Read every panel (Read tool) and write down what changed**

Anéis mais finos ou não, pontos do EM sumiram ou não, artefato novo e onde os fatores caíram. As notas vão para o
relatório.

- [ ] **Step 3: Commit**

```bash
git commit   # feat: painéis base × robusto e mapas de fator
```

### Task 7: relatório do ciclo

**Files:**
- Create: `docs/relatorios/2026-12-11-integracao-robusta.md` (data do dia da entrega)

- [ ] **Step 1: Write the report** no formato do CLAUDE.md:
  - Pergunta, Código, Desenho, Resultados, Conclusão e Pendências;
  - tabelas com os números reais;
  - critério de sucesso do spec avaliado item por item;
  - leitura dos painéis (com os PNGs referenciados);
  - resultado negativo relatado como saiu.
- [ ] **Step 2: Decision on the default** — o padrão de `configs/hb_experiment.yaml` só muda para
  `enabled: true` se o critério de sucesso for atingido. Mesmo assim, só depois da confirmação do usuário na
  entrega. Até lá, fica como proposta no relatório.
- [ ] **Step 3: Run the full suite**

Run: `pytest -q`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git commit   # docs: relatório da integração robusta
```
