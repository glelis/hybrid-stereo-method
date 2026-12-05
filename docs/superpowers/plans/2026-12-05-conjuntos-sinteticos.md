# Conjuntos sintéticos controlados (cap. 7): plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** gerar ≈ 36 conjuntos híbridos sintéticos que variam um fator de cada vez (mais a grade textura × brilho, os
tipos de cena e as réplicas), rodar neles a configuração final do cap. 7 e produzir tabelas, figuras e estatística.

**Architecture:** um gerador C (libmultifok do Stolfi, com patch) compilado fora do git. Scripts Python em
`scripts/tese_cap7/conjuntos/` cuidam de: texturas → catálogo declarativo de conjuntos → geração (um processo por luz)
→ calibração e registro → runs (no padrão do `etapa_F.py`) → análise. Há uma barreira (Task 7) que exige a
confirmação do usuário antes de gerar tudo.

**Tech Stack:** gcc 13, libpng/libjpeg/zlib; Python 3 (numpy, Pillow, PyYAML, scipy 1.16, matplotlib), pytest com o
marcador `slow` já existente.

**Spec:** `docs/superpowers/specs/2026-12-05-conjuntos-sinteticos-design.md`

## Global Constraints

- Fluxo git: nada vai direto na main. Trabalhar na branch `feat/conjuntos-sinteticos`, criada **a partir da main**
  num worktree `../hybrid-stereo-method-conjuntos` (`git worktree add ../hybrid-stereo-method-conjuntos -b feat/conjuntos-sinteticos main`).
  O checkout principal tem trabalho do cap. 7 sem commit, que não deve ser tocado. No worktree, criar o link
  `data -> /home/lelis/Documents/Projetos/hybrid-stereo-method/data` e conferir que o `git status` não lista o `data`
  (se listar, acrescentar `/data` em `.git/info/exclude`). Commits por task na branch; a entrega final é um commit
  squash na main feito pelo usuário. Não apagar a branch.
- Configuração do método = a do run final da etapa F do d1 (`data/results/sweep_v2/F/d1/hibrida_uh1_hw0.3/<último>/parameters.yaml`),
  igual para todos os conjuntos: ζ = `hints_weight` 0,3, `use_hints` True. Por conjunto mudam só `experiment.paths`
  (input, data_folder, output) e `hybrid.integration.pixel_size` e `sy` (calibrados).
- JSLIBS fixado no commit `9667161f06fe68196a47342a2a0d786c15074caa` (o mesmo do clone esparso em `data/raw/datasets/_sources/`).
- Geometria (de `make_images.py`): 512×384, ppu 1, zMin 20; zMax = zMin + 50 (R, F, T), zMin + 2·384/3 = 276 (Q),
  zMin + 384 = 404 (D, B, C, P). Com N focos: passo = (zMax − zMin)/(N − 2), df = 2·passo, focos de zMin − passo/2 a
  zMax + passo/2. Para Q com N = 12, isso dá exatamente os `zf007.2000 … zf288.8000-df051.2000` do d1.
- Luzes: as 12 linhas de `data/raw/datasets/hybrid/stQ-melon14-amb0.00-glo0.00-0512x0384-hs01-kr07/lights.npy`
  (iguais às `lightDirs` do `make_images.py`). Copiar esse arquivo para cada conjunto.
- Base: cena Q, melon14 com contraste 1, gloss 0, ambient 0, 12 focos, `-uniformGloss` ligado, sem `-seed` (sementes
  originais). Amostragem: hs02-kr07, salvo se a Task 7 decidir outra coisa.
- Níveis: contraste 0 · 0,25 · 0,5 · 1; gloss 0 · 0,25 · 0,5 · 0,9; ambient 0 · 0,1 · 0,25; focos 6 · 12 · 24;
  cenas D B C P R F T (Q é a base); réplicas F com as sementes `None` (original) e 1…9.
- Contraste: `t' = m + c·(t − m)`, m = média da melon14, com t em [0, 1].
- melon14 = noise01 × noise04 (produto pixel a pixel em [0, 1], 1024×1024, PNG de 16 bits), a partir de
  `data/raw/datasets/tools/libmultifok-textures/`. (O `multiply_gray_textures.sh` do Stolfi tem bugs; não usar.)
- Conjuntos em `data/raw/datasets/hybrid/gen/<nome>/` (L###/ diretamente embaixo, como os d1–d4); runs em
  `data/results/conjuntos_gen/<nome>/<cfg>/`; registro em `configs/conjuntos_gen/datasets.yaml`; saídas de análise
  em `scripts/tese_cap7/conjuntos/saida/`.
- Os comentários e os nomes no código seguem o estilo dos scripts do cap. 7 (português).

## Review Focus

1. **Geração interrompida no meio** (luz faltando ou quadro truncado): rodar de novo tem de completar só o que
   falta, nunca tratar o conjunto parcial como pronto. Teste em Task 4.
2. **Patch que muda o comportamento padrão**: sem `-seed` e sem `-uniformGloss`, o binário tem de produzir imagens
   idênticas às do original. Teste em Task 1.
3. **Conjunto confundido** (dois fatores diferindo da base): todo conjunto de curva difere da base em exatamente um
   campo. Teste em Task 3.
4. **Calibração que falha ou dá sy inesperado** (cenas rasas R/F/T, contraste 0): o registro tem de anotar o valor
   e avisar, sem gravar pixel_size NaN. Teste em Task 5.
5. **Run que falha**: a coleta tem de listar os conjuntos sem métrica, em vez de omiti-los em silêncio das figuras.
   Teste em Task 8.

---

### Task 1: Gerador com patch (`-seed`, `-uniformGloss`) e build reprodutível

**Files:**
- Create: `scripts/tese_cap7/conjuntos/gerador/jslibs-seed-uniformgloss.patch`
- Create: `scripts/tese_cap7/conjuntos/gerador/build.sh`
- Create: `tests/test_conjuntos_gerador.py`

**Interfaces:**
- Produces: binário `data/tools/libmultifok/test_mfok_scene_make_frame` (patched) e
  `data/tools/libmultifok/test_mfok_scene_make_frame.orig` (sem patch, só para teste); a constante
  `BIN = RAIZ / "data/tools/libmultifok/test_mfok_scene_make_frame"`. Opções novas: `-seed <n>` (posição e cor dos objetos
  com semente n e ruído de renderização com n + 1902; se ausente, mantém 461517 e 463417) e `-uniformGloss` (o
  `patternGlo` passa a valer 1 em todo ponto).

- [ ] **Step 1: Criar o worktree e a branch** conforme Global Constraints e conferir `git status` limpo.
- [ ] **Step 2: Escrever `build.sh`**: `git clone --filter=blob:none --sparse` do JSLIBS em `data/tools/libmultifok/src`,
  `checkout 9667161…`, sparse `libjs libgeo libimg libgausol libmultifok`. Compila duas vezes, sem e com o patch
  (`git apply`): cada `.c` com `gcc -O2 -w -I… -I/usr/include/libpng16 -c` (ignorando os que falham), monta um `.a`
  e liga `tests/0100_scene_make_frame/test_mfok_scene_make_frame.c` com `-lpng -ljpeg -lz -lm`. É idempotente.
  Esse procedimento já foi validado à mão em 2026-12-05.
- [ ] **Step 3: Escrever o patch** em `test_mfok_scene_make_frame.c`: campos `int64_t seed` (−1 = ausente) e
  `bool_t uniformGloss` nas opções, o parse dos dois keywords opcionais e o uso nas duas chamadas `srand/srandom` e em
  `patternGlo`.
- [ ] **Step 4: Escrever os testes (marcados `slow`)**, todos em render minúsculo (`-imageSize 64 48`, `-sceneSize 0 64 0 48 20 70`,
  `-pixSampling 0 -dirSampling 1`, um foco):
  - `test_patch_sem_opcoes_igual_original`: cena F, gloss 0,5 → `sVal.png` e `hAvg.png` byte-idênticos entre `.orig` e o patched.
  - `test_uniform_gloss_com_gloss_zero_nao_muda`: cena Q, gloss 0, com e sem `-uniformGloss` → `sVal.png` idênticos.
  - `test_uniform_gloss_muda_com_gloss`: gloss 0,9, com e sem → `sVal.png` diferentes.
  - `test_seed_reprodutivel_e_muda_cena`: cena F, `-seed 3` duas vezes → `hAvg.png` iguais; `-seed 3` contra `-seed 4` → diferentes.
- [ ] **Step 5: Rodar** `bash scripts/tese_cap7/conjuntos/gerador/build.sh && pytest tests/test_conjuntos_gerador.py -v -m slow` → 4 PASS.
- [ ] **Step 6: Commit** (`feat: gerador libmultifok com -seed e -uniformGloss`).

### Task 2: Texturas (melon14 e contraste)

**Files:**
- Create: `scripts/tese_cap7/conjuntos/texturas.py`
- Create: `tests/test_conjuntos_texturas.py`

**Interfaces:**
- Produces: `melon14() -> np.ndarray` (float64 1024×1024 em [0, 1]); `com_contraste(t: np.ndarray, c: float) -> np.ndarray`;
  `arquivo_textura(c: float) -> Path` (grava, se ainda não existe, `data/tools/libmultifok/texturas/melon14-c{c:.2f}.png` em 16 bits e devolve o caminho).

- [ ] **Step 1: Testes**:
  - `test_melon14_e_produto`: `melon14() == n01*n04` (lidos como uint16/65535), com shape (1024, 1024) e faixa [0, 1].
  - `test_contraste_preserva_media`: para c em (0, 0.25, 0.5, 1), `abs(com_contraste(t,c).mean() - t.mean()) < 1e-9` e `std` ≈ c·std(t) (rel 1e-6).
  - `test_contraste_zero_uniforme` e `test_contraste_um_identidade` (`np.array_equal` depois da ida e volta pelo PNG de 16 bits, tolerância 1/65535).
- [ ] **Step 2: Rodar e ver falhar.** **Step 3: Implementar.** **Step 4: Rodar e ver passar.**
- [ ] **Step 5: Commit.**

### Task 3: Catálogo declarativo de conjuntos

**Files:**
- Create: `scripts/tese_cap7/conjuntos/catalogo.py`
- Create: `tests/test_conjuntos_catalogo.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class Conjunto:
      cena: str = "Q"; contraste: float = 1.0; gloss: float = 0.0; ambiente: float = 0.0
      n_focos: int = 12; seed: int | None = None; hs: int = HS; kr: int = KR
      def nome(self) -> str          # ex. "gQ-c1.00-g0.00-a0.00-f12-sNA-hs02-kr07"
      def z_faixa(self) -> tuple[float, float]
      def focos(self) -> tuple[float, float, float, float]   # (zf_min, zf_max, passo, df)
  HS, KR = 2, 7                      # alterados só pela decisão da Task 7
  BASE = Conjunto()
  def catalogo() -> list[tuple[str, Conjunto]]   # (grupo, conjunto); grupos: base, contraste, gloss, ambiente, focos, grade, cena, replica
  def unicos() -> list[Conjunto]                 # sem repetição, na ordem do catálogo
  def amostragem_etapa0() -> list[Conjunto]      # BASE com (1,7), (2,7), (2,10)
  ```

- [ ] **Step 1: Testes**:
  - `test_total_unicos == 36`.
  - `test_curvas_um_fator`: cada conjunto dos grupos contraste/gloss/ambiente/focos/cena/replica difere de `BASE` em
    exatamente um campo (para réplica, o campo `seed` além de `cena="F"`: compara com `Conjunto(cena="F")`).
  - `test_grade_16`: o grupo grade tem os 16 pares (contraste, gloss) dos níveis.
  - `test_focos_q12_reproduz_d1`: `BASE.focos()` = (7.2, 288.8, 25.6, 51.2) (aprox. 1e-9) e gera 12 planos.
  - `test_z_faixa_por_cena`: Q → (20, 276), R/F/T → (20, 70), D/B/C/P → (20, 404).
  - `test_nomes_unicos` e `test_nome_estavel` (o nome da BASE é igual à string do exemplo acima).
- [ ] **Step 2–4: falhar → implementar → passar.** **Step 5: Commit.**

### Task 4: Geração de um conjunto

**Files:**
- Create: `scripts/tese_cap7/conjuntos/gerar.py`
- Create: `tests/test_conjuntos_gerar.py`

**Interfaces:**
- Consumes: `BIN` (Task 1), `arquivo_textura` (Task 2), `Conjunto` (Task 3).
- Produces: `DEST = RAIZ / "data/raw/datasets/hybrid/gen"`; `comando(c: Conjunto, luz: int, pasta: Path, uniform_gloss: bool = True, tamanho: tuple[int, int] = (512, 384)) -> list[str]`;
  `completo(pasta: Path, c: Conjunto) -> bool`; `gerar(c: Conjunto, j: int = 12, uniform_gloss: bool = True, dest: Path = DEST, tamanho=(512, 384)) -> Path`
  (`tamanho` só existe para os testes; a faixa de Z vem sempre de `Conjunto.z_faixa()`)
  (devolve `dest/<nome>`). CLI: `python scripts/tese_cap7/conjuntos/gerar.py [--grupo G | --todos | --etapa0] [-j 12]`.
  Grava `dest/<nome>/conjunto.json` com os campos do `Conjunto`, o commit do JSLIBS e `uniform_gloss`.

- [ ] **Step 1: Testes**:
  - `test_comando_base`: contém `-sceneType Q`, `-focusHeight 7.2000 to 288.8000 step 25.6000`, `-dephOfFocus 51.2`, `-gloss 0.00`,
    `-ambient 0.00`, `-pixSampling 2`, `-dirSampling 7`, `-uniformGloss`, `-lightDir` igual à linha `luz` do `lights.npy`, e **não** contém `-seed`.
  - `test_comando_replica_tem_seed`: `Conjunto(cena="F", seed=3)` → `-seed 3`.
  - `test_completo_detecta_parcial`: numa pasta temporária com L000–L011, cada uma com N `zf*/sVal.png` e `sharp/hAvg.png`,
    mais `lights.npy` → True; apagar um `sVal.png` de uma luz → False; faltar `lights.npy` → False.
  - `test_gerar_retoma` (slow, `Conjunto(cena="F", n_focos=3, hs=0, kr=1)` com `tamanho=(64, 48)` em `tmp_path`): gerar, apagar a pasta `L005`, gerar de novo →
    só a L005 é renderizada (contar chamadas) e `completo` volta a True.
- [ ] **Step 2–4: falhar → implementar → passar.** Cada luz roda num processo próprio (`ProcessPoolExecutor(j)`) na pasta
  `L{luz:03d}`. Uma luz cuja pasta existe mas está incompleta é apagada e refeita.
- [ ] **Step 5: Commit.**

### Task 5: Calibração e registro

**Files:**
- Create: `scripts/tese_cap7/conjuntos/registrar.py`
- Create: `configs/conjuntos_gen/datasets.yaml` (gerado)
- Create: `tests/test_conjuntos_registrar.py`

**Interfaces:**
- Consumes: `calibrate(data_dir, workdir, results_dir=None) -> dict` de `hybrid_stereo_method.evaluation.calibration`
  (usar `report["pixel_size"]["pixel_size"]` e `report["sign_gt"]["sy"]`); `gerar.DEST`; `catalogo.unicos()`.
- Produces: `registrar(nomes: list[str], calib=calibrate) -> dict[str, dict]`, que grava/atualiza
  `configs/conjuntos_gen/datasets.yaml` com uma entrada por conjunto: `{input, data_folder, pixel_size, sy, grupo(s), z_faixa}`, no formato de
  `configs/sweep_v2/datasets.yaml`. `carregar() -> dict[str, dict]`.

- [ ] **Step 1: Testes** (com `calib` falso):
  - `test_registra_campos`: entrada com `pixel_size` arredondado a 2 casas, `sy`, `data_folder == nome`, `input == "data/raw/datasets/hybrid/gen"`.
  - `test_pixel_size_invalido`: um `calib` que devolve NaN ou levanta exceção → a entrada fica com `pixel_size: null` e `erro: <msg>`,
    e `registrar` imprime aviso. Os demais conjuntos são registrados normalmente.
  - `test_sy_diferente_avisa`: sy = +1 → aviso no stdout (todos os conjuntos do Stolfi têm sy = −1).
- [ ] **Step 2–4: falhar → implementar → passar.** **Step 5: Commit.**

### Task 6: Runs (híbrido final e EF puro)

**Files:**
- Create: `scripts/tese_cap7/conjuntos/rodar.py`
- Create: `tests/test_conjuntos_rodar.py`

**Interfaces:**
- Consumes: `registrar.carregar()`; `ablacao.ultimo(pasta)`; o `parameters.yaml` do run final F do d1 (ver Global Constraints).
- Produces: `RES = RAIZ / "data/results/conjuntos_gen"`; `params(nome: str, ent: dict) -> dict` (config final para o
  conjunto); `specs(nome) -> list[tuple[str, str, dict]]` com `("final", "full", p)` e
  `("ef_only", "integration", p_ef)`, onde `p_ef` = `use_hints=False, initial_method="zero"`, como em `etapa_F.specs`;
  `run_dir(nome, cfg) -> Path | None`. CLI: `rodar.py [--nomes n1,n2 | --todos] [-j 6]`. O `ef_only` roda depois do
  `final` do mesmo conjunto (é um rerun a partir dele, `--source_run`).

- [ ] **Step 1: Testes**:
  - `test_params_sobrescreve_so_o_necessario`: comparado ao template, só mudam `experiment.paths.{input,data_folder,output}`,
    `hybrid.integration.pixel_size` e `sy`; `hints_weight == 0.3`.
  - `test_ef_only`: `use_hints is False`, `initial_method == "zero"`, o resto igual ao `final`.
  - `test_pula_pixel_size_nulo`: entrada com `pixel_size: null` → não gera specs e imprime motivo.
- [ ] **Step 2–4: falhar → implementar → passar** (reaproveitar a lógica de `etapa_F.executar`: idempotente, `_run.log`, threads por env).
- [ ] **Step 5: Commit.**

### Task 7: Etapa 0 e verificação contra o d1 (BARREIRA, exige o usuário)

**Files:**
- Create: `scripts/tese_cap7/conjuntos/etapa0.py`
- Create: `docs/relatorios/conjuntos_gen/etapa0.md` (gerado e comentado)

**Interfaces:**
- Modify: `scripts/tese_cap7/coleta_metricas.py`: extrair `metricas_run(rd: Path) -> dict` de `linha`, sem mudar a saída atual.
- Consumes: Tasks 2–6.
- Produces: `metricas_run(rd) -> dict` (os campos de hoje, exceto `dataset/config/run`; usado aqui e na Task 8) e a decisão `HS, KR` em `catalogo.py`.

- [ ] **Step 0: `metricas_run`.** Teste `test_metricas_run_igual_linha` em `tests/test_conjuntos_coleta.py` (para um run F
  real do d1, mesmos valores que a `linha` atual). Depois de extrair a função, `python scripts/tese_cap7/coleta_metricas.py`
  tem de gerar `metricas_cap7.csv` idêntico (`git diff --stat` vazio nesse arquivo). Commit.

- [ ] **Step 1: Verificação d1.** Gerar `BASE` com hs=1, kr=7 **sem `-uniformGloss`** (`gerar(..., uniform_gloss=False)`, pasta
  `gen/_verif-d1`), registrar e rodar `final`. Comparar com o run final F do d1 (`sweep_v2/F/d1/hibrida_uh1_hw0.3`):
  `r_syn, rmse_syn_gt, r_em, rmse_em_gt, ang_media_graus, ganho_rmse` com diferença relativa ≤ 2 %. Se falhar, PARAR
  e reportar a tabela ao usuário, com a primeira suspeita (a textura melon14 reconstruída).
- [ ] **Step 2: Teste de amostragem.** Gerar e rodar `amostragem_etapa0()`. Tabela com as mesmas 6 métricas para
  hs01-kr07, hs02-kr07 e hs02-kr10, mais o tempo de geração de cada uma.
- [ ] **Step 3: Escrever `etapa0.md`** com as duas tabelas e uma recomendação (hs02-kr07, se a diferença para hs02-kr10 for
  pequena; senão, hs02-kr10). **PARAR e pedir ao usuário que confirme a amostragem.**
- [ ] **Step 4:** ajustar `HS, KR` se o usuário decidir outra coisa e rodar de novo os testes da Task 3. Commit.

### Task 8: Gerar e rodar tudo e coletar

**Files:**
- Create: `scripts/tese_cap7/conjuntos/coleta.py`
- Modify: `tests/test_conjuntos_coleta.py`

**Interfaces:**
- Consumes: `coleta_metricas.metricas_run` (Task 7).
- Produces: `coletar() -> pd.DataFrame | list[dict]`
  com uma linha por (conjunto, cfg), mais as colunas do `Conjunto`, os grupos, `z_faixa_mm = zMax − zMin` e
  `rmse_syn_norm = rmse_syn_gt / z_faixa`, `rmse_em_norm`. Grava `saida/conjuntos_metricas.csv` e `saida/faltando.txt`.

- [ ] **Step 1: Testes**: `test_faltando_listados` (um conjunto sem run aparece em `faltando.txt` e não no CSV);
  `test_norm` (`rmse_syn_norm == rmse_syn_gt / 50` para uma cena F).
- [ ] **Step 2–4: falhar → implementar → passar.**
- [ ] **Step 5: Rodar tudo**: `gerar.py --todos -j 12`, `registrar.py --todos`, `rodar.py --todos -j 6`, `coleta.py`.
  Esperado: 36 × 2 runs, `faltando.txt` vazio (ou explicado no relatório). Rodar em background com log em `saida/`.
- [ ] **Step 6: Commit** (sem os CSVs grandes, se passarem de ~1 MB).

### Task 9: Análise (figuras, mapa de calor, tabela de cenas, estatística)

**Files:**
- Create: `scripts/tese_cap7/conjuntos/analise.py`
- Create: `tests/test_conjuntos_analise.py`
- Create: `docs/relatorios/conjuntos_gen/resultados.md`

**Interfaces:**
- Consumes: `saida/conjuntos_metricas.csv`.
- Produces: `estatistica_pareada(hib: np.ndarray, outro: np.ndarray) -> dict` com `{media_dif, ic95_inf, ic95_sup, w, p, n}`
  (IC t de Student da diferença; Wilcoxon `scipy.stats.wilcoxon` bilateral); figuras em `saida/fig_*.pdf` (o estilo do `figuras.py`).

- [ ] **Step 1: Testes** de `estatistica_pareada`: diferenças constantes de 1 com n = 10 → `media_dif == 1`, IC degenerado
  [1, 1], p < 0,01; amostras iguais → `media_dif == 0` e p tratado (scipy levanta exceção com diferenças todas zero:
  devolver p = 1.0).
- [ ] **Step 2–4: falhar → implementar → passar.**
- [ ] **Step 5: Gerar**:
  - uma figura por curva (contraste, gloss, ambiente, focos): `rmse_*_gt` e erro angular × nível, para EM (`rmse_em_gt`
    do run final), EF (`rmse_syn_gt` do `ef_only`) e híbrido (`rmse_syn_gt` do `final`);
  - um mapa de calor 4×4 do `ganho_rmse` na grade;
  - a tabela por tipo de cena, com `rmse_*_gt` e `*_norm`;
  - réplicas F: média ± IC95 de cada técnica e `estatistica_pareada` híbrido × EM e híbrido × EF.
- [ ] **Step 6: Escrever `resultados.md`**: o que cada figura mostra, em 1 a 3 frases cada, os números da estatística
  e os conjuntos que falharam. Commit.
- [ ] **Step 7:** usar superpowers:finishing-a-development-branch. Mensagem do squash proposta:
  `feat: conjuntos sintéticos controlados do cap. 7 (squash de feat/conjuntos-sinteticos)`.
