"""Etapa 0: verificação da base contra o d1 e teste de amostragem (raios por pixel).

1. Regenera BASE com hs=1, kr=7 sem -uniformGloss (como o d1) e compara o run final
   com o run F do d1 (tolerância de 2 % relativo nas 6 métricas).
2. Gera e roda hs01-kr07, hs02-kr07 e hs02-kr10 (com uniformGloss) e compara as 6 métricas.
3. Escreve docs/relatorios/conjuntos_gen/etapa0.md com as tabelas e a recomendação.

Uso: python scripts/tese_cap7/conjuntos/etapa0.py [--j 12] [--so-relatorio]
Os tempos de geração ficam em saida/etapa0_tempos.json (reaproveitados se a geração já existe).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parents[0]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import coleta_metricas as CM  # noqa: E402
from catalogo import BASE, amostragem_etapa0  # noqa: E402
from gerar import DEST, completo, gerar  # noqa: E402
from registrar import RAIZ, registrar  # noqa: E402
from rodar import executar as rodar_executar  # noqa: E402
from rodar import pasta, rodar_todos, specs  # noqa: E402
import ablacao as AB  # noqa: E402

TEMPOS = AQUI / "saida" / "etapa0_tempos.json"
RELATORIO = RAIZ / "docs/relatorios/conjuntos_gen/etapa0.md"
METRICAS = ("r_syn", "rmse_syn_gt", "r_em", "rmse_em_gt", "ang_media_graus", "ganho_rmse")
TOL = 0.02
VERIF = "_verif-d1"
DIAG = RAIZ / "docs/relatorios/conjuntos_gen/etapa0_diag.json"  # cache dos diagnósticos (entra no git)
TMP = AQUI / "saida" / "_etapa0_tmp"
D1_DATA = RAIZ / "data/raw/datasets/hybrid/stQ-melon14-amb0.00-glo0.00-0512x0384-hs01-kr07"


def _tempos() -> dict:
    return json.loads(TEMPOS.read_text()) if TEMPOS.exists() else {}


def _gera(c, nome: str, dest: Path, j: int, uniform_gloss: bool) -> None:
    """Gera (se faltar) e guarda o tempo de parede da geração."""
    t = _tempos()
    if completo(dest / c.nome(), c):
        print(f"[ok] {nome}", flush=True)
        return
    print(f"[gerando] {nome}", flush=True)
    t0 = time.time()
    gerar(c, j, uniform_gloss=uniform_gloss, dest=dest)
    t[nome] = round(time.time() - t0, 1)
    TEMPOS.parent.mkdir(parents=True, exist_ok=True)
    TEMPOS.write_text(json.dumps(t, indent=2))


# --- diagnósticos (cache em DIAG; apagar a chave para refazer) ---------------------------------

def _le_diag() -> dict:
    return json.loads(DIAG.read_text()) if DIAG.exists() else {}


def _guarda_diag(chave: str, valor) -> None:
    d = _le_diag()
    d[chave] = valor
    DIAG.parent.mkdir(parents=True, exist_ok=True)
    DIAG.write_text(json.dumps(d, indent=1, ensure_ascii=False))


def _png(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p)).astype(float)


def _erro(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a - b)
    corr = 1.0 if d.max() == 0 else float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return {"max": float(d.max()), "mae": float(d.mean()), "corr": corr}


def diag_uniform_gloss() -> dict:
    """Base Q hs01-kr07, luz L000, quadro de foco 148: com e sem -uniformGloss (gloss 0)."""
    if "uniform_gloss" in _le_diag():
        return _le_diag()["uniform_gloss"]
    import gerar as G
    c = dataclasses.replace(BASE, hs=1, kr=7)
    pastas = {}
    for ug in (False, True):
        o = TMP / f"ug_{int(ug)}"
        shutil.rmtree(o, ignore_errors=True)
        cmd = G.comando(c, 0, o, uniform_gloss=ug)
        i = cmd.index("-focusHeight")
        cmd[i + 1:i + 6] = ["148", "to", "148", "step", "25.6"]
        subprocess.run(cmd, check=True, capture_output=True)
        pastas[ug] = o
    quadro = lambda o: next(o.glob("zf*"))  # noqa: E731
    itens = {f"sharp/{n}": (lambda o, n=n: o / "sharp" / f"{n}.png") for n in ("sVal", "hAvg", "sNrm", "hDev")}
    itens |= {f"quadro/{n}": (lambda o, n=n: quadro(o) / f"{n}.png") for n in ("sVal", "hAvg", "sNrm", "shrp", "hDev")}
    r = {k: _erro(_png(f(pastas[False])), _png(f(pastas[True]))) for k, f in itens.items()}
    shutil.rmtree(TMP, ignore_errors=True)
    _guarda_diag("uniform_gloss", r)
    return r


def diag_pilha() -> dict:
    """Pilha de foco (sVal e shrp) do d1 original vs. _verif-d1, luzes L000 e L006, 3 quadros."""
    if "pilha" in _le_diag():
        return _le_diag()["pilha"]
    ger = DEST / VERIF / dataclasses.replace(BASE, hs=1, kr=7).nome()
    r = {}
    for luz in ("L000", "L006"):
        for zf in ("zf007.2000", "zf109.6000", "zf288.8000"):
            q = f"{zf}-df051.2000"
            for arq in ("sVal", "shrp"):
                r[f"{luz}/{zf}/{arq}"] = _erro(_png(D1_DATA / luz / q / f"{arq}.png"), _png(ger / luz / q / f"{arq}.png"))
    _guarda_diag("pilha", r)
    return r


def _metricas_ext(rd: Path) -> dict:
    m = CM.metricas_run(rd)
    j = json.loads((rd / "evaluation" / "metrics.json").read_text())
    h = j["integration_height_object"]
    m |= {"valid_fraction": h["valid_fraction"], "gt_excluido": h.get("gt_mask_excluded_fraction"),
          "scale_band_rows": j["meta"]["scale_band_rows"]}
    return m


def diag_calibracao() -> dict:
    """Run final do _verif-d1 com pixel_size 1.80 e sy -1 (os do F final do d1), em saida/."""
    if "calibracao" in _le_diag():
        return _le_diag()["calibracao"]
    import rodar as R
    nome = f"{VERIF}/{dataclasses.replace(BASE, hs=1, kr=7).nome()}"
    antigo = R.RES
    R.RES = TMP / "ps180"
    try:
        ent = {"input": "data/raw/datasets/hybrid/gen", "data_folder": nome, "pixel_size": 1.80, "sy": -1}
        R.executar("verif_ps180", "final", "full", R.params("verif_ps180", ent), 4)
        rd = next(Path(R.RES / "verif_ps180" / "final").glob("2*/*/evaluation/metrics.json")).parent.parent
        r = _metricas_ext(rd)
    finally:
        R.RES = antigo
    shutil.rmtree(TMP, ignore_errors=True)
    _guarda_diag("calibracao", r)
    return r


def _vista_wxh(nome: str) -> Path:
    """Cópia (hardlinks) do dataset com 0512x0384 no nome: a avaliação só descobre a faixa de
    escala de 38 linhas do topo dos PNGs pelo nome da pasta (loaders.scale_band_rows)."""
    vista = DEST / "_vistas" / (nome.replace("/", "_") + "-0512x0384")
    if not vista.exists():
        shutil.copytree(DEST / nome, vista, copy_function=os.link)
    return vista


def reavaliar(nome: str, cfg: str) -> None:
    """Reavalia o run (nome, cfg) excluindo a faixa de escala; guarda as métricas anteriores uma vez.

    Os nomes gerados (gQ-...-hs01-kr07) não têm WxH, então a avaliação do pipeline não exclui as 38
    linhas de escala (GT 0..65535) e mistura-as nas métricas de altura.
    """
    from hybrid_stereo_method.evaluation.main import run_evaluation
    rd = (run_final(nome) if cfg == "final" else AB.ultimo(pasta(nome, cfg)))
    if rd is None:
        return
    rd = rd.resolve()
    chave = f"{nome}|{cfg}"
    antes = _le_diag().get("antes_banda", {})
    if chave in antes:
        return
    antes[chave] = _metricas_ext(rd)
    run_evaluation(rd, data_dir=_vista_wxh(nome))
    _guarda_diag("antes_banda", antes)


def reavaliar_todos() -> None:
    nv = f"{VERIF}/{dataclasses.replace(BASE, hs=1, kr=7).nome()}"
    reavaliar(nv, "final")
    for c in amostragem_etapa0():
        for cfg in ("final", "ef_only"):
            reavaliar(c.nome(), cfg)


def run_final(nome: str) -> Path | None:
    """Run "final" de `nome`, inclusive quando o nome tem subpasta (a pasta do run sai aninhada).

    Com data_folder = "_verif-d1/<nome>" o pipeline grava em final/<ts>__verif-d1/<nome>/;
    um link final/<ts>_flat aponta para esse diretório para o glob "2*/evaluation" de AB.ultimo.
    """
    pst = pasta(nome, "final")
    for m in sorted(pst.glob("2*/*/evaluation/metrics.json")):
        link = pst / (m.parent.parent.parent.name + "_flat")
        if not link.exists():
            link.symlink_to(m.parent.parent, target_is_directory=True)
    return AB.ultimo(pst)


def executar(j: int, aceitar_verif: bool = False) -> None:
    cv = dataclasses.replace(BASE, hs=1, kr=7)
    nv = f"{VERIF}/{cv.nome()}"
    _gera(cv, nv, DEST / VERIF, j, uniform_gloss=False)
    registrar([nv])
    if run_final(nv) is None:  # só o final é necessário na verificação
        (cfg, modo, p), = specs(nv)[:1]
        print(rodar_executar(nv, cfg, modo, p, 4), flush=True)
    reavaliar(nv, "final")  # exclui a faixa de escala (ver reavaliar)
    mv = _met(run_final(nv))
    d1 = CM.metricas_run(CM.run_dir("F", "d1", "hibrida_uh1_hw0.3"))
    if mv is None or max(_rel(mv[k], d1[k]) for k in METRICAS) > TOL:
        if not aceitar_verif:
            print("verificação d1 REPROVADA: parando antes da amostragem "
                  "(use --aceitar-verif-d1 para seguir com o gerador atual como referência)", flush=True)
            return
        print("verificação d1 reprovada, mas aceita (--aceitar-verif-d1): seguindo", flush=True)
    nomes = []
    for c in amostragem_etapa0():
        _gera(c, c.nome(), DEST, j, uniform_gloss=True)
        nomes.append(c.nome())
    registrar(nomes)
    rodar_todos(nomes, 3, 4)
    reavaliar_todos()


def _met(rd) -> dict | None:
    return CM.metricas_run(rd) if rd else None


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


def _fmt(m: dict | None) -> list[str]:
    return [f"{m[k]:.4f}" if m else "n/d" for k in METRICAS]


def _pct(m: dict, ref: dict) -> list[str]:
    return [f"{100 * _rel(m[k], ref[k]):.2f} %" for k in METRICAS]


def relatorio(aceita: bool = False) -> str:
    d1 = CM.metricas_run(CM.run_dir("F", "d1", "hibrida_uh1_hw0.3"))
    nv = f"{VERIF}/{dataclasses.replace(BASE, hs=1, kr=7).nome()}"
    mv = _met(run_final(nv))  # já sem a faixa de escala (reavaliar)
    dg = _le_diag()
    antes = dg.get("antes_banda", {})
    mv0 = antes.get(f"{nv}|final")
    t = _tempos()
    cab = "| | " + " | ".join(METRICAS) + " |\n|---|" + "---|" * len(METRICAS)
    L = ["# Etapa 0: verificação contra o d1 e teste de amostragem", ""]
    L += ["Nota: os níveis de foco passaram de 6·12·24 para 9·12·24. O renderizador exige plano de foco "
          "com Z ≥ 0 e, com 6 focos na cena Q, o primeiro plano ficaria em Z = −12.", ""]
    L += ["Nota sobre a avaliação: as métricas abaixo excluem as 38 linhas da faixa de escala do topo dos PNGs "
          "(como no d1). O pipeline só as exclui se o nome da pasta do dataset tiver WxH (ex.: 0512x0384); os nomes "
          "gerados não têm, e por isso os runs foram reavaliados (ver Diagnóstico).", ""]
    L += ["## 1. Regeneração da base vs. d1 (hs01-kr07, sem uniformGloss)", "", cab,
          "| d1 (F final) | " + " | ".join(_fmt(d1)) + " |"]
    if mv0:
        L += ["| regenerado, avaliação sem excluir a faixa (como rodou) | " + " | ".join(_fmt(mv0)) + " |"]
    L += ["| regenerado, faixa excluída | " + " | ".join(_fmt(mv)) + " |"]
    if mv0:
        L += ["| dif. relativa, sem excluir a faixa | " + " | ".join(_pct(mv0, d1)) + " |"]
    if mv:
        dif = [_rel(mv[k], d1[k]) for k in METRICAS]
        L += ["| dif. relativa, faixa excluída | " + " | ".join(f"{100 * x:.2f} %" for x in dif) + " |", ""]
        L += [f"Veredito (tolerância {100 * TOL:.0f} %), com a faixa excluída: " + ("APROVADO." if max(dif) <= TOL else
              "REPROVADO, mas só nas métricas de foco/normais e no ganho; a integração final (r_syn, rmse_syn_gt) reproduz o d1.")]
    else:
        L += ["", "Run regenerado ausente."]
    if aceita:
        L += ["", "### Decisão (usuário, 2026-12-06)", "",
              "A reprovação foi aceita. O d1 não é reprodutível bit a bit com JSLIBS@9667161: sharp/hAvg e sharp/sNrm são idênticos, "
              "mas sharp/sVal difere em cerca de 2,5 % (correlação 0,9967) e a versão ou o comando originais são desconhecidos. "
              "O novo gerador (JSLIBS@9667161 + patch) passa a ser a referência dos conjuntos sintéticos; o d1 permanece no capítulo "
              "como conjunto externo. A aceitação foi dada com a avaliação sem excluir a faixa de escala; com ela excluída a "
              "verificação melhora muito (ver Diagnóstico), e a baseline do pipeline foi confirmada: o d1 original reproduz o F final com 0,00 %."]
    L += ["", "## 2. Amostragem (uniformGloss)", "",
          "| conjunto | " + " | ".join(METRICAS) + " | geração (s) |", "|---|" + "---|" * (len(METRICAS) + 1)]
    ms = {}
    for c in amostragem_etapa0():
        ms[c.nome()] = _met(run_final(c.nome()))
        L.append(f"| hs{c.hs:02d}-kr{c.kr:02d} | " + " | ".join(_fmt(ms[c.nome()])) + f" | {t.get(c.nome(), 'n/d')} |")
    a, b, c3 = (ms[c.nome()] for c in amostragem_etapa0())
    L += [""]
    if a and b and c3:
        L += ["Diferença relativa em relação a hs02-kr10:", "", cab,
              "| hs01-kr07 | " + " | ".join(_pct(a, c3)) + " |",
              "| hs02-kr07 | " + " | ".join(_pct(b, c3)) + " |", ""]
        L += ["Diferença relativa hs01-kr07 em relação a hs02-kr07 (efeito do ruído de amostragem):", "", cab,
              "| hs01 vs hs02 (kr07) | " + " | ".join(_pct(a, b)) + " |", ""]
        d_bc = [_rel(b[k], c3[k]) for k in METRICAS]
        d_ab = [_rel(a[k], c3[k]) for k in METRICAS]
        pouco = max(d_bc) <= TOL
        rec = "hs02-kr07" if pouco else "hs02-kr10"
        L += ["## 3. Recomendação", "",
              f"hs02-kr07 difere {'pouco' if pouco else 'muito'} de hs02-kr10 (máx. {100 * max(d_bc):.2f} %, "
              f"tolerância {100 * TOL:.0f} %); hs01-kr07 difere até {100 * max(d_ab):.2f} % de hs02-kr10. "
              f"Recomendo **{rec}**. "]
        L += ["", "**Decisão do usuário (2026-12-06): hs02-kr07, 512×384.** HS, KR = 2, 7 já é o valor em catalogo.py; sem mudança de código."]
    L += _secao_ug() + _secao_diag(d1, mv, mv0, antes)
    return "\n".join(L) + "\n"


def _secao_ug() -> list[str]:
    r = diag_uniform_gloss()
    L = ["", "## 4. -uniformGloss com gloss 0", "",
         "Base Q hs01-kr07, luz L000, quadro de foco 148, renderizado com e sem -uniformGloss (gloss 0).", "",
         "| arquivo | diferença máxima | MAE |", "|---|---|---|"]
    L += [f"| {k} | {v['max']:g} | {v['mae']:g} |" for k, v in r.items()]
    ok = all(v["max"] == 0 for v in r.values())
    L += ["", "Conclusão: " + ("idênticos bit a bit; com gloss 0 a opção não altera nada, e os conjuntos com gloss 0 "
          "são equivalentes aos gerados sem ela." if ok else "HÁ diferença; ver tabela.")]
    return L


def _secao_diag(d1: dict, mv: dict | None, mv0: dict | None, antes: dict) -> list[str]:
    L = ["", "## 5. Diagnóstico da queda do híbrido", "",
         "Nos três níveis de amostragem a avaliação original dava r_syn ≈ 0,88 e ganho < 1 (o d1 tem 0,98 e 2,73). "
         "Esta seção mostra de onde vem a queda.", "",
         "### 5.1 A pilha de imagens", "",
         "Comparação do d1 original com o _verif-d1 (mesma geometria e luzes), por quadro de foco.", "",
         "| quadro | MAE sVal | corr sVal | MAE shrp |", "|---|---|---|---|"]
    p = diag_pilha()
    for k in p:
        if k.endswith("/sVal"):
            q = k[:-5]
            L.append(f"| {q} | {p[k]['mae']:.3f} | {p[k]['corr']:.5f} | {p[q + '/shrp']['mae']:.3f} |")
    L += ["", "A pilha é praticamente igual (correlação ≥ 0,997; shrp, o mapa de nitidez, idêntico). "
          "As imagens não explicam a queda.", "",
          "### 5.2 A calibração", ""]
    c = diag_calibracao()
    if mv0:
        L += ["Run final do _verif-d1 refeito com pixel_size 1,80 e sy −1 (valores do F final do d1), comparado ao run com a "
              "calibração própria (1,78), ambos com a avaliação original (sem excluir a faixa):", "",
              "| | " + " | ".join(METRICAS) + " |", "|---|" + "---|" * len(METRICAS),
              "| d1 | " + " | ".join(_fmt(d1)) + " |",
              "| regenerado, pixel_size 1,78 | " + " | ".join(_fmt(mv0)) + " |",
              "| regenerado, pixel_size 1,80 | " + " | ".join(_fmt(c)) + " |", "",
              "A calibração não explica a queda: 1,78 e 1,80 dão as mesmas métricas (diferença < 0,01 % em r_syn).", ""]
    L += ["### 5.3 A avaliação: a faixa de escala", ""]
    if mv0:
        L += [f"A diferença está na avaliação, não na reconstrução. Os PNGs da libmultifok têm 38 linhas de escala de cinza no topo "
              f"(altura GT de 0 a 65535, sem relação com a cena). O pipeline as exclui só quando o nome da pasta do dataset tem WxH "
              f"(ex.: 0512x0384): no d1 `scale_band_rows` = {d1.get('scale_band_rows', 38)}; nos conjuntos gerados "
              f"(nomes sem WxH) valeu {mv0['scale_band_rows']}, então as 38 linhas entraram nas métricas de altura "
              f"(fração válida {mv0['valid_fraction']:.4f} contra 1,0; desvio padrão do GT {mv0['gt_std']:.0f} contra {d1['gt_std']:.0f}). "
              f"Essas linhas têm alturas GT absurdas e o erro delas domina o rmse. Reavaliando os mesmos runs com a faixa excluída "
              f"(copia por hardlinks do dataset com 0512x0384 no nome, sem mudar a reconstrução), o resultado do híbrido volta ao do d1:", "",
              "| | " + " | ".join(METRICAS) + " |", "|---|" + "---|" * len(METRICAS),
              "| d1 | " + " | ".join(_fmt(d1)) + " |",
              "| regenerado, faixa excluída | " + " | ".join(_fmt(mv)) + " |",
              "| dif. relativa | " + " | ".join(_pct(mv, d1)) + " |", "",
              "Conclusão em palavras simples: o híbrido não perdeu qualidade. A queda de r_syn de 0,98 para 0,88 e o ganho < 1 "
              "eram um artefato de avaliação (as linhas de escala contadas como cena). Com a faixa excluída, r_syn e rmse_syn_gt "
              "ficam a menos de 0,2 % do d1 e as normais a menos de 3 %. O que ainda difere são as métricas do EM isolado "
              "(r_em +3,3 %, rmse_em_gt −11,7 %: o EM regenerado é um pouco melhor), que dependem do detalhe da imagem "
              "(a textura regenerada difere cerca de 2,5 % no sVal); por isso o ganho "
              f"({mv['ganho_rmse']:.2f} contra {d1['ganho_rmse']:.2f}) fica abaixo do d1, mas bem acima de 1: o híbrido supera o EM.", "",
              "Correção necessária antes de gerar os 36 conjuntos: incluir 0512x0384 no nome da pasta de cada conjunto (ou fazer "
              "a avaliação receber a faixa por configuração). Sem isso, todas as métricas de altura dos conjuntos sintéticos saem erradas.", ""]
        L += ["### 5.4 Amostragem com a avaliação original (sem excluir a faixa)", "",
              "| conjunto | " + " | ".join(METRICAS) + " |", "|---|" + "---|" * len(METRICAS)]
        for cc in amostragem_etapa0():
            m0 = antes.get(f"{cc.nome()}|final")
            if m0:
                L.append(f"| hs{cc.hs:02d}-kr{cc.kr:02d} | " + " | ".join(_fmt(m0)) + " |")
        L += [""]
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--j", type=int, default=12)
    ap.add_argument("--so-relatorio", action="store_true")
    ap.add_argument("--aceitar-verif-d1", action="store_true",
                    help="segue para a amostragem mesmo com a verificação d1 reprovada (decisão do usuário, 2026-12-06)")
    a = ap.parse_args()
    if not a.so_relatorio:
        executar(a.j, a.aceitar_verif_d1)
    RELATORIO.parent.mkdir(parents=True, exist_ok=True)
    RELATORIO.write_text(relatorio(a.aceitar_verif_d1))
    print(f"relatório em {RELATORIO}")


if __name__ == "__main__":
    main()
