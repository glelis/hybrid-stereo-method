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
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parents[0]))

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


def _met(rd) -> dict | None:
    return CM.metricas_run(rd) if rd else None


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


def _fmt(m: dict | None) -> list[str]:
    return [f"{m[k]:.4f}" if m else "n/d" for k in METRICAS]


def relatorio(aceita: bool = False) -> str:
    d1 = CM.metricas_run(CM.run_dir("F", "d1", "hibrida_uh1_hw0.3"))
    nv = f"{VERIF}/{dataclasses.replace(BASE, hs=1, kr=7).nome()}"
    mv = _met(run_final(nv))
    t = _tempos()
    L = ["# Etapa 0: verificação contra o d1 e teste de amostragem", ""]
    L += ["Nota: os níveis de foco passaram de 6·12·24 para 9·12·24. O renderizador exige plano de foco "
          "com Z ≥ 0 e, com 6 focos na cena Q, o primeiro plano ficaria em Z = −12.", ""]
    L += ["## 1. Regeneração da base vs. d1 (hs01-kr07, sem uniformGloss)", "",
          "| | " + " | ".join(METRICAS) + " |", "|---|" + "---|" * len(METRICAS),
          "| d1 (F final) | " + " | ".join(_fmt(d1)) + " |",
          "| regenerado | " + " | ".join(_fmt(mv)) + " |"]
    if mv:
        dif = [_rel(mv[k], d1[k]) for k in METRICAS]
        L += ["| dif. relativa | " + " | ".join(f"{100 * x:.2f} %" for x in dif) + " |", ""]
        L += [f"Veredito (tolerância {100 * TOL:.0f} %): " + ("APROVADO." if max(dif) <= TOL else
              "REPROVADO. A textura melon14 reconstruída, a ordem, a quantização e o gAMA foram testados e não explicam a diferença (ver decisão abaixo).")]
    else:
        L += ["", "Run regenerado ausente."]
    if aceita:
        L += ["", "### Decisão (usuário, 2026-12-06)", "",
              "A reprovação foi aceita. O d1 não é reprodutível bit a bit com JSLIBS@9667161: sharp/hAvg e sharp/sNrm são idênticos, "
              "mas sharp/sVal difere em cerca de 2,5 % (correlação 0,9967) e a versão ou o comando originais são desconhecidos. "
              "O novo gerador (JSLIBS@9667161 + patch) passa a ser a referência dos conjuntos sintéticos; o d1 permanece no capítulo "
              "como conjunto externo. Diferenças pequenas na imagem produzem diferenças grandes nas métricas "
              "(normais 0,30° contra 0,75°, rmse_syn ×2,9), e a baseline do pipeline foi confirmada: o d1 original reproduz o F final com 0,00 %."]
    L += ["", "## 2. Amostragem (uniformGloss)", "",
          "| conjunto | " + " | ".join(METRICAS) + " | geração (s) |", "|---|" + "---|" * (len(METRICAS) + 1)]
    ms = {}
    for c in amostragem_etapa0():
        ms[c.nome()] = _met(run_final(c.nome()))
        L.append(f"| hs{c.hs:02d}-kr{c.kr:02d} | " + " | ".join(_fmt(ms[c.nome()])) + f" | {t.get(c.nome(), 'n/d')} |")
    a, b, c3 = (ms[c.nome()] for c in amostragem_etapa0())
    L += [""]
    if a and b and c3:
        d_bc = [_rel(b[k], c3[k]) for k in METRICAS]
        d_ab = [_rel(a[k], c3[k]) for k in METRICAS]
        L += ["Diferença relativa em relação a hs02-kr10:", "",
              "| | " + " | ".join(METRICAS) + " |", "|---|" + "---|" * len(METRICAS),
              "| hs01-kr07 | " + " | ".join(f"{100 * x:.2f} %" for x in d_ab) + " |",
              "| hs02-kr07 | " + " | ".join(f"{100 * x:.2f} %" for x in d_bc) + " |", ""]
        d_ah = [_rel(a[k], b[k]) for k in METRICAS]
        L += ["Diferença relativa hs01-kr07 em relação a hs02-kr07 (efeito do ruído de amostragem):", "",
              "| | " + " | ".join(METRICAS) + " |", "|---|" + "---|" * len(METRICAS),
              "| hs01 vs hs02 (kr07) | " + " | ".join(f"{100 * x:.2f} %" for x in d_ah) + " |", ""]
        pouco = max(d_bc) <= TOL
        rec = "hs02-kr07" if pouco else "hs02-kr10"
        L += ["## 3. Recomendação", "",
              f"hs02-kr07 difere {'pouco' if pouco else 'muito'} de hs02-kr10 (máx. {100 * max(d_bc):.2f} %, "
              f"tolerância {100 * TOL:.0f} %); hs01-kr07 difere até {100 * max(d_ab):.2f} % de hs02-kr10. "
              f"Recomendo **{rec}**. "]
        L += ["", "**Decisão do usuário (2026-12-06): hs02-kr07, 512×384.** HS, KR = 2, 7 já é o valor em catalogo.py; sem mudança de código."]
    return "\n".join(L) + "\n"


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
