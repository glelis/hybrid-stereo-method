"""Geração de um conjunto sintético com o libmultifok (12 luzes × N focos).

Layout de saída (igual ao dos conjuntos hybrid de Stolfi):
    dest/<nome>/L000..L011/{zf*-df*/, sharp/}, lights.npy, conjunto.json

Uso:
    python scripts/tese_cap7/conjuntos/gerar.py [--grupo G | --todos | --etapa0] [-j 12]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from catalogo import ALTURA, LARGURA, Conjunto, amostragem_etapa0, catalogo, unicos  # noqa: E402
from texturas import arquivo_textura  # noqa: E402

RAIZ = Path(__file__).resolve().parents[3]
BIN = RAIZ / "data/tools/libmultifok/test_mfok_scene_make_frame"
DEST = RAIZ / "data/raw/datasets/hybrid/gen"
LUZES = RAIZ / "data/raw/datasets/hybrid/stQ-melon14-amb0.00-glo0.00-0512x0384-hs01-kr07/lights.npy"
JSLIBS_COMMIT = "9667161f06fe68196a47342a2a0d786c15074caa"
N_LUZES = 12


def comando(c: Conjunto, luz: int, pasta: Path, uniform_gloss: bool = True,
            tamanho: tuple[int, int] = (512, 384)) -> list[str]:
    """Linha de comando do renderizador para a luz `luz`, gravando em `pasta`."""
    w, h = tamanho
    z0, z1 = c.z_faixa()
    zf0, zf1, passo, df = c.focos()
    lx, ly, lz = np.load(LUZES)[luz]
    cmd = [
        str(BIN), "-imageSize", str(w), str(h), "-sceneType", c.cena,
        "-sceneSize", "0", str(w), "0", str(h), f"{z0:g}", f"{z1:g}",
        "-pixSampling", str(c.hs), "-dirSampling", str(c.kr),
        "-focusHeight", f"{zf0:.4f}", "to", f"{zf1:.4f}", "step", f"{passo:.4f}",
        "-dephOfFocus", f"{df:g}",
        "-patternFile", str(arquivo_textura(c.contraste)),
        "-lightDir", f"{lx:+8.5f}", f"{ly:+8.5f}", f"{lz:+8.5f}",
        "-ambient", f"{c.ambiente:.2f}", "-gloss", f"{c.gloss:.2f}",
        "-stackFolder", str(pasta),
    ]
    if uniform_gloss:
        cmd.append("-uniformGloss")
    if c.seed is not None:
        cmd += ["-seed", str(c.seed)]
    return cmd


def _nao_vazio(f: Path) -> bool:
    return f.is_file() and f.stat().st_size > 0


def _luz_ok(pasta_luz: Path, n_focos: int) -> bool:
    """Pasta de luz completa: n_focos quadros com sVal.png e sharp/{hAvg,sNrm,sVal}.png não vazios."""
    quadros = [d for d in pasta_luz.glob("zf*") if d.is_dir()]
    return (len(quadros) == n_focos
            and all(_nao_vazio(d / "sVal.png") for d in quadros)
            and all(_nao_vazio(pasta_luz / "sharp" / f"{n}.png") for n in ("hAvg", "sNrm", "sVal")))


def completo(pasta: Path, c: Conjunto) -> bool:
    """Todas as luzes com exatamente n_focos quadros, sharp/ e lights.npy."""
    pasta = Path(pasta)
    return (pasta / "lights.npy").exists() and all(
        _luz_ok(pasta / f"L{j:03d}", c.n_focos) for j in range(N_LUZES))


def renderiza_luz(c: Conjunto, luz: int, pasta_luz: Path, uniform_gloss: bool,
                  tamanho: tuple[int, int]) -> int:
    """Renderiza em `L###.tmp` e só renomeia para `L###` quando completo.

    Assim a existência de `L###` já indica luz completa, mesmo após SIGKILL/OOM.
    """
    tmp = pasta_luz.with_name(pasta_luz.name + ".tmp")
    for velho in (tmp, pasta_luz):
        if velho.exists():
            shutil.rmtree(velho)
    r = subprocess.run(comando(c, luz, tmp, uniform_gloss, tamanho),
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{c.nome()} L{luz:03d}: {r.stderr[-500:]}")
    if not _luz_ok(tmp, c.n_focos):
        raise RuntimeError(f"{c.nome()} L{luz:03d}: saída incompleta ou número de quadros diferente de {c.n_focos}")
    os.rename(tmp, pasta_luz)
    return luz


def gerar(c: Conjunto, j: int = 12, uniform_gloss: bool = True, dest: Path = DEST,
          tamanho: tuple[int, int] = (512, 384)) -> Path:
    """Gera (ou completa) o conjunto em dest/<nome>; só refaz as luzes incompletas."""
    if tuple(tamanho) != (LARGURA, ALTURA):
        warnings.warn(f"{c.nome()}: o nome declara {LARGURA}x{ALTURA} mas a renderização é {tamanho[0]}x{tamanho[1]} "
                      "(só para testes)", stacklevel=2)
    pasta = Path(dest) / c.nome()
    pasta.mkdir(parents=True, exist_ok=True)
    arquivo_textura(c.contraste)  # uma vez, antes do pool: os workers só leem o PNG
    pendentes = [k for k in range(N_LUZES) if not _luz_ok(pasta / f"L{k:03d}", c.n_focos)]
    args = [(c, k, pasta / f"L{k:03d}", uniform_gloss, tamanho) for k in pendentes]
    if j <= 1 or len(args) <= 1:
        for a in args:
            renderiza_luz(*a)
    else:
        with ProcessPoolExecutor(j) as ex:
            for f in [ex.submit(renderiza_luz, *a) for a in args]:
                f.result()
    shutil.copy(LUZES, pasta / "lights.npy")
    meta = asdict(c) | {"nome": c.nome(), "jslibs_commit": JSLIBS_COMMIT,
                        "uniform_gloss": uniform_gloss, "tamanho": list(tamanho)}
    (pasta / "conjunto.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return pasta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--grupo")
    g.add_argument("--todos", action="store_true")
    g.add_argument("--etapa0", action="store_true")
    ap.add_argument("-j", type=int, default=12)
    a = ap.parse_args()
    if a.etapa0:
        lote = amostragem_etapa0()
    elif a.todos:
        lote = unicos()
    else:
        lote = list(dict.fromkeys(c for g_, c in catalogo() if g_ == a.grupo))
    for c in lote:
        if completo(DEST / c.nome(), c):
            print(f"[ok] {c.nome()}")
            continue
        print(f"[gerando] {c.nome()}", flush=True)
        gerar(c, a.j)


if __name__ == "__main__":
    main()
