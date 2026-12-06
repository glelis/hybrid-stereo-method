"""Análise dos conjuntos sintéticos: curvas por fator, mapa de calor, tabela de cenas e réplicas F.

Lê saida/conjuntos_metricas.csv (coleta.py). Tolera conjuntos ausentes: pula com aviso, de modo
que roda também sobre um CSV parcial. Grava saida/fig_*.pdf e tabelas em saida/*.csv.

Definições (por conjunto):
  EM  = rmse_em_gt do run "final";  EF = rmse_syn_gt do run "ef_only";  híbrido = rmse_syn_gt do "final".
  ganho_rmse (coleta_metricas, hybrid_gain_object) = razão entre os RMSE pós-ajuste afim do EM e do
  híbrido sobre o objeto (> 1: o híbrido melhora o EM). Alturas em unidades do pipeline (PNG 16 bits).
  *_norm = rmse / z_faixa_mm (spec); *_rel = rmse / gt_std (adimensional, acrescentado aqui).
  As curvas usam *_rel: o GT em 16 bits é escalado pela faixa dos focos, então gt_std muda com
  n_focos (7953 / 9579 / 11673 para 9 / 12 / 24) e o RMSE absoluto não é comparável entre níveis.
  Erro angular = ang_media_graus. Vem do estéreo fotométrico (normais), que não depende da
  técnica de profundidade escolhida; o run "final" é o oficial (normais com a configuração
  completa) e o de "ef_only" é plotado tracejado só como verificação.

Uso: python scripts/tese_cap7/conjuntos/analise.py
"""
from __future__ import annotations

import csv
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalogo import (BASE, CENAS, NIVEIS_AMBIENTE, NIVEIS_CONTRASTE, NIVEIS_FOCOS,  # noqa: E402
                      NIVEIS_GLOSS, SEEDS, Conjunto)

SAIDA = Path(__file__).resolve().parent / "saida"
PALETA = {"tinta": "#1a1a1a", "cinza": "#6e6e6e", "azul": "#0072B2", "laranja": "#D55E00",
          "verde": "#009E73", "ambar": "#E69F00"}
TECNICAS = (("EM", "azul", "o"), ("EF", "laranja", "s"), ("Híbrido", "verde", "^"))
FATORES = (("contraste", "contraste", NIVEIS_CONTRASTE),
           ("gloss", "gloss", NIVEIS_GLOSS),
           ("ambiente", "luz ambiente", NIVEIS_AMBIENTE),
           ("n_focos", "número de planos de foco", NIVEIS_FOCOS))

plt.rcParams.update({
    "mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 10, "axes.linewidth": 0.8, "lines.linewidth": 1.4, "savefig.dpi": 300,
    "axes.edgecolor": PALETA["cinza"], "axes.labelcolor": PALETA["tinta"],
    "xtick.color": PALETA["cinza"], "ytick.color": PALETA["cinza"], "text.color": PALETA["tinta"],
})


def estatistica_pareada(hib: np.ndarray, outro: np.ndarray) -> dict:
    """Diferença pareada hib - outro: média, IC95 t de Student, Wilcoxon bilateral.

    Diferenças todas nulas: o scipy levanta exceção no Wilcoxon; devolve w = 0 e p = 1.
    """
    d = np.asarray(hib, float) - np.asarray(outro, float)
    n = int(d.size)
    media = float(d.mean())
    ep = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    meia = float(stats.t.ppf(0.975, n - 1)) * ep if n > 1 else float("nan")
    if np.all(d == 0):
        w, p = 0.0, 1.0
    else:
        r = stats.wilcoxon(d, alternative="two-sided")
        w, p = float(r.statistic), float(r.pvalue)
    return {"media_dif": media, "ic95_inf": media - meia, "ic95_sup": media + meia,
            "w": w, "p": p, "n": n}


def carregar(csv_path: Path) -> dict[str, dict[str, dict]]:
    """{nome do conjunto: {cfg: linha}} com os campos numéricos convertidos para float."""
    dados: dict[str, dict[str, dict]] = {}
    with open(csv_path, newline="") as fh:
        for l in csv.DictReader(fh):
            for k, v in l.items():
                if k in ("conjunto", "cfg", "cena", "grupos"):
                    continue
                try:
                    l[k] = float(v) if v not in ("", None) else float("nan")
                except ValueError:
                    pass
            dados.setdefault(l["conjunto"], {})[l["cfg"]] = l
    return dados


_AVISADOS: set[str] = set()


def valores(dados: dict, c: Conjunto) -> dict | None:
    """Métricas do conjunto c, ou None (com aviso) se faltar algum run."""
    d = dados.get(c.nome())
    if not d or "final" not in d or "ef_only" not in d:
        if c.nome() not in _AVISADOS:  # o mesmo conjunto aparece em vários grupos: avisa uma vez
            _AVISADOS.add(c.nome())
            warnings.warn(f"conjunto ausente/incompleto, pulado: {c.nome()}")
        return None
    f, e = d["final"], d["ef_only"]
    zf = f["z_faixa_mm"]
    return {"EM": f["rmse_em_gt"], "EF": e["rmse_syn_gt"], "Híbrido": f["rmse_syn_gt"],
            "ang": f["ang_media_graus"], "ang_ef": e["ang_media_graus"],
            "ganho": f["ganho_rmse"], "zf": zf, "gt_std": f["gt_std"],
            "EM_rel": f["rmse_em_gt"] / f["gt_std"], "EF_rel": e["rmse_syn_gt"] / f["gt_std"],
            "Híbrido_rel": f["rmse_syn_gt"] / f["gt_std"],
            "EM_norm": f["rmse_em_gt"] / zf, "EF_norm": e["rmse_syn_gt"] / zf,
            "Híbrido_norm": f["rmse_syn_gt"] / zf}


def salvar(fig, nome: str, saida: Path) -> Path:
    saida.mkdir(parents=True, exist_ok=True)
    p = saida / f"{nome}.pdf"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def fig_curva(dados: dict, atributo: str, rotulo: str, niveis, saida: Path) -> Path | None:
    xs, vs = [], []
    for n in niveis:
        v = valores(dados, replace(BASE, **{atributo: n}))
        if v:
            xs.append(n)
            vs.append(v)
    if not xs:
        return None
    # n_focos muda o gt_std (confunde o RMSE/gt_std): ali o painel da esquerda é o RMSE absoluto
    # e o relativo vira um painel extra
    ab = atributo == "n_focos"
    fig, axs = plt.subplots(1, 3 if ab else 2, figsize=(13 if ab else 9, 3.6), layout="constrained")
    a1, a2 = axs[0], axs[-1]
    for nome, cor, mk in TECNICAS:
        a1.plot(xs, [v[nome] if ab else v[nome + "_rel"] for v in vs], marker=mk, color=PALETA[cor], label=nome)
    a1.set_xlabel(rotulo)
    a1.set_ylabel("RMSE de altura (unidades do pipeline)" if ab else "RMSE de altura / desvio padrão do GT")
    a1.legend(frameon=False)
    if ab:
        for nome, cor, mk in TECNICAS:
            axs[1].plot(xs, [v[nome + "_rel"] for v in vs], marker=mk, color=PALETA[cor], label=nome)
        axs[1].set_xlabel(rotulo)
        axs[1].set_ylabel("RMSE de altura / desvio padrão do GT")
    a2.plot(xs, [v["ang"] for v in vs], marker="o", color=PALETA["tinta"], label="run final")
    a2.plot(xs, [v["ang_ef"] for v in vs], ls="--", color=PALETA["cinza"], label="run EF")
    a2.set_xlabel(rotulo)
    a2.set_ylabel("erro angular médio (°)")
    a2.legend(frameon=False)
    if len(xs) <= 4:
        for a in axs:
            a.set_xticks(xs)
    return salvar(fig, f"fig_curva_{atributo}", saida)


def fig_mapa_calor(dados: dict, saida: Path) -> Path | None:
    m = np.full((len(NIVEIS_CONTRASTE), len(NIVEIS_GLOSS)), np.nan)
    for i, c in enumerate(NIVEIS_CONTRASTE):
        for j, g in enumerate(NIVEIS_GLOSS):
            v = valores(dados, replace(BASE, contraste=c, gloss=g))
            if v:
                m[i, j] = v["ganho"]
    if np.all(np.isnan(m)):
        return None
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    im = ax.imshow(m, origin="lower", cmap="viridis")
    ax.set_xticks(range(len(NIVEIS_GLOSS)), [f"{g:g}" for g in NIVEIS_GLOSS])
    ax.set_yticks(range(len(NIVEIS_CONTRASTE)), [f"{c:g}" for c in NIVEIS_CONTRASTE])
    ax.set_xlabel("gloss")
    ax.set_ylabel("contraste")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if not np.isnan(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="black" if im.norm(m[i, j]) > 0.6 else "white")
    fig.colorbar(im, ax=ax, label="ganho de RMSE (híbrido sobre EM)")
    return salvar(fig, "fig_mapa_calor_ganho", saida)


def tabela_cenas(dados: dict, saida: Path) -> list[dict]:
    linhas = []
    for cena in CENAS:
        v = valores(dados, replace(BASE, cena=cena))
        if v:
            linhas.append({"cena": cena, **{k: v[k] for k in
                           ("EM", "EF", "Híbrido", "EM_norm", "EF_norm", "Híbrido_norm", "EM_rel", "EF_rel", "Híbrido_rel", "gt_std", "ang", "ganho")}})
    saida.mkdir(parents=True, exist_ok=True)
    if linhas:
        with open(saida / "tabela_cenas.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
            w.writeheader()
            w.writerows(linhas)
    return linhas


def replicas_f(dados: dict, saida: Path) -> list[dict]:
    vs = [v for s in SEEDS if (v := valores(dados, replace(BASE, cena="F", seed=s)))]
    if not vs:
        return []
    arr = {t: np.array([v[t] for v in vs]) for t, _, _ in TECNICAS}
    linhas = []
    for t, a in arr.items():
        n = a.size
        meia = float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        linhas.append({"linha": t, "n": n, "media": float(a.mean()), "ic95_meia": meia})
    for outro in ("EM", "EF"):
        e = estatistica_pareada(arr["Híbrido"], arr[outro]) if len(vs) > 1 else None
        if e:
            linhas.append({"linha": f"Híbrido - {outro}", **e})
    chaves = list(dict.fromkeys(k for l in linhas for k in l))
    saida.mkdir(parents=True, exist_ok=True)
    with open(saida / "replicas_F.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=chaves)
        w.writeheader()
        w.writerows(linhas)
    return linhas


def analisar(csv_path: Path | None = None, saida: Path = SAIDA) -> dict:
    _AVISADOS.clear()
    csv_path = Path(csv_path) if csv_path else saida / "conjuntos_metricas.csv"
    dados = carregar(csv_path)
    figs = [fig_curva(dados, a, r, n, saida) for a, r, n in FATORES]
    figs.append(fig_mapa_calor(dados, saida))
    return {"figuras": [f for f in figs if f], "cenas": tabela_cenas(dados, saida),
            "replicas": replicas_f(dados, saida)}


def main() -> None:
    r = analisar()
    for f in r["figuras"]:
        print("salvo:", f)
    for l in r["replicas"]:
        print(l)


if __name__ == "__main__":
    main()
