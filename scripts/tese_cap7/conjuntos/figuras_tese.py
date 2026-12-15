"""Figuras e tabelas dos conjuntos controlados para o cap. 7 da tese.

Só lê o que já existe: saida/conjuntos_metricas.csv (coleta.py) e as saídas dos runs em
data/results/conjuntos_gen/<nome>/{final,ef_only}/. Não roda o método.

Medida de altura: NRMSE = RMSE com ajuste afim / desvio padrão do GT no objeto, a mesma
do cap. 7 (o RMSE absoluto, em unidades do PNG de 16 bits, não é comparável entre cenas nem
entre números de planos, porque o GT é escalado pela faixa dos planos de foco).

Saídas (em saida/tese/):
  tabela_tese.csv        uma linha por conjunto: fatores, NRMSE de EM, EF sem âncoras e EM+EF,
                         ganho (EM / EM+EF), razão EM+EF / EF, r, erro angular, seleção de foco, PSNR
  replicas_F_nrmse.csv   réplicas da cena mista: NRMSE por réplica, média ± IC95 (t de Student),
                         diferenças pareadas e Wilcoxon bilateral
  cap7_cenas_controladas.png, cap7_fatores.png, cap7_grade.png, cap7_replicas.png, cap7_casos.png
                         (copiados para thesis/dados/resultados-hybrid-stereo/)

Uso: python scripts/tese_cap7/conjuntos/figuras_tese.py
"""
from __future__ import annotations

import csv
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import imageio.v3 as iio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from scipy import stats  # noqa: E402

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from analise import carregar, estatistica_pareada  # noqa: E402
from catalogo import (BASE, NIVEIS_AMBIENTE, NIVEIS_CONTRASTE, NIVEIS_FOCOS,  # noqa: E402
                      NIVEIS_GLOSS, SEEDS, Conjunto, catalogo)

from hybrid_stereo_method.evaluation.loaders import (  # noqa: E402
    load_height_gt,
    load_height_map,
    load_normals_gt,
    load_zmos,
    scale_band_rows,
    vertex_to_cell,
)

PROJ = Path("/home/lelis/Documents/Projetos/hybrid-stereo-method")
GEN = PROJ / "data/raw/datasets/hybrid/gen"
RES = PROJ / "data/results/conjuntos_gen"
CSV = AQUI / "saida" / "conjuntos_metricas.csv"
SAIDA = AQUI / "saida" / "tese"

# Estilo das figuras do cap. 7 (scripts/tese_cap7/figuras.py): Okabe-Ito, serifada, mathtext cm.
PALETA = {"tinta": "#1a1a1a", "cinza": "#6e6e6e", "azul": "#0072B2", "laranja": "#D55E00",
          "verde": "#009E73", "ambar": "#E69F00"}
plt.rcParams.update({
    "mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 10, "axes.linewidth": 0.8, "lines.linewidth": 1.4, "savefig.dpi": 300,
    "axes.edgecolor": PALETA["cinza"], "axes.labelcolor": PALETA["tinta"],
    "xtick.color": PALETA["cinza"], "ytick.color": PALETA["cinza"], "text.color": PALETA["tinta"],
})
TECNICAS = (("em", "EM isolado", "azul", "o"), ("ef", "EF sem âncoras", "laranja", "s"),
            ("syn", "EM+EF", "verde", "^"))
NOME_CENA = {"Q": "quatro objetos", "D": "disco", "B": "esfera", "C": "cone", "P": "pirâmide",
             "R": "rampa", "F": "mista", "T": "mista sobreposta"}
# As cenas de um só objeto esfera (B), cone (C) e pirâmide (P) foram retiradas do cap. 7 (decisão do
# autor, 15/12/2026): ficam fora da tabela e das figuras, embora os runs continuem no catálogo.
CENAS_RETIRADAS = ("B", "C", "P")
CENAS_VALIDAS = ("Q", "R", "F", "T")  # o disco (D) tem GT plano e fica de fora das comparações
MAPA_ALTURA = "viridis"
MAPA_ERRO = "Reds"
VIRGULA = matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))


# --------------------------------------------------------------------------- números


def metricas(dados: dict, c: Conjunto) -> dict:
    d = dados[c.nome()]
    f, e = d["final"], d["ef_only"]
    s = f["gt_std"]
    em, ef, syn = f["rmse_em_gt"] / s, e["rmse_syn_gt"] / s, f["rmse_syn_gt"] / s
    return {"em": em, "ef": ef, "syn": syn, "ganho": f["ganho_rmse"], "syn_ef": syn / ef,
            "r_em": f["r_em"], "r_ef": e["r_syn"], "r_syn": f["r_syn"], "gt_std": s,
            "ang_media": f["ang_media_graus"], "ang_media_ef_only": e["ang_media_graus"],
            "ang_mediana": f["ang_mediana_graus"], "ang_p95": f["ang_p95_graus"],
            "normais_validas": f["normais_validas"], "foco_mediana": f["foco_med_quadros"],
            "foco_ate1_pct": f["foco_ate1_pct"], "psnr_media": f["psnr_media"],
            "ssim_media": f["ssim_media"], "rmse_em": f["rmse_em_gt"], "rmse_ef": e["rmse_syn_gt"],
            "rmse_syn": f["rmse_syn_gt"]}


def tabela_tese(dados: dict) -> None:
    grupos: dict[Conjunto, list[str]] = {}
    for g, c in catalogo():
        if c.cena in CENAS_RETIRADAS:
            continue
        grupos.setdefault(c, []).append(g)
    linhas = []
    for c, gs in grupos.items():
        m = metricas(dados, c)
        linhas.append({"conjunto": c.nome(), "grupos": "+".join(gs), "cena": c.cena,
                       "nome_cena": NOME_CENA[c.cena], "contraste": c.contraste, "gloss": c.gloss,
                       "ambiente": c.ambiente, "n_planos": c.n_focos,
                       "semente": "original" if c.seed is None else c.seed,
                       "passo_z": c.focos()[2], **m})
    with open(SAIDA / "tabela_tese.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def replicas(dados: dict) -> dict[str, np.ndarray]:
    reps = [replace(BASE, cena="F", seed=s) for s in SEEDS]
    v = {k: np.array([metricas(dados, c)[k] for c in reps]) for k in ("em", "ef", "syn")}
    linhas = []
    for i, c in enumerate(reps):
        linhas.append({"linha": "original" if c.seed is None else f"semente {c.seed}",
                       "n": 1, "media": "", "ic95_meia": "",
                       "em": v["em"][i], "ef": v["ef"][i], "syn": v["syn"][i]})
    for k in ("em", "ef", "syn"):
        x = v[k]
        meia = float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
        linhas.append({"linha": f"media_{k}", "n": x.size, "media": float(x.mean()), "ic95_meia": meia,
                       "em": "", "ef": "", "syn": ""})
    with open(SAIDA / "replicas_F_nrmse.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]) + ["media_dif", "ic95_inf", "ic95_sup", "w", "p",
                                                               "vitorias_syn"])
        w.writeheader()
        w.writerows(linhas)
        for k in ("em", "ef"):
            est = estatistica_pareada(v["syn"], v[k])
            w.writerow({"linha": f"syn - {k}", "n": est["n"], "media_dif": est["media_dif"],
                        "ic95_inf": est["ic95_inf"], "ic95_sup": est["ic95_sup"], "w": est["w"],
                        "p": est["p"], "vitorias_syn": int(np.sum(v["syn"] < v[k]))})
    return v


# --------------------------------------------------------------------------- mapas


def _run_dir(nome: str, cfg: str) -> Path:
    return sorted(p for p in (RES / nome / cfg).iterdir() if p.is_dir())[-1]


def _ajuste(est: np.ndarray, gt: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, float]:
    """Mesmo ajuste afim da avaliação, sobre a máscara do objeto."""
    v = m & np.isfinite(est) & np.isfinite(gt)
    A = np.c_[est[v], np.ones(v.sum())]
    (a, b), *_ = np.linalg.lstsq(A, gt[v], rcond=None)
    fit = a * est + b
    rmse = float(np.sqrt(np.mean((fit[v] - gt[v]) ** 2)))
    return np.where(v, fit, np.nan), rmse


def mapas(c: Conjunto) -> dict:
    """Alturas alinhadas ao GT e expressas em desvios padrão do GT: (Z − média) / σ_ref."""
    nome = c.nome()
    sharp = GEN / nome / "L000" / "sharp"
    gt = load_height_gt(sharp)
    band = scale_band_rows(sharp, gt.shape[0])
    gt = gt[band:]
    _, fg = load_normals_gt(sharp)
    m = fg[band:].astype(bool)
    fin, ef = _run_dir(nome, "final"), _run_dir(nome, "ef_only")
    est = {"em": load_zmos(fin)[band:],
           "ef": vertex_to_cell(np.squeeze(load_height_map(ef)))[band:],
           "syn": vertex_to_cell(np.squeeze(load_height_map(fin)))[band:]}
    mu, sd = float(gt[m].mean()), float(gt[m].std())
    out = {"ref": np.where(m, (gt - mu) / sd, np.nan)}
    for k, z in est.items():
        fit, rmse = _ajuste(z, gt, m)
        out[k] = (fit - mu) / sd
        out[f"nrmse_{k}"] = rmse / sd
    nitida = iio.imread(sharp / "sVal.png")[band:]
    out["nitida"] = nitida.astype(float) / (65535.0 if nitida.dtype == np.uint16 else 255.0)
    return out


def sem_eixos(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def barra(fig, im, ax, rotulo: str):
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(VIRGULA)
    cb.set_label(rotulo, fontsize=7)
    return cb


def salvar(fig, nome: str) -> None:
    p = SAIDA / f"{nome}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("salvo:", p)


# --------------------------------------------------------------------------- figuras


def fig_cenas() -> None:
    """Imagem nítida (luz 0) e Z^ref das quatro cenas válidas."""
    fig, axs = plt.subplots(2, len(CENAS_VALIDAS), figsize=(8, 3.6))
    for k, cena in enumerate(CENAS_VALIDAS):
        mp = mapas(replace(BASE, cena=cena))
        axs[0, k].imshow(np.clip(mp["nitida"], 0, 1))
        axs[1, k].imshow(mp["ref"], cmap=MAPA_ALTURA)
        axs[0, k].set_title(NOME_CENA[cena], fontsize=9)
        for i in range(2):
            sem_eixos(axs[i, k])
    axs[0, 0].set_ylabel("imagem nítida\n(luz 0)", fontsize=9)
    axs[1, 0].set_ylabel(r"$Z^{\mathrm{ref}}$", fontsize=9)
    fig.tight_layout(w_pad=0.4, h_pad=0.4)
    salvar(fig, "cap7_cenas_controladas")


def fig_fatores(dados: dict) -> None:
    """NRMSE das três reconstruções (cima) e erro angular médio das normais (baixo) × nível."""
    fatores = (("contraste", "contraste da textura", NIVEIS_CONTRASTE),
               ("gloss", "peso da componente lustrosa", NIVEIS_GLOSS),
               ("ambiente", "intensidade da luz ambiente", NIVEIS_AMBIENTE),
               ("n_focos", "número de planos de foco", NIVEIS_FOCOS))
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.2), sharey="row")
    for j, (attr, rot, niveis) in enumerate(fatores):
        vs = [metricas(dados, replace(BASE, **{attr: n})) for n in niveis]
        for k, nome, cor, mk in TECNICAS:
            axs[0, j].plot(niveis, [v[k] for v in vs], marker=mk, color=PALETA[cor], label=nome)
        axs[1, j].plot(niveis, [v["ang_media"] for v in vs], marker="o", color=PALETA["tinta"])
        axs[1, j].set_xlabel(rot)
        axs[0, j].set_xticks(niveis)
        axs[1, j].set_xticks(niveis)
        for i in range(2):
            axs[i, j].grid(alpha=0.25, lw=0.5)
            axs[i, j].xaxis.set_major_formatter(VIRGULA)
            axs[i, j].yaxis.set_major_formatter(VIRGULA)
        base = getattr(BASE, attr)
        for i in range(2):
            axs[i, j].axvline(base, color=PALETA["cinza"], lw=0.7, ls=":")
    axs[0, 0].set_ylabel("NRMSE")
    axs[1, 0].set_ylabel(r"erro angular médio $\bar{\theta}$ (graus)")
    axs[0, 0].set_ylim(0, 1.05)
    axs[0, 0].legend(frameon=False, fontsize=8)
    for j, t in enumerate("abcd"):
        axs[0, j].set_title(f"({t})", fontsize=9)
    fig.tight_layout()
    salvar(fig, "cap7_fatores")


def fig_grade(dados: dict) -> None:
    """Grade contraste × gloss: NRMSE do EM+EF, ganho sobre o EM e razão EM+EF / EF."""
    cs = sorted(NIVEIS_CONTRASTE, reverse=True)
    gs = NIVEIS_GLOSS
    M = {k: np.array([[metricas(dados, replace(BASE, contraste=c, gloss=g))[k] for g in gs] for c in cs])
         for k in ("syn", "ganho", "syn_ef")}
    paineis = (("syn", "(a) NRMSE do EM+EF", "viridis_r", None, "{:.3f}"),
               ("ganho", "(b) ganho sobre o EM\n(RMSE do EM / RMSE do EM+EF)", "viridis", None, "{:.2f}"),
               ("syn_ef", "(c) RMSE do EM+EF / RMSE do EF\n(acima de 1: EM+EF pior que o EF)", "RdBu_r",
                TwoSlopeNorm(vcenter=1.0, vmin=0.2, vmax=1.8), "{:.2f}"))
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, (k, tit, cmap, norm, fmt) in zip(axs, paineis):
        im = ax.imshow(M[k], cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(cs)):
            for j in range(len(gs)):
                val = M[k][i, j]
                rgba = im.cmap(im.norm(val))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(j, i, fmt.format(val).replace(".", ","),
                        ha="center", va="center", fontsize=8, color="white" if lum < 0.5 else PALETA["tinta"])
        ax.set_xticks(range(len(gs)), [f"{g:g}".replace(".", ",") for g in gs])
        ax.set_yticks(range(len(cs)), [f"{c:g}".replace(".", ",") for c in cs])
        ax.set_xlabel("peso da componente lustrosa")
        ax.set_title(tit, fontsize=9)
        barra(fig, im, ax, "")
    axs[0].set_ylabel("contraste da textura")
    fig.tight_layout()
    salvar(fig, "cap7_grade")


def fig_replicas(v: dict[str, np.ndarray]) -> None:
    """NRMSE das três reconstruções em cada réplica da cena mista, ligadas por réplica."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    xs = np.arange(3)
    for i in range(v["em"].size):
        ax.plot(xs, [v["em"][i], v["ef"][i], v["syn"][i]], color=PALETA["cinza"], lw=0.6, alpha=0.6, zorder=1)
    for x, (k, nome, cor, mk) in zip(xs, TECNICAS):
        ax.scatter(np.full(v[k].size, x), v[k], color=PALETA[cor], marker=mk, s=18, zorder=2)
        m = v[k].mean()
        meia = stats.t.ppf(0.975, v[k].size - 1) * v[k].std(ddof=1) / np.sqrt(v[k].size)
        ax.errorbar(x + 0.12, m, yerr=meia, color=PALETA["tinta"], capsize=3, marker="_", ms=10, lw=1)
    ax.set_xticks(xs, [t[1] for t in TECNICAS])
    ax.set_xlim(-0.4, 2.5)
    ax.set_ylim(0, None)
    ax.set_ylabel("NRMSE")
    ax.yaxis.set_major_formatter(VIRGULA)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()
    salvar(fig, "cap7_replicas")


def fig_casos() -> None:
    """Caso em que o EM+EF perde para o EF: quatro objetos sem textura com g = 0,9.

    Para cada caso, uma linha de alturas (Z^em, EF sem âncoras, EM+EF, Z^ref) e uma de erro
    absoluto (mesma escala nos três mapas do caso, saturada no percentil 99) mais a imagem nítida.
    """
    casos = ((replace(BASE, contraste=0.0, gloss=0.9), "quatro objetos sem textura,\ncomponente lustrosa 0,9"),)
    fig, axs = plt.subplots(2 * len(casos), 4, figsize=(11, 4.4 * len(casos)), squeeze=False)
    for r, (c, rotulo) in enumerate(casos):
        mp = mapas(c)
        vmin, vmax = np.nanpercentile(mp["ref"], [0.5, 99.5])
        erros = {k: np.abs(mp[k] - mp["ref"]) for k in ("em", "ef", "syn")}
        emax = max(np.nanpercentile(e, 99) for e in erros.values())
        lh, le = axs[2 * r], axs[2 * r + 1]
        for j, (k, nome, _, _) in enumerate(TECNICAS):
            im = lh[j].imshow(mp[k], cmap=MAPA_ALTURA, vmin=vmin, vmax=vmax)
            nr = f"{mp['nrmse_' + k]:.3f}".replace(".", ",")
            lh[j].set_title(f"{nome}\nNRMSE {nr}", fontsize=8)
            ie = le[j].imshow(erros[k], cmap=MAPA_ERRO, vmin=0, vmax=emax)
        lh[3].imshow(mp["ref"], cmap=MAPA_ALTURA, vmin=vmin, vmax=vmax)
        lh[3].set_title(r"$Z^{\mathrm{ref}}$", fontsize=8)
        barra(fig, im, lh[3], r"altura ($\sigma_{\mathrm{ref}}$)")
        le[3].imshow(np.clip(mp["nitida"], 0, 1))
        le[3].set_title("imagem nítida (luz 0)", fontsize=8)
        barra(fig, ie, le[2], r"|erro| ($\sigma_{\mathrm{ref}}$)")
        lh[0].set_ylabel(f"{rotulo}\naltura", fontsize=8)
        le[0].set_ylabel("|erro|", fontsize=8)
        for a in list(lh) + list(le):
            sem_eixos(a)
    fig.tight_layout(h_pad=0.6)
    salvar(fig, "cap7_casos")


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    dados = carregar(CSV)
    tabela_tese(dados)
    v = replicas(dados)
    fig_cenas()
    fig_fatores(dados)
    fig_grade(dados)
    fig_replicas(v)
    fig_casos()


if __name__ == "__main__":
    main()
