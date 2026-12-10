"""Figuras e análise por região para o cap. 7 da tese.

Lê os runs do sweep v2 (configuração recomendada e variantes) e grava PNGs em
scripts/tese_cap7/saida/figs/. Esses PNGs são copiados para
thesis/dados/resultados-hybrid-stereo/ (insumos somente leitura da tese).

Também imprime e grava saida/regioes_cap7.csv: erro de altura separado em
descontinuidades (hDev > limiar, dilatado) e interior.

Uso: python scripts/tese_cap7/figuras.py
"""

from __future__ import annotations

import csv
import glob
from pathlib import Path

import cv2
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from hybrid_stereo_method.evaluation.loaders import (
    load_height_gt,
    load_height_map,
    load_zmos,
    scale_band_rows,
    vertex_to_cell,
)
from hybrid_stereo_method.infrastructure.io.image_io import read_fni_to_image_array

RAIZ = Path(__file__).resolve().parents[2]
SWEEP = RAIZ / "data" / "results" / "sweep_v2"
DADOS = RAIZ / "data" / "raw" / "datasets" / "hybrid"
SAIDA = Path(__file__).resolve().parent / "saida"
FIGS = SAIDA / "figs"

DS = {
    "d1": "stQ-melon14-amb0.00-glo0.00-0512x0384-hs01-kr07",
    "d2": "stQ-melon14-amb0.00-glo0.50-0512x0384-hs01-kr10",
    "d3": "stF-melon24-amb0.00-glo0.00-0512x0384-hs01-kr10",
    "d4": "stQ-white01-amb0.00-glo0.00-0512x0384-hs02-kr07",
}
NOME = {
    "d1": "C1: lambertiana\ncom textura",
    "d2": "C2: semilustrosa\ncom textura",
    "d3": "C3: outra cena\n(teste)",
    "d4": "C4: lambertiana\nsem textura",
}

# Estilo da tese (figuras-fonte/_comum.py): Okabe-Ito, serifada, mathtext cm.
PALETA = {
    "tinta": "#1a1a1a",
    "cinza": "#6e6e6e",
    "azul": "#0072B2",
    "laranja": "#D55E00",
    "verde": "#009E73",
    "ambar": "#E69F00",
}
COR_DS = {"d1": PALETA["azul"], "d2": PALETA["laranja"], "d3": PALETA["verde"], "d4": PALETA["ambar"]}
MARCA_DS = {"d1": "o", "d2": "s", "d3": "^", "d4": "D"}
MAPA_ALTURA = "viridis"
ZETA_ADOTADO = 0.3  # mesmo ζ nos 4 conjuntos
# Etapa F (02/12/2026): σ 2,5 sem mediana, interpolação quadrática, Z^syn inicial = Z^em
# (scripts/tese_cap7/etapa_F.py). A anterior era "Ehints" (σ 3,5 + mediana).
ETAPA = "F"
CFG_REC = "hibrida_uh1_hw0.3"
CFG_EF = "hibrida_uh0_initzero"
MAPA_ERRO = "Reds"

plt.rcParams.update(
    {
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 10,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.4,
        "savefig.dpi": 300,
        "axes.edgecolor": PALETA["cinza"],
        "axes.labelcolor": PALETA["tinta"],
        "xtick.color": PALETA["cinza"],
        "ytick.color": PALETA["cinza"],
        "text.color": PALETA["tinta"],
    }
)


# --------------------------------------------------------------------------- dados


def run(stage: str, ds: str, cfg: str) -> Path:
    hits = sorted(glob.glob(str(SWEEP / stage / ds / cfg / "2*" / "evaluation")))
    if not hits:
        raise FileNotFoundError(f"{stage}/{ds}/{cfg}")
    return Path(hits[-1]).parent


def sharp_dir(ds: str) -> Path:
    return sorted((DADOS / DS[ds]).glob("L000*/sharp"))[0]


def banda(ds: str) -> int:
    gt = load_height_gt(sharp_dir(ds))
    return scale_band_rows(sharp_dir(ds), gt.shape[0])


def ler_png(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def para_exibir(img: np.ndarray) -> np.ndarray:
    """PNG de 8 ou 16 bits → float em [0, 1] (sem reescala por imagem)."""
    escala = 65535.0 if img.dtype == np.uint16 else 255.0
    return np.clip(img.astype(np.float64) / escala, 0, 1)


def gt_altura(ds: str) -> np.ndarray:
    return load_height_gt(sharp_dir(ds))[banda(ds):]


def altura_final(rd: Path, b: int) -> np.ndarray:
    return vertex_to_cell(load_height_map(rd))[b:]


def ajusta(est: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """gt ≈ a·est + b por quadrados mínimos (mesmo ajuste da avaliação)."""
    v = np.isfinite(est) & np.isfinite(gt)
    A = np.stack([est[v], np.ones(v.sum())], axis=1)
    (a, c), *_ = np.linalg.lstsq(A, gt[v], rcond=None)
    return float(a), float(c)


def alinhado_em_cena(est: np.ndarray, gt: np.ndarray, a_ref: float, b_ref: float) -> np.ndarray:
    """Leva `est` ao referencial do GT (ajuste afim) e converte para unidades de
    cena dividindo pela escala (a_ref, b_ref) do GT em relação ao z_foc."""
    a, c = ajusta(est, gt)
    return (a * est + c - b_ref) / a_ref


def gt_em_cena(gt: np.ndarray, a_ref: float, b_ref: float) -> np.ndarray:
    return (gt - b_ref) / a_ref


def escala_gt(ds: str, b: int) -> tuple[float, float]:
    """Escala do GT em relação ao z_foc, estimada pelo zMos da config recomendada.

    O hAvg é um PNG de 16 bits; o ajuste afim gt ≈ a·zMos + b dá a conversão para
    unidades de z_foc (= unidades de cena, ppu 1). Usamos a config recomendada
    para todos os métodos do mesmo conjunto, para que os erros sejam comparáveis.
    """
    # C4 (sem textura): com âncoras o r é negativo; a escala vem do run sem âncoras.
    cfg = CFG_EF if ds == "d4" else CFG_REC
    rd = run(ETAPA, ds, cfg)
    return ajusta(altura_final(rd, b), gt_altura(ds))


def mascara_descont(ds: str, b: int, limiar: float = 0.1, raio: int = 3) -> np.ndarray:
    hdev = ler_png(sharp_dir(ds) / "hDev.png").astype(np.float64)
    if hdev.ndim == 3:
        hdev = hdev[..., 0]
    hdev = hdev[b:] / (65535.0 if hdev.max() > 255 else 255.0)
    m = hdev > limiar
    return ndimage.binary_dilation(m, iterations=raio)


def salvar(fig, nome: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    p = FIGS / f"{nome}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("salvo:", p.relative_to(RAIZ))


def sem_eixos(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def barra(fig, im, ax, rotulo: str):
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)
    cb.set_label(rotulo, fontsize=7)
    return cb


# --------------------------------------------------------------------------- figuras


def fig_conjuntos() -> None:
    """3 linhas (entrada desfocada, imagem nítida, altura de referência) × 4 conjuntos."""
    fig, axs = plt.subplots(3, 4, figsize=(11, 6.3))
    for k, ds in enumerate(DS):
        b = banda(ds)
        luz = sorted((DADOS / DS[ds]).glob("L000*"))[0]
        zfs = sorted(luz.glob("zf*"))
        quadro = zfs[len(zfs) // 2]
        entrada = para_exibir(ler_png(quadro / "sVal.png")[b:])
        nitida = para_exibir(ler_png(luz / "sharp" / "sVal.png")[b:])
        a, c = escala_gt(ds, b)
        z = gt_em_cena(gt_altura(ds), a, c)
        axs[0, k].imshow(entrada)
        axs[1, k].imshow(nitida)
        im = axs[2, k].imshow(z, cmap=MAPA_ALTURA)
        barra(fig, im, axs[2, k], "altura")
        axs[0, k].set_title(NOME[ds], fontsize=9)
        for i in range(3):
            sem_eixos(axs[i, k])
    for i, rot in enumerate(["quadro da pilha\n(luz 0, foco central)", "imagem nítida\n(referência)", r"$Z^{\mathrm{ref}}$"]):
        axs[i, 0].set_ylabel(rot, fontsize=9)
    fig.tight_layout()
    salvar(fig, "cap7_conjuntos")


def fig_mapas(ds: str = "d1") -> None:
    """Mapas intermediários e finais de um conjunto (2 × 4)."""
    b = banda(ds)
    rd = run(ETAPA, ds, CFG_REC)
    rd0 = run(ETAPA, ds, CFG_EF)
    gt = gt_altura(ds)
    a, c = escala_gt(ds, b)
    luz = sorted((rd / "multifocus_stereo").glob("L000*"))[0]
    mos = np.load(luz / "sMos.npy")[b:]
    if mos.ndim == 3:
        mos = mos[..., ::-1]  # lido via cv2: BGR -> RGB
    mos = mos / np.nanmax(mos)
    zem = load_zmos(rd)[b:]
    zc = read_fni_to_image_array(rd / "multifocus_stereo" / "average" / "zMos_with_confidence.fni")
    wem = zc[..., 1][b:] if zc.ndim == 3 else np.ones_like(zem)
    nrm = np.load(rd / "photometric_stereo" / "normal_map.npy")[b:]
    wef = np.load(rd / "photometric_stereo" / "confidence_map.npy")[b:]
    zsyn = altura_final(rd, b)
    zef = altura_final(rd0, b)
    zref = gt_em_cena(gt, a, c)
    vmin, vmax = np.nanpercentile(zref, [0.5, 99.5])

    paineis = [
        (r"$\hat{I}^{i}$ (luz 0)", mos, "gray", None),
        (r"$Z^{\mathrm{em}}$", alinhado_em_cena(zem, gt, a, c), MAPA_ALTURA, "altura"),
        (r"$W^{\mathrm{em}}$", wem, "Greys_r", ""),
        (r"normais do EF", np.clip((nrm + 1) / 2, 0, 1), None, None),
        (r"$W^{\mathrm{ef}}$", wef, "Greys_r", ""),
        (r"EF sem âncoras ($\zeta=0$)", alinhado_em_cena(zef, gt, a, c), MAPA_ALTURA, "altura"),
        (r"$Z^{\mathrm{syn}}$ ($\zeta=0{,}3$)", alinhado_em_cena(zsyn, gt, a, c), MAPA_ALTURA, "altura"),
        (r"$Z^{\mathrm{ref}}$", zref, MAPA_ALTURA, "altura"),
    ]
    fig, axs = plt.subplots(2, 4, figsize=(11, 4.6))
    for ax, (tit, img, cmap, rot) in zip(axs.flat, paineis):
        if cmap == MAPA_ALTURA:
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        elif cmap is None:
            im = ax.imshow(img)
        else:
            im = ax.imshow(img, cmap=cmap)
        if rot is not None:
            barra(fig, im, ax, rot)
        ax.set_title(tit, fontsize=9)
        sem_eixos(ax)
    fig.tight_layout()
    salvar(fig, f"cap7_mapas_{ds}")


def fig_erros() -> None:
    """Mapas de erro |aZ+b − Z^ref| (unidades de cena) para EM, EF sem âncoras e EM+EF."""
    dss = ["d1", "d2", "d3"]
    fig, axs = plt.subplots(3, 3, figsize=(10, 7.6), layout="constrained")
    for i, ds in enumerate(dss):
        b = banda(ds)
        gt = gt_altura(ds)
        a, c = escala_gt(ds, b)
        zref = gt_em_cena(gt, a, c)
        rd = run(ETAPA, ds, CFG_REC)
        rd0 = run(ETAPA, ds, CFG_EF)
        ests = [
            ("EM isolado ($Z^{\\mathrm{em}}$)", load_zmos(rd)[b:]),
            ("EF sem âncoras", altura_final(rd0, b)),
            ("EM+EF ($Z^{\\mathrm{syn}}$)", altura_final(rd, b)),
        ]
        errs = [np.abs(alinhado_em_cena(e, gt, a, c) - zref) for _, e in ests]
        vmax = np.nanpercentile(np.concatenate([e.ravel() for e in errs]), 99)
        for j, ((tit, _), e) in enumerate(zip(ests, errs)):
            im = axs[i, j].imshow(e, cmap=MAPA_ERRO, vmin=0, vmax=vmax)
            rms = float(np.sqrt(np.nanmean(e**2)))
            axs[i, j].text(
                0.02, 0.97, f"RMSE {rms:.1f}".replace(".", ","), transform=axs[i, j].transAxes,
                va="top", ha="left", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            )
            if i == 0:
                axs[i, j].set_title(tit, fontsize=9)
            sem_eixos(axs[i, j])
        barra(fig, im, list(axs[i, :]), "erro (unid. de cena)")
        axs[i, 0].set_ylabel(NOME[ds], fontsize=9)
    salvar(fig, "cap7_erros")


def linha_perfil(gt: np.ndarray) -> int:
    """Linha da imagem com maior variância de altura (atravessa mais objetos)."""
    return int(np.argmax(np.nanvar(gt, axis=1)))


def fig_perfis() -> None:
    dss = ["d1", "d3"]
    fig, axs = plt.subplots(len(dss), 1, figsize=(9, 5.6), sharex=False)
    for ax, ds in zip(axs, dss):
        b = banda(ds)
        gt = gt_altura(ds)
        a, c = escala_gt(ds, b)
        rd = run(ETAPA, ds, CFG_REC)
        rd0 = run(ETAPA, ds, CFG_EF)
        y = linha_perfil(gt)
        xs = np.arange(gt.shape[1])
        series = [
            ("$Z^{\\mathrm{ref}}$", gt_em_cena(gt, a, c), PALETA["tinta"], "-", 1.8),
            ("EM isolado", alinhado_em_cena(load_zmos(rd)[b:], gt, a, c), PALETA["laranja"], "-", 1.0),
            ("EF sem âncoras", alinhado_em_cena(altura_final(rd0, b), gt, a, c), PALETA["verde"], "--", 1.2),
            ("EM+EF", alinhado_em_cena(altura_final(rd, b), gt, a, c), PALETA["azul"], "-", 1.4),
        ]
        for rot, z, cor, ls, lw in series:
            ax.plot(xs, z[y], color=cor, ls=ls, lw=lw, label=rot)
        ax.set_title(f"{NOME[ds].replace(chr(10), ' ')}: linha $y={y}$", fontsize=9, loc="left")
        ax.set_ylabel("altura (unid. de cena)")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[-1].set_xlabel("coluna $x$ (pixels)")
    axs[0].legend(loc="upper right", fontsize=8, frameon=False, ncol=4)
    fig.tight_layout()
    salvar(fig, "cap7_perfis")


def fig_peso_ancoras() -> None:
    """r de Pearson da altura final × peso global ζ das âncoras.

    Painel (a): os 4 conjuntos; painel (b): zoom nos 3 conjuntos com textura.
    """
    import json

    pesos = ["0.03", "0.1", "0.2", "0.3", "0.5", "1", "2", "5"]
    X0 = 0.01  # posição de ζ = 0 no eixo log
    dados = {}
    for ds in DS:
        xs, rs = [], []
        for cfg, x in [(CFG_EF, X0)] + [(f"hibrida_uh1_hw{p}", float(p)) for p in pesos]:
            try:
                rd = run(ETAPA, ds, cfg)
            except FileNotFoundError:
                continue
            m = json.loads((rd / "evaluation" / "metrics.json").read_text())
            xs.append(x)
            rs.append(m["integration_height_object"]["pearson_r"])
        dados[ds] = (xs, rs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})

    def eixo(ax):
        ax.set_xscale("log")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.axvline(ZETA_ADOTADO, color=PALETA["cinza"], lw=0.8, ls="--")

    for ds, (xs, rs) in dados.items():
        kw = dict(color=COR_DS[ds], marker=MARCA_DS[ds], ms=5, mec="white", mew=0.8)
        ax1.plot(xs[1:], rs[1:], lw=1.4, **kw)
        ax1.plot(xs[:1], rs[:1], ls="none", **kw)
        ax1.plot(xs[:2], rs[:2], color=COR_DS[ds], lw=0.9, ls=":")
        if ds != "d4":
            ax2.plot(xs[1:], rs[1:], lw=1.4, **kw)
            ax2.annotate(NOME[ds].split(":")[0], (xs[-1], rs[-1]),
                         xytext=(6, {"d1": -6, "d2": 6}.get(ds, 0)),
                         textcoords="offset points", va="center", fontsize=9)
    eixo(ax1)
    ax1.set_xticks([X0, 0.03, 0.1, 0.3, 1, 5])
    ax1.set_xticklabels(["0", "0,03", "0,1", "0,3", "1", "5"])
    ax1.set_xlim(0.007, 9)
    ax1.set_ylim(-0.4, 1.02)
    ax1.text(ZETA_ADOTADO * 1.08, 0.55, r"$\zeta=0{,}3$", fontsize=8, color=PALETA["cinza"])
    ax1.set_xlabel(r"peso global das âncoras $\zeta$")
    ax1.set_ylabel(r"$r$ de Pearson ($Z^{\mathrm{syn}}$ × $Z^{\mathrm{ref}}$)")
    ax1.set_title("(a) quatro conjuntos", fontsize=9, loc="left")
    handles = [
        plt.Line2D([], [], color=COR_DS[d], marker=MARCA_DS[d], lw=1.4, mec="white",
                   label=NOME[d].replace("\n", " "))
        for d in DS
    ]
    ax1.legend(handles=handles, loc="lower left", fontsize=8, frameon=False)
    eixo(ax2)
    ax2.set_xticks([0.03, 0.1, 0.3, 1, 2, 5])
    ax2.set_xticklabels(["0,03", "0,1", "0,3", "1", "2", "5"])
    ax2.set_xlim(0.025, 9)
    ax2.set_xlabel(r"peso global das âncoras $\zeta$")
    ax2.set_title("(b) detalhe: conjuntos com textura", fontsize=9, loc="left")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",").replace("-", "−")))
    fig.tight_layout()
    salvar(fig, "cap7_peso_ancoras")


def fig_sem_textura() -> None:
    ds = "d4"
    b = banda(ds)
    gt = gt_altura(ds)
    rd1 = run(ETAPA, ds, CFG_REC)
    rd0 = run(ETAPA, ds, CFG_EF)
    a, c = ajusta(altura_final(rd0, b), gt)  # escala do run sem âncoras, como em escala_gt
    zref = gt_em_cena(gt, a, c)
    vmin, vmax = np.nanpercentile(zref, [0.5, 99.5])
    luz = sorted((DADOS / DS[ds]).glob("L000*"))[0]
    quadro = sorted(luz.glob("zf*"))[6]
    zc = read_fni_to_image_array(rd1 / "multifocus_stereo" / "average" / "zMos_with_confidence.fni")
    wem_d4 = zc[..., 1][b:]
    print(f"d4: média de W^em = {float(np.mean(wem_d4)):.4f}")
    paineis = [
        ("quadro da pilha", para_exibir(ler_png(quadro / "sVal.png")[b:]), None),
        (r"$Z^{\mathrm{em}}$", alinhado_em_cena(load_zmos(rd1)[b:], gt, a, c), MAPA_ALTURA),
        (r"$W^{\mathrm{em}}$ (escala $[0,1]$)", wem_d4, "wem"),
        (r"EM+EF, $\zeta=0{,}3$", alinhado_em_cena(altura_final(rd1, b), gt, a, c), MAPA_ALTURA),
        (r"EF sem âncoras, $\zeta=0$", alinhado_em_cena(altura_final(rd0, b), gt, a, c), MAPA_ALTURA),
        (r"$Z^{\mathrm{ref}}$", zref, MAPA_ALTURA),
    ]
    fig, axs = plt.subplots(1, 6, figsize=(15.5, 2.5))
    for ax, (tit, img, cmap) in zip(axs, paineis):
        if cmap == "wem":
            imw = ax.imshow(img, cmap="Greys_r", vmin=0, vmax=1)
            barra(fig, imw, ax, "")
        elif cmap:
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        else:
            ax.imshow(img)
        ax.set_title(tit, fontsize=9)
        sem_eixos(ax)
    barra(fig, im, axs[-1], "altura")
    fig.tight_layout()
    salvar(fig, "cap7_sem_textura")


# --------------------------------------------------------------------------- regiões


def regioes() -> None:
    """RMSE (unid. de cena) em descontinuidades × interior, para EM, EF e EM+EF."""
    linhas = []
    for ds in ["d1", "d2", "d3"]:
        b = banda(ds)
        gt = gt_altura(ds)
        a, c = escala_gt(ds, b)
        zref = gt_em_cena(gt, a, c)
        m = mascara_descont(ds, b)
        rd = run(ETAPA, ds, CFG_REC)
        rd0 = run(ETAPA, ds, CFG_EF)
        for nome, est in [
            ("EM", load_zmos(rd)[b:]),
            ("EF", altura_final(rd0, b)),
            ("EM+EF", altura_final(rd, b)),
        ]:
            e = alinhado_em_cena(est, gt, a, c) - zref
            linhas.append(
                {
                    "dataset": ds,
                    "metodo": nome,
                    "frac_descont": float(m.mean()),
                    "rmse_total": float(np.sqrt(np.nanmean(e**2))),
                    "rmse_descont": float(np.sqrt(np.nanmean(e[m] ** 2))),
                    "rmse_interior": float(np.sqrt(np.nanmean(e[~m] ** 2))),
                    "mediana_abs_interior": float(np.nanmedian(np.abs(e[~m]))),
                    "escala_a": a,
                }
            )
    with open(SAIDA / "regioes_cap7.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    for r in linhas:
        print(
            f"{r['dataset']} {r['metodo']:6s} desc={r['frac_descont']*100:4.1f}%  "
            f"total={r['rmse_total']:6.2f}  descont={r['rmse_descont']:6.2f}  "
            f"interior={r['rmse_interior']:6.2f}  med|e|int={r['mediana_abs_interior']:5.2f}"
        )


if __name__ == "__main__":
    regioes()
    fig_conjuntos()
    fig_mapas("d1")
    fig_mapas("d3")
    fig_erros()
    fig_perfis()
    fig_peso_ancoras()
    fig_sem_textura()
