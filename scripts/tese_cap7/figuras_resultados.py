"""Figuras adicionais do cap. 7 (reescrita orientada a resultados, nov/2026).

Complementa figuras.py (reaproveita seus utilitários e o mesmo estilo):

  cap7_resumo        NRMSE das três reconstruções nos quatro conjuntos (barras)
  cap7_superficies   C1 renderizado em 3D: EM, EF sem âncoras, EM+EF, referência
  cap7_normais       erro angular θ das normais do EF e confiança W^ef (C1, C2, C3)
  cap7_regioes       máscara de descontinuidades (C3) e RMSE por região (C1–C3)
  cap7_refoco        efeito do refoco sobre o EF em C3 (usa a ablação, ablacao.py)
  cap7_wem           W^em com e sem o fator c1 em C1 e C4

Uso: python scripts/tese_cap7/figuras_resultados.py [nome ...]
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablacao as AB  # noqa: E402
import figuras as F  # noqa: E402
from figuras import plt  # noqa: E402
from hybrid_stereo_method.evaluation.loaders import load_normals_gt  # noqa: E402
from hybrid_stereo_method.evaluation.metrics import angular_error_deg  # noqa: E402
from hybrid_stereo_method.infrastructure.io.image_io import read_fni_to_image_array  # noqa: E402

P = F.PALETA
COR_MET = {"EM": P["laranja"], "EF": P["verde"], "EM+EF": P["azul"]}
ROT_MET = {"EM": "EM isolado", "EF": "EF sem âncoras", "EM+EF": "EM+EF (sinergia)"}


def virgula(v: float, nd: int = 2) -> str:
    return f"{v:.{nd}f}".replace(".", ",").replace("-", "−")


def metr(rd: Path) -> dict:
    return json.loads((rd / "evaluation" / "metrics.json").read_text())


def theta(rd: Path, ds: str, b: int) -> np.ndarray:
    """Mapa de erro angular (graus) das normais do run, orientação vencedora."""
    n = np.load(Path(os.path.realpath(rd / "photometric_stereo")) / "normal_map.npy")
    gt, fg = load_normals_gt(F.sharp_dir(ds))
    win = metr(rd)["photometric_normals"]["winning_orientation"]
    if win == "y_flipped":
        gt = gt.copy()
        gt[..., 1] *= -1
    ae = angular_error_deg(n[..., :3], gt)
    ae = np.where(fg, ae, np.nan)
    return ae[b:]


def eixo_limpo(ax):
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# --------------------------------------------------------------------------- resumo


def fig_resumo() -> None:
    dss = list(F.DS)
    vals = {m: [] for m in COR_MET}
    for ds in dss:
        rd = F.run(F.ETAPA, ds, F.CFG_REC)
        rd0 = F.run(F.ETAPA, ds, F.CFG_EF)
        m, m0 = metr(rd), metr(rd0)
        em = m["multifocus_depth_object"]
        vals["EM"].append(em["rmse_affine"] / em["gt_std"])
        h0 = m0["integration_height_object"]
        vals["EF"].append(h0["rmse_affine"] / h0["gt_std"])
        h = m["integration_height_object"]
        vals["EM+EF"].append(h["rmse_affine"] / h["gt_std"])
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    x = np.arange(len(dss))
    lw = 0.26
    for k, (met, vs) in enumerate(vals.items()):
        xs = x + (k - 1) * lw
        ax.bar(xs, vs, lw * 0.92, color=COR_MET[met], label=ROT_MET[met])
        for xi, v in zip(xs, vs):
            ax.text(xi, v + 0.015, virgula(v), ha="center", va="bottom", fontsize=7.5,
                    color=P["tinta"])
    ax.set_xticks(x)
    ax.set_xticklabels([F.NOME[d] for d in dss], fontsize=8.5)
    ax.set_ylabel("NRMSE (menor é melhor)")
    ax.set_ylim(0, 1.12)
    ax.axhline(1.0, color=P["cinza"], lw=0.8, ls=":")
    ax.text(len(dss) - 0.5, 1.01, "mapa constante", fontsize=7.5, color=P["cinza"], ha="right",
            va="bottom")
    ax.yaxis.set_major_formatter(F.matplotlib.ticker.FuncFormatter(lambda v, _: virgula(v, 1)))
    eixo_limpo(ax)
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    fig.tight_layout()
    F.salvar(fig, "cap7_resumo")


# --------------------------------------------------------------------------- 3D


def fig_superficies(ds: str = "d1", passo: int = 3) -> None:
    b = F.banda(ds)
    gt = F.gt_altura(ds)
    a, c = F.escala_gt(ds, b)
    rd = F.run(F.ETAPA, ds, F.CFG_REC)
    rd0 = F.run(F.ETAPA, ds, F.CFG_EF)
    zref = F.gt_em_cena(gt, a, c)
    sup = [
        (r"(a) EM isolado, $Z^{\mathrm{em}}$", F.alinhado_em_cena(F.load_zmos(rd)[b:], gt, a, c)),
        (r"(b) EF sem âncoras ($\zeta=0$)", F.alinhado_em_cena(F.altura_final(rd0, b), gt, a, c)),
        (r"(c) EM+EF, $Z^{\mathrm{syn}}$ ($\zeta=0{,}3$)", F.alinhado_em_cena(F.altura_final(rd, b), gt, a, c)),
        (r"(d) referência, $Z^{\mathrm{ref}}$", zref),
    ]
    zmin, zmax = np.nanpercentile(zref, [0.5, 99.8])
    zmax = max(zmax, max(np.nanpercentile(z, 99.8) for _, z in sup))
    H, W = zref.shape
    yy, xx = np.mgrid[0:H:passo, 0:W:passo]
    fig = plt.figure(figsize=(10.5, 6.4))
    pos = [(-0.02, 0.49), (0.47, 0.49), (-0.02, -0.01), (0.47, -0.01)]
    for k, (tit, z) in enumerate(sup):
        ax = fig.add_axes([pos[k][0], pos[k][1], 0.55, 0.52], projection="3d")  # noqa
        zs = np.clip(z[::passo, ::passo], zmin, zmax)
        ax.plot_surface(xx, yy, zs, cmap=F.MAPA_ALTURA, vmin=zmin, vmax=zmax, rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=True)
        ax.set_zlim(zmin, zmax)
        ax.view_init(elev=38, azim=-62)
        ax.set_box_aspect((W, H, 0.55 * H), zoom=1.22)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_axis_off()
        ax.text2D(0.5, 0.97, tit, transform=ax.transAxes, ha="center", va="top", fontsize=10)
    F.salvar(fig, "cap7_superficies")


# --------------------------------------------------------------------------- normais


def fig_normais() -> None:
    from matplotlib.colors import LogNorm

    dss = ["d1", "d2", "d3"]
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.0), layout="constrained")
    for j, ds in enumerate(dss):
        b = F.banda(ds)
        rd = F.run(F.ETAPA, ds, F.CFG_REC)
        th = theta(rd, ds, b)
        wef = np.load(Path(os.path.realpath(rd / "photometric_stereo")) / "confidence_map.npy")[b:]
        im = axs[0, j].imshow(np.clip(th, 0.01, 30), cmap="magma_r", norm=LogNorm(0.01, 30))
        axs[0, j].set_title(F.NOME[ds].replace("\n", " "), fontsize=9)
        nr = metr(rd)["photometric_normals"]
        w = nr[nr["winning_orientation"]]
        axs[0, j].text(0.02, 0.97, f"média {virgula(w['mean_deg'])}°  p95 {virgula(w['p95_deg'], 1)}°",
                       transform=axs[0, j].transAxes, va="top", ha="left", fontsize=7.5,
                       bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        imw = axs[1, j].imshow(wef, cmap="Greys_r", vmin=0, vmax=1)
        F.sem_eixos(axs[0, j])
        F.sem_eixos(axs[1, j])
    cb = fig.colorbar(im, ax=list(axs[0, :]), fraction=0.03, pad=0.01)
    cb.set_label(r"erro angular $\theta$ (graus)", fontsize=8)
    cb.set_ticks([0.01, 0.1, 1, 10])
    cb.set_ticklabels(["0,01", "0,1", "1", "10"])
    cb.ax.tick_params(labelsize=7)
    cb2 = fig.colorbar(imw, ax=list(axs[1, :]), fraction=0.03, pad=0.01)
    cb2.set_label(r"$W^{\mathrm{ef}}$", fontsize=8)
    cb2.ax.tick_params(labelsize=7)
    axs[0, 0].set_ylabel(r"erro angular $\theta$", fontsize=9)
    axs[1, 0].set_ylabel(r"confiança $W^{\mathrm{ef}}$", fontsize=9)
    F.salvar(fig, "cap7_normais")


# --------------------------------------------------------------------------- regiões


def fig_regioes() -> None:
    linhas = list(csv.DictReader(open(F.SAIDA / "regioes_cap7.csv")))
    fig = plt.figure(figsize=(11, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1, 1], wspace=0.28)
    ax0 = fig.add_subplot(gs[0])
    ds = "d3"
    b = F.banda(ds)
    gt = F.gt_altura(ds)
    a, c = F.escala_gt(ds, b)
    m = F.mascara_descont(ds, b)
    ax0.imshow(F.gt_em_cena(gt, a, c), cmap="Greys_r")
    sobre = np.zeros(m.shape + (4,))
    sobre[m] = (0.835, 0.369, 0.0, 0.85)  # laranja Okabe-Ito
    ax0.imshow(sobre)
    ax0.set_title(f"(a) C3: descontinuidades ({virgula(100 * m.mean(), 1)}% dos pixels)",
                  fontsize=9, loc="left")
    F.sem_eixos(ax0)
    for k, (reg, tit) in enumerate([("rmse_interior", "(b) interior"), ("rmse_descont", "(c) descontinuidades")]):
        ax = fig.add_subplot(gs[k + 1])
        dss = ["d1", "d2", "d3"]
        x = np.arange(3)
        for i, met in enumerate(["EM", "EF", "EM+EF"]):
            vs = [float(next(r for r in linhas if r["dataset"] == d and r["metodo"] == met)[reg]) for d in dss]
            ax.bar(x + (i - 1) * 0.26, vs, 0.24, color=COR_MET[met], label=ROT_MET[met])
        ax.set_xticks(x)
        ax.set_xticklabels(["C1", "C2", "C3"])
        ax.set_ylabel("RMSE (unid. de cena)")
        ax.set_title(tit, fontsize=9, loc="left")
        ax.yaxis.set_major_locator(F.matplotlib.ticker.MaxNLocator(integer=True))
        eixo_limpo(ax)
        if k == 0:
            ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    F.salvar(fig, "cap7_regioes")


# --------------------------------------------------------------------------- refoco


def fig_refoco(ds: str = "d3") -> None:
    from matplotlib.colors import LogNorm

    b = F.banda(ds)
    rd_fin = F.run(F.ETAPA, ds, F.CFG_REC)
    rd_sr = AB.ultimo(AB.OUT / ds / "sem_refoco")
    rd_pl = AB.ultimo(AB.OUT / ds / "refoco_por_luz")
    luz = "L000"
    ref = F.para_exibir(F.ler_png(sorted((F.DADOS / F.DS[ds]).glob(f"{luz}*"))[0] / "sharp" / "sVal.png"))[b:]

    def mos(rd):
        mf = Path(os.path.realpath(rd / "multifocus_stereo"))
        img = np.load(sorted(mf.glob(f"{luz}*"))[0] / "sMos.npy")[b:]
        img = img[..., ::-1] if img.ndim == 3 else img
        escala = 65535.0 if img.max() > 255 else 255.0
        return np.clip(img / escala, 0, 1)

    imgs = [("quadro central da pilha\n(sem refoco)", mos(rd_sr)),
            ("refoco pelo máximo\nde foco de cada luz", mos(rd_pl)),
            (r"refoco pelo $Z^{\mathrm{em}}$ comum" + "\n" + r"($\hat{I}^i$, método proposto)", mos(rd_fin)),
            ("imagem de referência\n(em foco em todo pixel)", ref)]
    ths = [theta(rd, ds, b) for rd in (rd_sr, rd_pl, rd_fin)]
    # recorte com objetos (canto superior esquerdo da cena)
    H, W = ref.shape[:2]
    ys, xs = slice(int(0.05 * H), int(0.55 * H)), slice(int(0.02 * W), int(0.52 * W))
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.2), layout="constrained")
    for j, (tit, img) in enumerate(imgs):
        axs[0, j].imshow(img[ys, xs])
        axs[0, j].set_title(tit, fontsize=8.5)
        F.sem_eixos(axs[0, j])
    for j, th in enumerate(ths):
        im = axs[1, j].imshow(np.clip(th, 0.01, 30), cmap="magma_r", norm=LogNorm(0.01, 30))
        v = th[np.isfinite(th)]
        axs[1, j].text(0.02, 0.97, f"média {virgula(v.mean())}°  p95 {virgula(np.percentile(v, 95), 1)}°",
                       transform=axs[1, j].transAxes, va="top", ha="left", fontsize=7.5,
                       bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        F.sem_eixos(axs[1, j])
    axs[1, 3].axis("off")
    cb = fig.colorbar(im, ax=list(axs[1, :3]), fraction=0.02, pad=0.01)
    cb.set_label(r"erro angular $\theta$ das normais (graus)", fontsize=8)
    cb.set_ticks([0.01, 0.1, 1, 10])
    cb.set_ticklabels(["0,01", "0,1", "1", "10"])
    cb.ax.tick_params(labelsize=7)
    axs[0, 0].set_ylabel("imagem da luz 0\n(recorte)", fontsize=9)
    axs[1, 0].set_ylabel(r"erro $\theta$ do EF" + "\n(imagem inteira)", fontsize=9)
    F.salvar(fig, "cap7_refoco")


# --------------------------------------------------------------------------- W^em


def fig_wem() -> None:
    def wem(stage_cfg, ds, b):
        rd = F.run(F.ETAPA, ds, stage_cfg)
        zc = read_fni_to_image_array(Path(os.path.realpath(rd / "multifocus_stereo")) / "average" / "zMos_with_confidence.fni")
        return zc[..., 1][b:]

    fig, axs = plt.subplots(2, 3, figsize=(10.5, 4.6), layout="constrained",
                            gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for i, ds in enumerate(["d1", "d4"]):
        b = F.banda(ds)
        w_ag = wem("base_uh1_hw0.3", ds, b)
        w_c1 = wem(F.CFG_REC, ds, b)
        for j, (tit, w) in enumerate([("agudeza relativa", w_ag), (r"agudeza $\times\, c_1$ (adotado)", w_c1)]):
            im = axs[i, j].imshow(w, cmap="Greys_r", vmin=0, vmax=1)
            F.sem_eixos(axs[i, j])
            if i == 0:
                axs[i, j].set_title(tit, fontsize=9)
            axs[i, j].text(0.02, 0.97, f"média {virgula(float(np.mean(w)), 3)}", transform=axs[i, j].transAxes,
                           va="top", ha="left", fontsize=7.5,
                           bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        ax = axs[i, 2]
        bins = np.linspace(0, 1, 41)
        ax.hist(w_ag.ravel(), bins=bins, color=P["cinza"], alpha=0.6, label="agudeza", density=True)
        ax.hist(w_c1.ravel(), bins=bins, color=P["azul"], alpha=0.6, label=r"agudeza $\times\,c_1$", density=True)
        ax.set_yscale("log")
        ax.set_xlabel(r"$W^{\mathrm{em}}$", fontsize=8)
        ax.set_ylabel("densidade", fontsize=8)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if i == 0:
            ax.set_title("histograma", fontsize=9)
            ax.legend(fontsize=7, frameon=False)
        axs[i, 0].set_ylabel(F.NOME[ds], fontsize=9)
    cb = fig.colorbar(im, ax=list(axs[:, 1]), fraction=0.05, pad=0.01)
    cb.ax.tick_params(labelsize=7)
    F.salvar(fig, "cap7_wem")


FIGS = {
    "cap7_resumo": fig_resumo,
    "cap7_superficies": fig_superficies,
    "cap7_normais": fig_normais,
    "cap7_regioes": fig_regioes,
    "cap7_refoco": fig_refoco,
    "cap7_wem": fig_wem,
}

if __name__ == "__main__":
    nomes = sys.argv[1:] or list(FIGS)
    for n in nomes:
        FIGS[n]()
