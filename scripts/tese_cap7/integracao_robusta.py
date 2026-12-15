"""Integração robusta (IRLS) — experimento do cap. 7.

Spec: docs/superpowers/specs/2026-12-11-integracao-robusta-design.md
Plano: docs/superpowers/plans/2026-12-11-integracao-robusta.md

Subcomandos:
    dev        6 variantes (família × função) em d1 e d2 (fase de desenvolvimento)
    teste      variante congelada (+ as outras 5 como sensibilidade) em d3 e d4
    conjuntos  base reavaliada + variante congelada nos 36 conjuntos controlados
    coleta     CSVs em saida/ (e decisão da fase dev)
    paineis    painéis base × robusto em figs/integracao_robusta/

Todos os runs são reruns a partir da integração (hybrid.rerun --from_stage integration)
da configuração final da etapa F (ζ = 0,3); só o bloco hybrid.integration.robust muda.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import ablacao as AB  # noqa: E402

RAIZ = AB.RAIZ
SAIDA = AB.SAIDA
OUT = RAIZ / "data" / "results" / "tese_cap7_integracao_robusta"
CONJ = RAIZ / "data" / "results" / "conjuntos_gen"
FIGS = AQUI / "figs" / "integracao_robusta"

FAMILIAS = ("anchors", "gradients", "both")
FUNCOES = ("huber", "tukey")
VARIANTES = [(fam, fn) for fam in FAMILIAS for fn in FUNCOES]
DEV = ("d1", "d2")
TESTE = ("d3", "d4")

# Variante escolhida na fase dev (d1, d2) pela regra do sweep; congelada a partir daqui.
CONGELADA: tuple[str, str] | None = ("both", "tukey")  # fase dev 11/12/2026: média r 0,9877 (d1 0,9873, d2 0,9881); única sem empate


def rotulo(fam: str, fn: str) -> str:
    return f"{fam}_{fn}"


def bloco_robust(fam: str | None, fn: str | None) -> dict:
    if fam is None:
        return {"enabled": False}
    return {"enabled": True, "family": fam, "function": fn, "c": None,
            "max_iter": 5, "tol": 0.01, "floor": 0.001}


# ------------------------------------------------------------------ execução


def ultimo(pasta: Path) -> Path | None:
    return AB.ultimo(pasta)


def executar(rotulo_run: str, src: Path, params: dict, pasta: Path, threads: int) -> str:
    if ultimo(pasta) is not None:
        return f"{rotulo_run}: já feito"
    pasta.mkdir(parents=True, exist_ok=True)
    params = json.loads(json.dumps(params))
    params.pop("rerun", None)
    params["experiment"]["paths"]["output"] = str(pasta)
    cfg = pasta / "config.yaml"
    cfg.write_text(yaml.safe_dump(params, sort_keys=False, allow_unicode=True))
    cmd = [sys.executable, "-m", "hybrid_stereo_method.hybrid.rerun", "--source_run", str(src),
           "--from_stage", "integration", "--param_file", str(cfg)]
    env = dict(os.environ, MPLBACKEND="Agg")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(threads)
    t0 = time.time()
    with (pasta / "_run.log").open("w") as fh:
        rc = subprocess.run(cmd, cwd=RAIZ, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    (pasta / "_tempo_s.txt").write_text(f"{time.time() - t0:.1f}\n")
    ok = rc == 0 and ultimo(pasta) is not None
    return f"{rotulo_run}: {'ok' if ok else f'FALHOU (rc={rc}, ver {pasta}/_run.log)'}"


def params_ds(ds: str, fam: str | None, fn: str | None) -> dict:
    p = AB.params_base(ds)
    p["hybrid"]["integration"]["robust"] = bloco_robust(fam, fn)
    return p


def rodar(tarefas: list[tuple], jobs: int, threads: int) -> None:
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(executar, *t, threads) for t in tarefas]
        for f in as_completed(futs):
            print(f.result(), flush=True)


def tarefas_ds(dss, variantes) -> list[tuple]:
    out = []
    for ds in dss:
        for fam, fn in variantes:
            out.append((f"{ds}/{rotulo(fam, fn)}", AB.run_final(ds), params_ds(ds, fam, fn),
                        OUT / ds / rotulo(fam, fn)))
    return out


# ------------------------------------------------------------------ métricas


def metricas(rd: Path) -> dict:
    m = json.loads((rd / "evaluation" / "metrics.json").read_text())
    h = m["integration_height_object"]
    mf = m["multifocus_depth_object"]
    return {"r": h["pearson_r"], "rmse": h["rmse_affine"], "gt_std": h["gt_std"],
            "r_em": mf["pearson_r"], "rmse_em": mf["rmse_affine"]}


def extras(rd: Path) -> dict:
    integ = rd / "integration"
    log_p = integ / "robust_log.json"
    n_iter = len(json.loads(log_p.read_text())) if log_p.exists() else 0
    t_p = rd.parent / "_tempo_s.txt"
    tempo = float(t_p.read_text()) if t_p.exists() else float("nan")
    return {"n_iter": n_iter, "tempo_s": tempo}


def regioes(ds: str, rd: Path, F) -> dict:
    b = F.banda(ds)
    gt = F.gt_altura(ds)
    a, c = F.escala_gt(ds, b)
    zref = F.gt_em_cena(gt, a, c)
    msk = F.mascara_descont(ds, b)
    e = F.alinhado_em_cena(F.altura_final(rd, b), gt, a, c) - zref
    return {"rmse_descont": float(np.sqrt(np.nanmean(e[msk] ** 2))),
            "rmse_interior": float(np.sqrt(np.nanmean(e[~msk] ** 2)))}


def coleta_ds() -> list[dict]:
    import figuras as F

    linhas = []
    for ds in DEV + TESTE:
        runs = [("base", AB.run_final(ds))]
        runs += [(rotulo(f, g), ultimo(OUT / ds / rotulo(f, g))) for f, g in VARIANTES]
        for nome, rd in runs:
            if rd is None:
                continue
            papel = "dev" if ds in DEV else (
                "teste" if CONGELADA is None or nome in ("base", rotulo(*CONGELADA))
                else "sensibilidade")
            linhas.append({"dataset": ds, "variante": nome, "papel": papel,
                           **metricas(rd), **regioes(ds, rd, F),
                           **({"n_iter": 0, "tempo_s": float("nan")} if nome == "base"
                              else extras(rd))})
    _grava(SAIDA / "integracao_robusta.csv", linhas)
    return linhas


def _grava(arq: Path, linhas: list[dict]) -> None:
    if not linhas:
        return
    with open(arq, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    print("gravado:", arq.relative_to(RAIZ))


SIMPLICIDADE = {rotulo(f, g): (FAMILIAS.index(f), FUNCOES.index(g)) for f, g in VARIANTES}


def escolha_dev(linhas: list[dict]) -> str:
    """Regra do sweep sobre d1–d2: maior média de r; empate |Δr| < 0,005 e ΔRMSE < 2 %
    (em cada conjunto); no empate vence a mais simples (anchors < gradients < both;
    huber < tukey)."""
    tab: dict[str, dict[str, dict]] = {}
    for l in linhas:
        if l["dataset"] in DEV and l["variante"] != "base":
            tab.setdefault(l["variante"], {})[l["dataset"]] = l
    completas = {v: d for v, d in tab.items() if set(d) == set(DEV)}
    media = {v: float(np.mean([d[ds]["r"] for ds in DEV])) for v, d in completas.items()}
    melhor = max(media, key=media.get)

    def empata(v: str) -> bool:
        return all(abs(completas[v][ds]["r"] - completas[melhor][ds]["r"]) < 0.005
                   and completas[v][ds]["rmse"] < 1.02 * completas[melhor][ds]["rmse"]
                   for ds in DEV)

    empatadas = sorted((v for v in completas if empata(v)), key=SIMPLICIDADE.get)
    print("\nFase dev (d1, d2): r e RMSE por variante")
    base = {l["dataset"]: l for l in linhas if l["variante"] == "base" and l["dataset"] in DEV}
    print(f"  {'base':16s} " + "  ".join(
        f"{ds}: r={base[ds]['r']:.4f} rmse={base[ds]['rmse']:.3f}" for ds in DEV if ds in base))
    for v in sorted(completas, key=SIMPLICIDADE.get):
        print(f"  {v:16s} " + "  ".join(
            f"{ds}: r={completas[v][ds]['r']:.4f} rmse={completas[v][ds]['rmse']:.3f}"
            for ds in DEV) + f"  média r={media[v]:.4f}" + ("  [empata]" if v in empatadas else ""))
    print(f"maior média: {melhor} ({media[melhor]:.4f}); empatadas: {empatadas}; "
          f"escolhida (mais simples no empate): {empatadas[0]}")
    return empatadas[0]


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dev", "teste", "conjuntos", "coleta", "paineis"))
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "dev":
        rodar(tarefas_ds(DEV, VARIANTES), a.j, a.threads)
    elif a.cmd == "teste":
        assert CONGELADA is not None, "rode a fase dev e congele a variante antes"
        rodar(tarefas_ds(TESTE, VARIANTES), a.j, a.threads)
    elif a.cmd == "conjuntos":
        assert CONGELADA is not None, "rode a fase dev e congele a variante antes"
        conjuntos(a.j, a.threads)
    elif a.cmd == "coleta":
        linhas = coleta_ds()
        escolha_dev(linhas)
        if CONGELADA is not None:
            coleta_conjuntos()
    elif a.cmd == "paineis":
        paineis()


# ------------------------------------------------------------------ conjuntos controlados

CONJ_EXCLUIDOS = ("_verif-d1",)  # a cena D (degenerada) sai só da análise, não dos runs


def nomes_conjuntos() -> list[str]:
    return sorted(p.name for p in CONJ.iterdir()
                  if p.is_dir() and p.name not in CONJ_EXCLUIDOS and (p / "final").is_dir())


def run_conj(nome: str, cfg: str) -> Path | None:
    return ultimo(CONJ / nome / cfg)


def params_conj(nome: str, fam: str | None, fn: str | None) -> dict:
    p = yaml.safe_load((run_conj(nome, "final") / "parameters.yaml").read_text())
    p.pop("rerun", None)
    p["hybrid"]["integration"]["robust"] = bloco_robust(fam, fn)
    return p


def conjuntos(jobs: int, threads: int) -> None:
    tarefas = []
    for nome in nomes_conjuntos():
        src = run_conj(nome, "final")
        if src is None:
            print(f"{nome}: sem run final, pulado")
            continue
        tarefas.append((f"{nome}/base_reaval", src, params_conj(nome, None, None),
                        OUT / "conjuntos" / nome / "base_reaval"))
        tarefas.append((f"{nome}/{rotulo(*CONGELADA)}", src, params_conj(nome, *CONGELADA),
                        OUT / "conjuntos" / nome / rotulo(*CONGELADA)))
    rodar(tarefas, jobs, threads)


def coleta_conjuntos() -> None:
    from scipy.stats import wilcoxon

    rot = rotulo(*CONGELADA)
    linhas = []
    for nome in nomes_conjuntos():
        fin, ef = run_conj(nome, "final"), run_conj(nome, "ef_only")
        reav = ultimo(OUT / "conjuntos" / nome / "base_reaval")
        rob = ultimo(OUT / "conjuntos" / nome / rot)
        if None in (fin, ef, reav, rob):
            print(f"{nome}: incompleto, fora da tabela")
            continue
        mf, me, mr, mb = metricas(fin), metricas(ef), metricas(reav), metricas(rob)
        linhas.append({"conjunto": nome, "rmse_em": mf["rmse_em"], "rmse_ef": me["rmse"],
                       "rmse_hib": mf["rmse"], "rmse_hib_reaval": mr["rmse"],
                       "rmse_rob": mb["rmse"], "r_hib": mf["r"], "r_rob": mb["r"],
                       "gt_std": mf["gt_std"], **extras(rob)})
    _grava(SAIDA / "integracao_robusta_conjuntos.csv", linhas)

    dif = [l for l in linhas
           if abs(l["rmse_hib_reaval"] - l["rmse_hib"]) > 1e-6 * abs(l["rmse_hib"])]
    print(f"base reavaliada difere da coleta original em {len(dif)} de {len(linhas)} conjuntos"
          + "".join(f"\n  {l['conjunto']}: {l['rmse_hib']:.3f} -> {l['rmse_hib_reaval']:.3f}"
                    for l in dif))

    rep = [l for l in linhas if l["conjunto"].startswith("gF-")]
    if rep:
        a = np.array([l["rmse_rob"] for l in rep])
        b = np.array([l["rmse_hib_reaval"] for l in rep])
        d = a - b
        st = wilcoxon(a, b) if len(rep) > 1 and np.any(d != 0) else None
        linhas_rep = [{"conjunto": l["conjunto"], "rmse_hib_reaval": l["rmse_hib_reaval"],
                       "rmse_rob": l["rmse_rob"], "dif": l["rmse_rob"] - l["rmse_hib_reaval"]}
                      for l in rep]
        linhas_rep.append({"conjunto": f"wilcoxon n={len(rep)}",
                           "rmse_hib_reaval": float(b.mean()), "rmse_rob": float(a.mean()),
                           "dif": float("nan") if st is None else float(st.pvalue)})
        _grava(SAIDA / "integracao_robusta_replicas_F.csv", linhas_rep)
        print(f"réplicas F (n={len(rep)}): robusto melhor em {int(np.sum(d < 0))}; "
              f"média {a.mean():.1f} contra {b.mean():.1f}; "
              f"Wilcoxon W={None if st is None else st.statistic}, "
              f"p={None if st is None else st.pvalue:.4g}")

    for l in linhas:
        print(f"{l['conjunto']:48s} EM={l['rmse_em']/l['gt_std']:.3f} "
              f"EF={l['rmse_ef']/l['gt_std']:.3f} híb={l['rmse_hib_reaval']/l['gt_std']:.3f} "
              f"rob={l['rmse_rob']/l['gt_std']:.3f}")


# ------------------------------------------------------------------ painéis

CENAS_PAINEL = (
    "gQ-0512x0384-c1.00-g0.00-a0.00-f12-sNA-hs02-kr07",
    "gC-0512x0384-c1.00-g0.00-a0.00-f12-sNA-hs02-kr07",
    "gP-0512x0384-c1.00-g0.00-a0.00-f12-sNA-hs02-kr07",
    "gF-0512x0384-c1.00-g0.00-a0.00-f12-sNA-hs02-kr07",
    "gQ-0512x0384-c0.00-g0.90-a0.00-f12-sNA-hs02-kr07",
)


def _gt_e_alturas(rd_base: Path, rd_rob: Path):
    from hybrid_stereo_method.evaluation.loaders import (
        find_sharp_dir, load_height_gt, load_height_map, resolve_data_dir, scale_band_rows,
        vertex_to_cell)

    sharp = find_sharp_dir(rd_base, resolve_data_dir(rd_base, None))
    gt = load_height_gt(sharp)
    b = scale_band_rows(sharp, gt.shape[0])
    gt = gt[b:].astype(float)
    alturas = []
    for rd in (rd_base, rd_rob):
        z = vertex_to_cell(load_height_map(rd))[b:]
        v = np.isfinite(z) & np.isfinite(gt)
        A = np.stack([z[v], np.ones(v.sum())], axis=1)
        (a, c), *_ = np.linalg.lstsq(A, gt[v], rcond=None)
        alturas.append(a * z + c)
    return gt, alturas, b


def painel(titulo: str, rd_base: Path, rd_rob: Path, arq: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt, (zb, zr), b = _gt_e_alturas(rd_base, rd_rob)
    eb, er = np.abs(zb - gt), np.abs(zr - gt)
    rm = lambda e: float(np.sqrt(np.nanmean(e ** 2)))  # noqa: E731
    vmax_z = np.nanpercentile(gt, 99.5)
    vmax_e = np.nanpercentile(np.concatenate([eb.ravel(), er.ravel()]), 99.5)
    integ = rd_rob / "integration"
    fG = np.load(integ / "robust_weights_G.npy")[b:] if (integ / "robust_weights_G.npy").exists() else None
    fZ = np.load(integ / "robust_weights_Z.npy") if (integ / "robust_weights_Z.npy").exists() else None
    if fZ is not None:
        fZ = vertex_to_cell_np(fZ)[b:]

    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    im = ax[0, 0].imshow(gt, cmap="viridis", vmin=np.nanmin(gt), vmax=vmax_z); ax[0, 0].set_title("Altura GT")
    ax[0, 1].imshow(zb, cmap="viridis", vmin=np.nanmin(gt), vmax=vmax_z); ax[0, 1].set_title(f"Híbrido atual · RMSE {rm(eb):.1f}")
    ax[0, 2].imshow(zr, cmap="viridis", vmin=np.nanmin(gt), vmax=vmax_z); ax[0, 2].set_title(f"Híbrido robusto · RMSE {rm(er):.1f}")
    fig.colorbar(im, ax=ax[0, :3], shrink=0.8, label="altura (unid. do GT)")
    d = er - eb
    lim = np.nanpercentile(np.abs(d), 99.5)
    im = ax[0, 3].imshow(d, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[0, 3].set_title("|erro| robusto − |erro| atual"); fig.colorbar(im, ax=ax[0, 3], shrink=0.8)
    im = ax[1, 0].imshow(eb, cmap="magma", vmin=0, vmax=vmax_e); ax[1, 0].set_title("|erro| híbrido atual")
    ax[1, 1].imshow(er, cmap="magma", vmin=0, vmax=vmax_e); ax[1, 1].set_title("|erro| híbrido robusto")
    fig.colorbar(im, ax=ax[1, :2], shrink=0.8, label="|erro| (unid. do GT)")
    for k, (f, nome) in enumerate(((fG, "fator final das inclinações (EF)"),
                                   (fZ, "fator final das âncoras (EM)"))):
        a = ax[1, 2 + k]
        if f is None:
            a.text(0.5, 0.5, "família não repesada", ha="center", va="center", transform=a.transAxes)
        else:
            im = a.imshow(f, cmap="gray", vmin=0, vmax=1)
            fig.colorbar(im, ax=a, shrink=0.8)
        a.set_title(nome)
    fig.suptitle(titulo)
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(arq, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("salvo:", arq.relative_to(RAIZ))


def vertex_to_cell_np(v: np.ndarray) -> np.ndarray:
    return 0.25 * (v[:-1, :-1] + v[1:, :-1] + v[:-1, 1:] + v[1:, 1:])


def paineis() -> None:
    rot = rotulo(*CONGELADA)
    for ds in DEV + TESTE:
        rr = ultimo(OUT / ds / rot)
        if rr is not None:
            painel(f"{ds} · {rot}", AB.run_final(ds), rr, FIGS / f"{ds}.png")
    for nome in CENAS_PAINEL:
        rb = ultimo(OUT / "conjuntos" / nome / "base_reaval")
        rr = ultimo(OUT / "conjuntos" / nome / rot)
        if rb is not None and rr is not None:
            painel(f"{nome} · {rot}", rb, rr, FIGS / f"{nome}.png")


if __name__ == "__main__":
    main()
