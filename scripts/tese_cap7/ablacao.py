"""Ablação da configuração final (etapa F, código 7e0eb0c, ζ = 0,3) para o cap. 7 da tese.

Cada variante desliga UM componente da sinergia e mantém todo o resto igual à
configuração final (sweep_v2/<ETAPA>/<ds>/hibrida_uh1_hw0.3):

  final            referência (run existente do sweep v2, não é refeito)
  sem_refoco       EF sobre o quadro central de cada luz (sem imagens refocadas), ζ = 0,3
  sem_refoco_ef    idem, integração sem âncoras (ζ = 0)
  refoco_por_luz   cada luz refocada pelo seu próprio máximo de foco (hybrid.refocus = per_light)
  wef_residuo      W^ef só com o fator do resíduo (sem rotacional)
  wef_rotacional   W^ef só com o fator do rotacional (sem resíduo)
  wef_constante    W^ef constante, igual à média de W^ef final do conjunto
  wem_agudeza      W^em só com a agudeza relativa (sem c1)  (run existente: <ETAPA> base_uh1_hw0.3)
  wem_constante    W^em constante, igual à média de W^em final do conjunto

As variantes "constante" e "sem_refoco" usam uma pasta-fonte sintética (cópia leve do
run final com o arquivo trocado) e o rerun do pacote a partir do estágio adequado, de
modo que nada em src/ precisa mudar.

Saída: data/results/tese_cap7_ablacao_F/<ds>/<variante>/<run>/ e
scripts/tese_cap7/saida/ablacao_cap7.csv.

Uso: python scripts/tese_cap7/ablacao.py [-j 6] [--datasets d1,d2,d3,d4] [--so-coleta]
"""

from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from hybrid_stereo_method.infrastructure.io.image_io import (
    convert_image_array_to_fni,
    read_fni_to_image_array,
    read_images,
)

RAIZ = Path(__file__).resolve().parents[2]
SWEEP = RAIZ / "data" / "results" / "sweep_v2"
# Etapa da configuração final. "F" (02/12/2026: σ 2,5 sem mediana, interpolação
# quadrática, Z^syn inicial = Z^em); a ablação anterior (Ehints, σ 3,5 + mediana)
# está em data/results/tese_cap7_ablacao/.
ETAPA = "F"
OUT = RAIZ / "data" / "results" / "tese_cap7_ablacao_F"
SAIDA = Path(__file__).resolve().parent / "saida"
DADOS = RAIZ / "data" / "raw" / "datasets" / "hybrid"
DSS = ("d1", "d2", "d3", "d4")
ZETA = 0.3


def ultimo(pasta: Path) -> Path | None:
    hits = sorted(glob.glob(str(pasta / "2*" / "evaluation" / "metrics.json")))
    return Path(hits[-1]).parent.parent if hits else None


def run_final(ds: str) -> Path:
    rd = ultimo(SWEEP / ETAPA / ds / "hibrida_uh1_hw0.3")
    assert rd is not None, ds
    return rd


def run_fonte(ds: str) -> Path:
    """Run completo (estágio E) que gerou o multifocal e o fotométrico do final."""
    return Path(os.path.realpath(run_final(ds) / "multifocus_stereo")).parent


def params_base(ds: str) -> dict:
    p = yaml.safe_load((run_final(ds) / "parameters.yaml").read_text())
    p.pop("rerun", None)
    p["hybrid"]["integration"]["hints_weight"] = ZETA
    p["hybrid"]["integration"]["use_hints"] = True
    return p


# ------------------------------------------------------------------ pastas-fonte sintéticas


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.symlink(src, dst)


def fonte_sem_refoco(ds: str) -> Path:
    """multifocus_stereo/<luz>/sMos.npy = quadro central da pilha de cada luz."""
    fonte = run_fonte(ds)
    dst = OUT / "_fontes" / ds / "sem_refoco"
    mf = dst / "multifocus_stereo"
    if (dst / "parameters.yaml").exists():
        return dst
    mf.mkdir(parents=True, exist_ok=True)
    p = yaml.safe_load((fonte / "parameters.yaml").read_text())
    zfs = [f"zf{z:08.4f}" for z in p["multifocus"]["parameters"]["z_foc"]]
    _link(fonte / "multifocus_stereo" / "average", mf / "average")
    pasta = DADOS / p["experiment"]["paths"]["data_folder"]
    for luz in sorted(pasta.glob("L0*")):
        quadros = sorted(q for q in luz.glob("zf*") if any(q.name.startswith(z) for z in zfs))
        central = quadros[len(quadros) // 2]
        img = np.asarray(read_images([str(central / "sVal.png")], info=False)[0])
        (mf / luz.name).mkdir(exist_ok=True)
        np.save(mf / luz.name / "sMos.npy", img.astype(np.float32))
        (mf / luz.name / "quadro_central.txt").write_text(central.name + "\n")
    (dst / "parameters.yaml").write_text((fonte / "parameters.yaml").read_text())
    return dst


def fonte_wef_constante(ds: str) -> Path:
    fin = run_final(ds)
    dst = OUT / "_fontes" / ds / "wef_constante"
    if (dst / "parameters.yaml").exists():
        return dst
    ps = dst / "photometric_stereo"
    ps.mkdir(parents=True, exist_ok=True)
    src_ps = Path(os.path.realpath(fin / "photometric_stereo"))
    for f in src_ps.iterdir():
        if f.name != "confidence_map.npy":
            _link(f, ps / f.name)
    w = np.load(src_ps / "confidence_map.npy")
    np.save(ps / "confidence_map.npy", np.full_like(w, float(np.nanmean(w))))
    _link(Path(os.path.realpath(fin / "multifocus_stereo")), dst / "multifocus_stereo")
    (dst / "parameters.yaml").write_text((run_fonte(ds) / "parameters.yaml").read_text())
    return dst


def fonte_wem_constante(ds: str) -> Path:
    fin = run_final(ds)
    dst = OUT / "_fontes" / ds / "wem_constante"
    if (dst / "parameters.yaml").exists():
        return dst
    src_mf = Path(os.path.realpath(fin / "multifocus_stereo"))
    mf = dst / "multifocus_stereo"
    (mf / "average").mkdir(parents=True, exist_ok=True)
    for f in src_mf.iterdir():
        if f.name != "average":
            _link(f, mf / f.name)
    for f in (src_mf / "average").iterdir():
        if f.name != "zMos_with_confidence.fni":
            _link(f, mf / "average" / f.name)
    zc = read_fni_to_image_array(src_mf / "average" / "zMos_with_confidence.fni")
    zc = np.array(zc, dtype=np.float64)
    zc[..., 1] = float(np.mean(zc[..., 1]))
    convert_image_array_to_fni(zc, mf / "average" / "zMos_with_confidence.fni")
    _link(Path(os.path.realpath(fin / "photometric_stereo")), dst / "photometric_stereo")
    (dst / "parameters.yaml").write_text((run_fonte(ds) / "parameters.yaml").read_text())
    return dst


# ------------------------------------------------------------------ especificações


def specs(ds: str) -> list[dict]:
    base = params_base(ds)

    def com(**mud) -> dict:
        p = copy.deepcopy(base)
        for chave, v in mud.items():
            d = p
            *ks, k = chave.split("__")
            for kk in ks:
                d = d[kk]
            d[k] = v
        return p

    return [
        {"nome": "sem_refoco", "modo": "photometric", "fonte": fonte_sem_refoco, "p": com()},
        {"nome": "sem_refoco_ef", "modo": "photometric", "fonte": fonte_sem_refoco,
         "p": com(hybrid__integration__use_hints=False, hybrid__integration__initial_method="zero")},
        {"nome": "refoco_por_luz", "modo": "full", "fonte": None, "p": com(hybrid__refocus="per_light")},
        {"nome": "wef_residuo", "modo": "photometric", "fonte": lambda d: run_fonte(d),
         "p": com(photometric__confidence__method="residual")},
        {"nome": "wef_rotacional", "modo": "photometric", "fonte": lambda d: run_fonte(d),
         "p": com(photometric__confidence__method="curl")},
        {"nome": "wef_constante", "modo": "integration", "fonte": fonte_wef_constante, "p": com()},
        {"nome": "wem_constante", "modo": "integration", "fonte": fonte_wem_constante, "p": com()},
    ]


def executar(ds: str, s: dict, threads: int) -> str:
    pasta = OUT / ds / s["nome"]
    if ultimo(pasta) is not None:
        return f"{ds}/{s['nome']}: já feito"
    pasta.mkdir(parents=True, exist_ok=True)
    p = s["p"]
    p["experiment"]["paths"]["output"] = str(pasta)
    cfg = pasta / "config.yaml"
    cfg.write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True))
    if s["modo"] == "full":
        cmd = [sys.executable, "-m", "hybrid_stereo_method.hybrid.main", "--param_file", str(cfg)]
    else:
        fonte = s["fonte"](ds)
        cmd = [sys.executable, "-m", "hybrid_stereo_method.hybrid.rerun", "--source_run", str(fonte),
               "--from_stage", s["modo"], "--param_file", str(cfg)]
    env = dict(os.environ, MPLBACKEND="Agg")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(threads)
    with open(pasta / "_run.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=RAIZ, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and ultimo(pasta) is not None
    return f"{ds}/{s['nome']}: {'ok' if ok else f'FALHOU (rc={rc}, ver {pasta}/_run.log)'}"


# ------------------------------------------------------------------ coleta


def metricas(rd: Path) -> dict:
    m = json.loads((rd / "evaluation" / "metrics.json").read_text())
    h, mf, nr, mo = (m["integration_height_object"], m["multifocus_depth_object"],
                     m["photometric_normals"], m["mosaics"])
    win = nr[nr["winning_orientation"]]
    return {
        "r_syn": h["pearson_r"], "nrmse_syn": h["rmse_affine"] / h["gt_std"],
        "r_em": mf["pearson_r"], "nrmse_em": mf["rmse_affine"] / mf["gt_std"],
        "ang_media": win["mean_deg"], "ang_mediana": win["median_deg"], "ang_p95": win["p95_deg"],
        "normais_validas": nr["valid_fraction"],
        "psnr_media": mo.get("psnr_mean"), "ssim_media": mo.get("ssim_mean"),
        "run": str(rd.relative_to(RAIZ)),
    }


def coleta(dss) -> None:
    linhas = []
    for ds in dss:
        fontes = {
            "final": run_final(ds),
            "ef_sem_ancoras": ultimo(SWEEP / ETAPA / ds / "hibrida_uh0_initzero"),
            "wem_agudeza": ultimo(SWEEP / ETAPA / ds / "base_uh1_hw0.3"),
        }
        for s in ("sem_refoco", "sem_refoco_ef", "refoco_por_luz", "wef_residuo",
                  "wef_rotacional", "wef_constante", "wem_constante"):
            fontes[s] = ultimo(OUT / ds / s)
        for nome, rd in fontes.items():
            if rd is None:
                print(f"{ds} {nome}: sem run")
                continue
            linhas.append({"dataset": ds, "variante": nome, **metricas(rd)})
    SAIDA.mkdir(parents=True, exist_ok=True)
    with open(SAIDA / "ablacao_cap7.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    for r in linhas:
        print(f"{r['dataset']} {r['variante']:15s} r={r['r_syn']:.4f} nrmse={r['nrmse_syn']:.3f} "
              f"ang={r['ang_media']:.2f}/{r['ang_p95']:.2f} val={r['normais_validas']:.3f} "
              f"psnr={r['psnr_media'] or float('nan'):.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--datasets", default=",".join(DSS))
    ap.add_argument("--so-coleta", action="store_true")
    ap.add_argument("--regioes", action="store_true")
    a = ap.parse_args()
    dss = a.datasets.split(",")
    if not a.so_coleta:
        tarefas = [(ds, s) for ds in dss for s in specs(ds)]
        # as fontes sintéticas são criadas aqui, em série, antes do paralelismo
        for ds, s in tarefas:
            if s["fonte"] is not None and ultimo(OUT / ds / s["nome"]) is None:
                s["fonte"](ds)
        with ThreadPoolExecutor(a.j) as ex:
            futs = [ex.submit(executar, ds, s, a.threads) for ds, s in tarefas]
            for f in as_completed(futs):
                print(f.result(), flush=True)
    coleta(dss)
    if a.regioes:
        regioes_ablacao([d for d in dss if d != "d4"])



def regioes_ablacao(dss=("d1", "d2", "d3")) -> None:
    """RMSE (unid. de cena) por região — descontinuidades × interior — para cada variante.

    Usa a mesma máscara e a mesma escala do figuras.regioes(), para que os números sejam
    comparáveis com os da seção de erro por região.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import figuras as F

    linhas = []
    for ds in dss:
        b = F.banda(ds)
        gt = F.gt_altura(ds)
        a, c = F.escala_gt(ds, b)
        zref = F.gt_em_cena(gt, a, c)
        m = F.mascara_descont(ds, b)
        fontes = {"final": run_final(ds),
                  "ef_sem_ancoras": ultimo(SWEEP / ETAPA / ds / "hibrida_uh0_initzero"),
                  "wem_agudeza": ultimo(SWEEP / ETAPA / ds / "base_uh1_hw0.3")}
        for s in ("sem_refoco", "sem_refoco_ef", "refoco_por_luz", "wef_residuo",
                  "wef_rotacional", "wef_constante", "wem_constante"):
            fontes[s] = ultimo(OUT / ds / s)
        for nome, rd in fontes.items():
            if rd is None:
                continue
            e = F.alinhado_em_cena(F.altura_final(rd, b), gt, a, c) - zref
            linhas.append({"dataset": ds, "variante": nome,
                           "rmse_total": float(np.sqrt(np.nanmean(e ** 2))),
                           "rmse_descont": float(np.sqrt(np.nanmean(e[m] ** 2))),
                           "rmse_interior": float(np.sqrt(np.nanmean(e[~m] ** 2)))})
    with open(SAIDA / "ablacao_regioes_cap7.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    for r in linhas:
        print(f"{r['dataset']} {r['variante']:15s} total={r['rmse_total']:6.2f} "
              f"descont={r['rmse_descont']:6.2f} interior={r['rmse_interior']:6.2f}")


if __name__ == "__main__":
    main()
