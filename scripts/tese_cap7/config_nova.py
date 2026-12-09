"""Validação da configuração de 02/12/2026 sobre a final do cap. 7.

Parte da final (Ehints/<ds>/hibrida_uh1_hw0.3) e aplica, em passos:

  G25           só gaussiana σ = 2,5 (run existente de ordem_filtros.py)
  G25_quad      + interpolação quadrática das imagens refocadas
  G25_quad_ini  + estimativa inicial Z^syn = Z^em (initial_method: hints) = config nova

Saída: data/results/tese_cap7_config_nova/<ds>/<variante>/<run>/ e
scripts/tese_cap7/saida/config_nova.csv.

Uso: python scripts/tese_cap7/config_nova.py [-j 8] [--datasets d1,d2,d3,d4] [--so-coleta]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablacao as AB  # noqa: E402
import ordem_filtros as OF  # noqa: E402

OUT = AB.RAIZ / "data" / "results" / "tese_cap7_config_nova"
VARIANTES = {
    "G25_quad": {"interpolation": "quadratic_interpolation", "initial_method": "zero"},
    "G25_quad_ini": {"interpolation": "quadratic_interpolation", "initial_method": "hints"},
    # σ um pouco maior, ainda sem mediana (a mediana compensa?)
    "G30_quad_ini": {"interpolation": "quadratic_interpolation", "initial_method": "hints", "sigma": 3.0},
    "G35_quad_ini": {"interpolation": "quadratic_interpolation", "initial_method": "hints", "sigma": 3.5},
    "G40_quad_ini": {"interpolation": "quadratic_interpolation", "initial_method": "hints", "sigma": 4.0},
}


def params(ds: str, nome: str) -> dict:
    p = OF.params(ds, "G25")
    v = VARIANTES[nome]
    p["multifocus"]["parameters"]["interpolation"] = v["interpolation"]
    p["hybrid"]["integration"]["initial_method"] = v["initial_method"]
    if "sigma" in v:
        p["multifocus"]["focus_measure"]["preprocessing"]["smooth_sigma"] = v["sigma"]
    return p


def executar(ds: str, nome: str, threads: int) -> str:
    pasta = OUT / ds / nome
    if AB.ultimo(pasta) is not None:
        return f"{ds}/{nome}: já feito"
    pasta.mkdir(parents=True, exist_ok=True)
    p = params(ds, nome)
    p["experiment"]["paths"]["output"] = str(pasta)
    cfg = pasta / "config.yaml"
    cfg.write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True))
    env = dict(os.environ, MPLBACKEND="Agg")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(threads)
    cmd = [sys.executable, "-m", "hybrid_stereo_method.hybrid.main", "--param_file", str(cfg)]
    with open(pasta / "_run.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=AB.RAIZ, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and AB.ultimo(pasta) is not None
    return f"{ds}/{nome}: {'ok' if ok else f'FALHOU (rc={rc}, ver {pasta}/_run.log)'}"


def coleta(dss) -> None:
    linhas = []
    for ds in dss:
        fontes = {"final": AB.run_final(ds), "G25": AB.ultimo(OF.OUT / ds / "G25")}
        fontes.update({n: AB.ultimo(OUT / ds / n) for n in VARIANTES})
        for nome, rd in fontes.items():
            if rd is None:
                print(f"{ds} {nome}: sem run")
                continue
            m = json.loads((rd / "evaluation" / "metrics.json").read_text())
            fs = m["focus_selection"]
            linhas.append({"dataset": ds, "variante": nome, **AB.metricas(rd),
                           "foco_err_med": fs["median_err_frames"],
                           "foco_1quadro_pct": fs["within_1_frame_pct"]})
    with open(AB.SAIDA / "config_nova.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    for r in linhas:
        print(f"{r['dataset']} {r['variante']:12s} r={r['r_syn']:.4f} nrmse={r['nrmse_syn']:.4f} "
              f"r_em={r['r_em']:.4f} ang={r['ang_media']:.2f} psnr={r['psnr_media'] or float('nan'):.1f} "
              f"ssim={r['ssim_media'] or float('nan'):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--datasets", default=",".join(AB.DSS))
    ap.add_argument("--so-coleta", action="store_true")
    a = ap.parse_args()
    dss = a.datasets.split(",")
    if not a.so_coleta:
        tarefas = [(ds, n) for ds in dss for n in VARIANTES]
        with ThreadPoolExecutor(a.j) as ex:
            for f in as_completed([ex.submit(executar, ds, n, a.threads) for ds, n in tarefas]):
                print(f.result(), flush=True)
    coleta(dss)


if __name__ == "__main__":
    main()
