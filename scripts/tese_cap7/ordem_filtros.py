"""Ordem e combinação dos filtros do indicador de foco (gaussiana × mediana).

Parte da configuração final (Ehints/<ds>/hibrida_uh1_hw0.3: laplaciano k9, gaussiana
σ = 3,5 seguida da mediana 5×5, ζ = 0,3) e varia só o pré-processamento do indicador:

  nome          ordem             σ     mediana
  G35_M5        gaussiana→mediana 3,5   5      (= final; run existente, não é refeito)
  G35_M3        gaussiana→mediana 3,5   3
  M5_G35        mediana→gaussiana 3,5   5
  M3_G35        mediana→gaussiana 3,5   3
  G35           só gaussiana      3,5   —
  M5            só mediana        —     5
  G25_M5 / M5_G25 / G25    idem com σ = 2,5
  G50_M5 / M5_G50 / G50    idem com σ = 5,0

Cada variante muda o multifocal, então é um run completo (hybrid.main).

Saída: data/results/tese_cap7_ordem_filtros/<ds>/<variante>/<run>/ e
scripts/tese_cap7/saida/ordem_filtros.csv.

Uso: python scripts/tese_cap7/ordem_filtros.py [-j 6] [--datasets d1,d2,d3,d4] [--so-coleta]
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablacao as AB  # noqa: E402

OUT = AB.RAIZ / "data" / "results" / "tese_cap7_ordem_filtros"

# nome -> (filter_order, smooth, smooth_sigma, spatial_median_filter, median_ksize)
VARIANTES = {
    "G35_M5": ("smooth_median", True, 3.5, True, 5),
    "G35_M3": ("smooth_median", True, 3.5, True, 3),
    "M5_G35": ("median_smooth", True, 3.5, True, 5),
    "M3_G35": ("median_smooth", True, 3.5, True, 3),
    "G35": ("smooth_median", True, 3.5, False, 5),
    "M5": ("smooth_median", False, 3.5, True, 5),
    "G25_M5": ("smooth_median", True, 2.5, True, 5),
    "M5_G25": ("median_smooth", True, 2.5, True, 5),
    "G25": ("smooth_median", True, 2.5, False, 5),
    "G50_M5": ("smooth_median", True, 5.0, True, 5),
    "M5_G50": ("median_smooth", True, 5.0, True, 5),
    "G50": ("smooth_median", True, 5.0, False, 5),
}
FINAL = "G35_M5"


def run_final(ds: str) -> Path:
    """Final de Ehints (σ 3,5 + mediana), base deste teste."""
    rd = AB.ultimo(AB.SWEEP / "Ehints" / ds / "hibrida_uh1_hw0.3")
    assert rd is not None, ds
    return rd


def params(ds: str, nome: str) -> dict:
    p = yaml.safe_load((run_final(ds) / "parameters.yaml").read_text())
    p.pop("rerun", None)
    ordem, smooth, sigma, med, k = VARIANTES[nome]
    pre = p["multifocus"]["focus_measure"]["preprocessing"]
    # a final tem de bater com o que a variante assume
    assert (pre["smooth"], pre["smooth_sigma"], pre["spatial_median_filter"], pre["median_ksize"],
            pre.get("smooth_mode", "gaussian")) == (True, 3.5, True, 5, "gaussian"), (ds, pre)
    pre.update(filter_order=ordem, smooth=smooth, smooth_sigma=sigma,
               spatial_median_filter=med, median_ksize=k)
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
    import os
    import subprocess

    env = dict(os.environ, MPLBACKEND="Agg")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(threads)
    cmd = [sys.executable, "-m", "hybrid_stereo_method.hybrid.main", "--param_file", str(cfg)]
    with open(pasta / "_run.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=AB.RAIZ, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and AB.ultimo(pasta) is not None
    return f"{ds}/{nome}: {'ok' if ok else f'FALHOU (rc={rc}, ver {pasta}/_run.log)'}"


def coleta(dss) -> list[dict]:
    linhas = []
    for ds in dss:
        for nome in VARIANTES:
            rd = run_final(ds) if nome == FINAL else AB.ultimo(OUT / ds / nome)
            if rd is None:
                print(f"{ds} {nome}: sem run")
                continue
            m = json.loads((rd / "evaluation" / "metrics.json").read_text())
            fs = m["focus_selection"]
            linhas.append({"dataset": ds, "variante": nome, **AB.metricas(rd),
                           "foco_err_med": fs["median_err_frames"],
                           "foco_1quadro_pct": fs["within_1_frame_pct"]})
    AB.SAIDA.mkdir(parents=True, exist_ok=True)
    with open(AB.SAIDA / "ordem_filtros.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    for r in linhas:
        print(f"{r['dataset']} {r['variante']:7s} r={r['r_syn']:.4f} nrmse={r['nrmse_syn']:.4f} "
              f"r_em={r['r_em']:.4f} foco={r['foco_err_med']:.2f}/{r['foco_1quadro_pct']:.1f}%")
    return linhas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--datasets", default=",".join(AB.DSS))
    ap.add_argument("--so-coleta", action="store_true")
    a = ap.parse_args()
    dss = a.datasets.split(",")
    if not a.so_coleta:
        tarefas = [(ds, n) for ds in dss for n in VARIANTES if n != FINAL]
        with ThreadPoolExecutor(a.j) as ex:
            for f in as_completed([ex.submit(executar, ds, n, a.threads) for ds, n in tarefas]):
                print(f.result(), flush=True)
    coleta(dss)


if __name__ == "__main__":
    main()
