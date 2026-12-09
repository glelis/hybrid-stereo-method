"""Etapa F: runs do cap. 7 com a configuração de 02/12/2026.

Configuração (código 7e0eb0c): laplaciano k9, só gaussiana σ = 2,5 (sem mediana),
interpolação quadrática das imagens refocadas, W^em = agudeza × c1, ζ = 0,3,
Z^syn inicial = Z^em. Mesma estrutura de pastas do sweep v2 (sweep_v2/F/<ds>/<cfg>/),
para que coleta_metricas.py, figuras.py, figuras_resultados.py e ablacao.py só
troquem o nome da etapa:

  hibrida_uh1_hw0.3        final (link para o run G25_quad_ini de config_nova.py)
  hibrida_uh0_initzero     integração sem âncoras (rerun da integração)
  hibrida_uh1_hw<ζ>        curva de ζ (reruns da integração)
  base_uh1_hw0.3           W^em só com a agudeza relativa (run completo)
  hibrida_ponderada_uh1_hw0.3  suavização pela média ponderada por W^2 (run completo)

Uso: python scripts/tese_cap7/etapa_F.py [-j 8] [--datasets d1,d2,d3,d4]
"""

from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablacao as AB  # noqa: E402

ETAPA = AB.SWEEP / "F"
FONTE_FINAL = AB.RAIZ / "data" / "results" / "tese_cap7_config_nova"
ZETAS = ("0.03", "0.1", "0.2", "0.5", "1", "2", "5")


def final_origem(ds: str) -> Path:
    rd = AB.ultimo(FONTE_FINAL / ds / "G25_quad_ini")
    assert rd is not None, ds
    return rd


def liga_final(ds: str) -> Path:
    src = final_origem(ds)
    dst = ETAPA / ds / "hibrida_uh1_hw0.3" / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.symlink(src, dst)
    return dst


def params_final(ds: str) -> dict:
    p = yaml.safe_load((final_origem(ds) / "parameters.yaml").read_text())
    p.pop("rerun", None)
    return p


def specs(ds: str) -> list[tuple[str, str, dict]]:
    """(cfg, modo, parâmetros); modo = full | integration."""
    base = params_final(ds)
    out = []
    p = copy.deepcopy(base)
    p["hybrid"]["integration"].update(use_hints=False, initial_method="zero")
    out.append(("hibrida_uh0_initzero", "integration", p))
    for z in ZETAS:
        p = copy.deepcopy(base)
        p["hybrid"]["integration"]["hints_weight"] = float(z)
        out.append((f"hibrida_uh1_hw{z}", "integration", p))
    p = copy.deepcopy(base)
    p["multifocus"]["confidence"]["method"] = "sharpness"
    out.append(("base_uh1_hw0.3", "full", p))
    p = copy.deepcopy(base)
    p["multifocus"]["focus_measure"]["preprocessing"]["smooth_mode"] = "weighted_gaussian"
    out.append(("hibrida_ponderada_uh1_hw0.3", "full", p))
    return out


def executar(ds: str, cfg: str, modo: str, p: dict, threads: int) -> str:
    pasta = ETAPA / ds / cfg
    if AB.ultimo(pasta) is not None:
        return f"{ds}/{cfg}: já feito"
    pasta.mkdir(parents=True, exist_ok=True)
    p = copy.deepcopy(p)
    p["experiment"]["paths"]["output"] = str(pasta)
    arq = pasta / "config.yaml"
    arq.write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True))
    if modo == "full":
        cmd = [sys.executable, "-m", "hybrid_stereo_method.hybrid.main", "--param_file", str(arq)]
    else:
        cmd = [sys.executable, "-m", "hybrid_stereo_method.hybrid.rerun", "--source_run",
               str(final_origem(ds)), "--from_stage", modo, "--param_file", str(arq)]
    env = dict(os.environ, MPLBACKEND="Agg")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(threads)
    with open(pasta / "_run.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=AB.RAIZ, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and AB.ultimo(pasta) is not None
    return f"{ds}/{cfg}: {'ok' if ok else f'FALHOU (rc={rc}, ver {pasta}/_run.log)'}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--datasets", default=",".join(AB.DSS))
    a = ap.parse_args()
    dss = a.datasets.split(",")
    for ds in dss:
        liga_final(ds)
    tarefas = [(ds, *s) for ds in dss for s in specs(ds)]
    # runs completos primeiro (mais longos)
    tarefas.sort(key=lambda t: t[2] != "full")
    with ThreadPoolExecutor(a.j) as ex:
        for f in as_completed([ex.submit(executar, ds, c, m, p, a.threads) for ds, c, m, p in tarefas]):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
