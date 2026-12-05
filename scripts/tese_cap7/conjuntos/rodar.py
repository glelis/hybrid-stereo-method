"""Runs do pipeline nos conjuntos sintéticos: híbrido final e EF puro.

Configuração fixa = a do run final F do d1 (laplaciano k9, gaussiana σ 2,5, ζ = 0,3);
só mudam entrada, pasta de saída, pixel_size e sy de cada conjunto. O "ef_only" é um
rerun da integração (sem âncoras, Z inicial zero) a partir do run "final" do mesmo conjunto.

Uso: python scripts/tese_cap7/conjuntos/rodar.py [--nomes n1,n2 | --todos] [-j 6]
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ablacao as AB  # noqa: E402
from registrar import RAIZ, carregar  # noqa: E402

RES = RAIZ / "data/results/conjuntos_gen"
TEMPLATE = AB.SWEEP / "F" / "d1" / "hibrida_uh1_hw0.3"
ZETA = 0.3


def template() -> dict:
    """parameters.yaml do último run F do d1, sem a chave `rerun`."""
    rd = AB.ultimo(TEMPLATE)
    assert rd is not None, TEMPLATE
    p = yaml.safe_load((rd / "parameters.yaml").read_text())
    p.pop("rerun", None)
    return p


def pasta(nome: str, cfg: str) -> Path:
    return RES / nome / cfg


def run_dir(nome: str, cfg: str) -> Path | None:
    return AB.ultimo(pasta(nome, cfg))


def params(nome: str, ent: dict) -> dict:
    """Config final do conjunto: template com entrada, saída, pixel_size e sy trocados."""
    p = template()
    pa = p["experiment"]["paths"]
    pa["input"], pa["data_folder"] = ent["input"], ent["data_folder"]
    pa["output"] = str(pasta(nome, "final"))
    ig = p["hybrid"]["integration"]
    ig["pixel_size"] = ent["pixel_size"]
    # o sinal de sy é lido de slopes_scale[1] (hybrid/main.py); [0] fica como no template
    ig["slopes_scale"] = [ig["slopes_scale"][0], float(ent["sy"])]
    # z_foc do d1 divergiria das pastas zf* dos outros conjuntos: deduzir do dataset
    p["multifocus"]["parameters"]["z_foc"] = "auto"
    assert ig["hints_weight"] == ZETA, ig["hints_weight"]
    return p


def specs(nome: str, ent: dict | None = None) -> list[tuple[str, str, dict]]:
    """(cfg, modo, parâmetros); [] se faltar pixel_size ou sy (conjunto sem calibração)."""
    ent = carregar()[nome] if ent is None else ent
    faltam = [c for c in ("pixel_size", "sy") if ent.get(c) is None]
    if faltam:
        print(f"{nome}: pulado, sem {' e '.join(faltam)} calibrado", flush=True)
        return []
    p = params(nome, ent)
    p_ef = copy.deepcopy(p)
    p_ef["hybrid"]["integration"].update(use_hints=False, initial_method="zero")
    return [("final", "full", p), ("ef_only", "integration", p_ef)]


def executar(nome: str, cfg: str, modo: str, p: dict, threads: int) -> str:
    pst = pasta(nome, cfg)
    if AB.ultimo(pst) is not None:
        return f"{nome}/{cfg}: já feito"
    if modo == "full":
        cmd_base = [sys.executable, "-m", "hybrid_stereo_method.hybrid.main"]
    else:
        fonte = run_dir(nome, "final")
        if fonte is None:
            return f"{nome}/{cfg}: pulado, sem run final"
        cmd_base = [sys.executable, "-m", "hybrid_stereo_method.hybrid.rerun",
                    "--source_run", str(fonte), "--from_stage", modo]
    pst.mkdir(parents=True, exist_ok=True)
    p = copy.deepcopy(p)
    p["experiment"]["paths"]["output"] = str(pst)
    arq = pst / "config.yaml"
    arq.write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True))
    cmd = cmd_base + ["--param_file", str(arq)]
    env = dict(os.environ, MPLBACKEND="Agg")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(threads)
    with open(pst / "_run.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=RAIZ, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and AB.ultimo(pst) is not None
    return f"{nome}/{cfg}: {'ok' if ok else f'FALHOU (rc={rc}, ver {pst}/_run.log)'}"


def cadeia(nome: str, ent: dict, threads: int) -> list[str]:
    """final e depois ef_only do mesmo conjunto (o ef_only depende do final)."""
    return [executar(nome, c, m, p, threads) for c, m, p in specs(nome, ent)]


def rodar_todos(nomes: list[str], j: int = 6, threads: int = 1) -> None:
    reg = carregar()
    with ThreadPoolExecutor(j) as ex:
        fs = [ex.submit(cadeia, n, reg[n], threads) for n in nomes]
        for f in as_completed(fs):
            for linha in f.result():
                print(linha, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--nomes")
    g.add_argument("--todos", action="store_true")
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    nomes = list(carregar()) if a.todos else a.nomes.split(",")
    rodar_todos(nomes, a.j, a.threads)


if __name__ == "__main__":
    main()
