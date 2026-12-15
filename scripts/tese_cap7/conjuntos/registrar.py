"""Calibra (pixel_size, sy) os conjuntos sintéticos e os registra em YAML.

Uso:
    python scripts/tese_cap7/conjuntos/registrar.py --nomes n1,n2
    python scripts/tese_cap7/conjuntos/registrar.py --todos   # unicos() completos em DEST

Os nomes são relativos a DEST e podem ter subpasta (ex.: _verif-d1/<nome>); a chave
do YAML é o nome como dado. Entradas existentes são atualizadas, as demais preservadas.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import fields
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from catalogo import Conjunto, amostragem_etapa0, catalogo, unicos  # noqa: E402
from gerar import DEST, completo  # noqa: E402
from hybrid_stereo_method.evaluation.calibration import calibrate  # noqa: E402

RAIZ = Path(__file__).resolve().parents[3]
SAIDA = RAIZ / "configs/conjuntos_gen/datasets.yaml"
INPUT = "data/raw/datasets/hybrid/gen"
CABECALHO = (
    "# Registro dos conjuntos sintéticos (gerado por scripts/tese_cap7/conjuntos/registrar.py).\n"
    "# pixel_size e sy medidos com hybrid_stereo_method.evaluation.calibration.calibrate;\n"
    "# pixel_size null = calibração falhou (ver campo erro). sy = -1 em todos os conjuntos do Stolfi.\n"
)


def info_conjunto(nome: str, dest: Path = DEST) -> dict:
    """grupos e z_faixa do conjunto cujo nome() é o último componente de `nome`."""
    base = Path(nome).name
    c = next((x for x in unicos() + amostragem_etapa0() if x.nome() == base), None)
    if c is None:
        meta = json.loads((Path(dest) / nome / "conjunto.json").read_text())
        c = Conjunto(**{f.name: meta[f.name] for f in fields(Conjunto) if f.name in meta})
    grupos = sorted({g for g, x in catalogo() if x == c})
    return {"grupos": grupos, "z_faixa": list(c.z_faixa())}


def carregar(saida: Path = SAIDA) -> dict[str, dict]:
    saida = Path(saida)
    if not saida.exists():
        return {}
    return yaml.safe_load(saida.read_text()) or {}


def _calibra(nome: str, calib, dest: Path) -> dict:
    try:
        with tempfile.TemporaryDirectory(prefix="calibrate_") as workdir:
            rel = calib(str(Path(dest) / nome), workdir)
        ps = float(rel["pixel_size"]["pixel_size"])
        sy = int(rel["sign_gt"]["sy"])
    except Exception as e:  # noqa: BLE001 - qualquer falha vira entrada com erro
        return {"pixel_size": None, "sy": None, "erro": f"{type(e).__name__}: {e}"}
    if not math.isfinite(ps):
        return {"pixel_size": None, "sy": sy, "erro": f"pixel_size inválido ({ps})"}
    return {"pixel_size": round(ps, 2), "sy": sy}


def registrar(nomes: list[str], calib=calibrate, saida: Path = SAIDA,
              dest: Path = DEST) -> dict[str, dict]:
    """Calibra cada nome e grava/atualiza `saida`; devolve as entradas registradas."""
    saida = Path(saida)
    todos = carregar(saida)
    novos: dict[str, dict] = {}
    for nome in nomes:
        e = {"input": INPUT, "data_folder": nome} | _calibra(nome, calib, dest) | info_conjunto(nome, dest)
        if e["pixel_size"] is None:
            print(f"AVISO: {nome}: pixel_size indisponível ({e['erro']})")
        if e["sy"] is not None and e["sy"] != -1:
            print(f"AVISO: {nome}: sy = {e['sy']} (esperado -1)")
        novos[nome] = todos[nome] = e
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(CABECALHO + yaml.safe_dump(todos, sort_keys=False, allow_unicode=True))
    return novos


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--nomes", help="nomes separados por vírgula (relativos a DEST)")
    g.add_argument("--todos", action="store_true", help="todos os unicos() completos em DEST")
    a = p.parse_args()
    if a.todos:
        nomes = [c.nome() for c in unicos() if completo(DEST / c.nome(), c)]
    else:
        nomes = [n for n in a.nomes.split(",") if n]
    r = registrar(nomes)
    print(f"{len(r)} conjuntos registrados em {SAIDA}")


if __name__ == "__main__":
    main()
