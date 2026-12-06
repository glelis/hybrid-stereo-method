"""Coleta as métricas dos runs dos conjuntos sintéticos (uma linha por conjunto e cfg).

Pode ser rodada a qualquer momento, também sobre resultados parciais: runs ausentes vão
para saida/faltando.txt (linhas "<conjunto>/<cfg>") e ficam fora do CSV.

Uso: python scripts/tese_cap7/conjuntos/coleta.py
"""
from __future__ import annotations

import csv
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import coleta_metricas as CM  # noqa: E402
import rodar  # noqa: E402
from catalogo import unicos  # noqa: E402
from registrar import carregar  # noqa: E402

SAIDA = Path(__file__).resolve().parent / "saida"
CFGS = ("final", "ef_only")


def faixa_escala(rd: Path) -> int | None:
    """Linhas de escala excluídas pela avaliação (meta.scale_band_rows do metrics.json); 38 no tamanho padrão."""
    try:
        return json.loads((Path(rd) / "evaluation" / "metrics.json").read_text())["meta"]["scale_band_rows"]
    except (OSError, ValueError, KeyError):
        return None


def coletar(reg: dict | None = None, res: Path = rodar.RES, saida: Path = SAIDA,
            run_dir=rodar.run_dir, metricas=CM.metricas_run) -> list[dict]:
    """Linhas de métricas dos runs existentes; grava conjuntos_metricas.csv e faltando.txt."""
    reg = carregar() if reg is None else reg
    saida = Path(saida)
    linhas: list[dict] = []
    faltando: list[str] = []
    for c in unicos():
        nome = c.nome()
        ent = reg.get(nome)
        for cfg in CFGS:
            rd = run_dir(nome, cfg) if ent else None
            if rd is None:
                faltando.append(f"{nome}/{cfg}")
                continue
            z0, z1 = ent["z_faixa"]
            zf = z1 - z0
            try:
                m = metricas(rd)
            except (OSError, ValueError) as e:  # metrics.json ausente/truncado (JSONDecodeError é ValueError)
                faltando.append(f"{nome}/{cfg}  # incompleto: {type(e).__name__}: {e}")
                print(f"AVISO: {nome}/{cfg}: run incompleto ({type(e).__name__}: {e})", file=sys.stderr)
                continue
            l = {"conjunto": nome, "cfg": cfg, **dataclasses.asdict(c),
                 "grupos": ",".join(ent["grupos"]), "z_faixa_mm": zf,
                 "scale_band_rows": faixa_escala(rd), **m}
            l["rmse_syn_norm"] = m["rmse_syn_gt"] / zf
            l["rmse_em_norm"] = m["rmse_em_gt"] / zf
            linhas.append(l)
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "faltando.txt").write_text("\n".join(faltando) + ("\n" if faltando else ""))
    cols = list(dict.fromkeys(k for l in linhas for k in l))
    with open(saida / "conjuntos_metricas.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(linhas)
    return linhas


def main() -> None:
    linhas = coletar()
    falt = (SAIDA / "faltando.txt").read_text().splitlines()
    print(f"{len(linhas)} linhas em {SAIDA / 'conjuntos_metricas.csv'}; {len(falt)} faltando")


if __name__ == "__main__":
    main()
