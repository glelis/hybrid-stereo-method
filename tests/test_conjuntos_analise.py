"""Testes da análise dos conjuntos (scripts/tese_cap7/conjuntos/analise.py)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts/tese_cap7/conjuntos"))
import analise  # noqa: E402
from catalogo import unicos  # noqa: E402


def test_diferenca_constante():
    r = analise.estatistica_pareada(np.full(10, 3.0), np.full(10, 2.0))
    assert r["media_dif"] == pytest.approx(1.0)
    assert r["ic95_inf"] == pytest.approx(1.0) and r["ic95_sup"] == pytest.approx(1.0)
    assert r["p"] < 0.01 and r["n"] == 10


def test_amostras_iguais():
    a = np.arange(5.0)
    r = analise.estatistica_pareada(a, a.copy())
    assert r["media_dif"] == 0 and r["p"] == 1.0


def _csv(path, descartar=()):
    rng = np.random.default_rng(0)
    cols = ["conjunto", "cfg", "cena", "z_faixa_mm", "gt_std", "rmse_syn_gt", "rmse_em_gt", "ang_media_graus", "ganho_rmse"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c in unicos():
            if c.nome() in descartar:
                continue
            for cfg in ("final", "ef_only"):
                w.writerow({"conjunto": c.nome(), "cfg": cfg, "cena": c.cena, "z_faixa_mm": 100.0, "gt_std": 1000.0,
                            "rmse_syn_gt": rng.uniform(1, 3) + (cfg == "ef_only"),
                            "rmse_em_gt": rng.uniform(3, 5), "ang_media_graus": rng.uniform(5, 10),
                            "ganho_rmse": rng.uniform(0, 1)})


def test_analise_completa(tmp_path):
    _csv(tmp_path / "m.csv")
    r = analise.analisar(tmp_path / "m.csv", tmp_path / "out")
    assert len(list((tmp_path / "out").glob("fig_*.pdf"))) == 5
    assert len(r["cenas"]) == 7
    assert {l["linha"] for l in r["replicas"]} >= {"EM", "EF", "Híbrido", "Híbrido - EM", "Híbrido - EF"}
    assert next(l for l in r["replicas"] if l["linha"] == "EM")["n"] == 10


def test_analise_parcial_pula_com_aviso(tmp_path):
    ausente = [c.nome() for c in unicos() if c.cena == "F" and c.seed in (3, 4)]
    _csv(tmp_path / "m.csv", descartar=ausente)
    with pytest.warns(UserWarning, match="ausente"):
        r = analise.analisar(tmp_path / "m.csv", tmp_path / "out")
    assert next(l for l in r["replicas"] if l["linha"] == "EM")["n"] == 8
