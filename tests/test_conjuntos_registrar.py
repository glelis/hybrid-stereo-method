"""Testes do registro dos conjuntos (scripts/tese_cap7/conjuntos/registrar.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts/tese_cap7/conjuntos"))

import registrar  # noqa: E402
from catalogo import Conjunto, catalogo  # noqa: E402

BASE = Conjunto().nome()
OUTRO = Conjunto(contraste=0.5).nome()


def _calib(ps=1.2345, sy=-1):
    def f(data_dir, workdir, results_dir=None):
        return {"pixel_size": {"pixel_size": ps}, "sign_gt": {"sy": sy}}
    return f


def test_registra_campos(tmp_path):
    saida = tmp_path / "d.yaml"
    r = registrar.registrar([BASE], calib=_calib(), saida=saida)
    e = r[BASE]
    assert e["pixel_size"] == 1.23 and e["sy"] == -1
    assert e["data_folder"] == BASE
    assert e["input"] == "data/raw/datasets/hybrid/gen"
    assert e["z_faixa"] == [20.0, 276.0]
    assert "base" in e["grupos"]
    assert registrar.carregar(saida)[BASE]["pixel_size"] == 1.23


def test_pixel_size_invalido(tmp_path, capsys):
    def calib(d, w, r=None):
        if Path(d).name == OUTRO:
            raise RuntimeError("sem GT")
        return {"pixel_size": {"pixel_size": float("nan")}, "sign_gt": {"sy": -1}}
    saida = tmp_path / "d.yaml"
    r = registrar.registrar([OUTRO, BASE], calib=calib, saida=saida)
    assert r[OUTRO]["pixel_size"] is None and "sem GT" in r[OUTRO]["erro"]
    assert r[BASE]["pixel_size"] is None and "erro" in r[BASE]
    assert "AVISO" in capsys.readouterr().out
    assert set(registrar.carregar(saida)) == {BASE, OUTRO}


def test_sy_diferente_avisa(tmp_path, capsys):
    registrar.registrar([BASE], calib=_calib(sy=1), saida=tmp_path / "d.yaml")
    assert "sy" in capsys.readouterr().out


def test_subpasta_e_preserva(tmp_path):
    saida = tmp_path / "d.yaml"
    sub = "_verif-d1/" + BASE
    registrar.registrar([BASE], calib=_calib(1.0), saida=saida)
    r = registrar.registrar([sub], calib=_calib(2.0), saida=saida)
    assert r[sub]["data_folder"] == sub and r[sub]["pixel_size"] == 2.0
    assert "base" in r[sub]["grupos"]
    todos = registrar.carregar(saida)
    assert todos[BASE]["pixel_size"] == 1.0 and sub in todos
    registrar.registrar([BASE], calib=_calib(3.0), saida=saida)
    assert registrar.carregar(saida)[BASE]["pixel_size"] == 3.0


def test_le_conjunto_json(tmp_path):
    c = Conjunto(cena="F", seed=3)
    pasta = tmp_path / c.nome()
    pasta.mkdir()
    (pasta / "conjunto.json").write_text(json.dumps({"cena": "F", "seed": 3, "nome": c.nome()}))
    info = registrar.info_conjunto(c.nome(), dest=tmp_path)
    assert info["z_faixa"] == [20.0, 70.0]
    assert "replica" in info["grupos"]
    desconhecido = tmp_path / "xx"
    desconhecido.mkdir()
    (desconhecido / "conjunto.json").write_text(json.dumps({"cena": "D", "contraste": 0.3}))
    assert registrar.info_conjunto("xx", dest=tmp_path)["grupos"] == []
