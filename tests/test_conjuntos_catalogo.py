"""Testes do catálogo declarativo de conjuntos (scripts/tese_cap7/conjuntos/catalogo.py)."""
from __future__ import annotations

import sys
from dataclasses import fields, replace
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts/tese_cap7/conjuntos"))

import catalogo  # noqa: E402
from catalogo import BASE, Conjunto  # noqa: E402

NIVEIS_C = (0.0, 0.25, 0.5, 1.0)
NIVEIS_G = (0.0, 0.25, 0.5, 0.9)


def _campos_diferentes(a, b):
    return [f.name for f in fields(Conjunto) if getattr(a, f.name) != getattr(b, f.name)]


def test_total_unicos():
    assert len(catalogo.unicos()) == 36


def test_curvas_um_fator():
    for grupo, c in catalogo.catalogo():
        if grupo in ("contraste", "gloss", "ambiente", "focos", "cena"):
            assert len(_campos_diferentes(c, BASE)) == 1, (grupo, c)
        elif grupo == "replica":
            if c.seed is None:  # réplica original == Conjunto(cena="F")
                continue
            assert _campos_diferentes(c, Conjunto(cena="F")) == ["seed"], c


def test_grade_16():
    pares = {(c.contraste, c.gloss) for g, c in catalogo.catalogo() if g == "grade"}
    assert pares == {(a, b) for a in NIVEIS_C for b in NIVEIS_G}
    assert len([1 for g, _ in catalogo.catalogo() if g == "grade"]) == 16


def test_focos_q12_reproduz_d1():
    f = BASE.focos()
    assert f == pytest.approx((7.2, 288.8, 25.6, 51.2), abs=1e-9)
    zmin, zmax, passo, _ = f
    n = round((zmax - zmin) / passo) + 1
    assert n == 12


@pytest.mark.parametrize("cena,faixa", [
    ("Q", (20, 276)), ("R", (20, 70)), ("F", (20, 70)), ("T", (20, 70)),
    ("D", (20, 404)), ("B", (20, 404)), ("C", (20, 404)), ("P", (20, 404)),
])
def test_z_faixa_por_cena(cena, faixa):
    assert replace(BASE, cena=cena).z_faixa() == pytest.approx(faixa)


def test_nomes_unicos():
    nomes = [c.nome() for c in catalogo.unicos()]
    assert len(set(nomes)) == len(nomes)


def test_nome_estavel():
    assert BASE.nome() == "gQ-0512x0384-c1.00-g0.00-a0.00-f12-sNA-hs02-kr07"
    assert replace(BASE, seed=3).nome().endswith("-s03-hs02-kr07")


def test_amostragem_etapa0():
    assert [(c.hs, c.kr) for c in catalogo.amostragem_etapa0()] == [(1, 7), (2, 7), (2, 10)]


def test_focos_nao_negativos():
    for c in catalogo.unicos():
        assert c.focos()[0] >= 0, c.nome()


def test_nome_tem_resolucao_que_a_avaliacao_reconhece():
    """A avaliação exclui as 38 linhas de escala só se o nome da pasta tiver WxH (loaders.scale_band_rows)."""
    from hybrid_stereo_method.evaluation.loaders import scale_band_rows
    for c in catalogo.unicos() + catalogo.amostragem_etapa0():
        sharp = Path("/dados/gen") / c.nome() / "L000" / "sharp"
        assert scale_band_rows(sharp, 422) == 38, c.nome()
