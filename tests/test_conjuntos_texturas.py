"""Testes das texturas melon14 e do contraste (scripts/tese_cap7/conjuntos/texturas.py).

Os PNGs de saída são gravados só em tmp_path, nunca na pasta de dados.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts/tese_cap7/conjuntos"))

import texturas  # noqa: E402

NOISE_DIR = RAIZ / "data/raw/datasets/tools/libmultifok-textures"


def _le_uint16(nome: str) -> np.ndarray:
    return np.array(Image.open(NOISE_DIR / nome)).astype(np.uint16)


@pytest.fixture(scope="module")
def melon():
    if not (NOISE_DIR / "noise01.png").exists():
        pytest.skip("texturas de ruído ausentes")
    return texturas.melon14()


def test_melon14_e_produto(melon):
    n01 = _le_uint16("noise01.png") / 65535.0
    n04 = _le_uint16("noise04.png") / 65535.0
    assert melon.shape == (1024, 1024)
    assert melon.dtype == np.float64
    assert melon.min() >= 0.0 and melon.max() <= 1.0
    assert np.allclose(melon, n01 * n04, rtol=0, atol=1e-15)


@pytest.mark.parametrize("c", [0.0, 0.25, 0.5, 1.0])
def test_contraste_preserva_media(melon, c):
    t = melon
    assert abs(texturas.com_contraste(t, c).mean() - t.mean()) < 1e-9


@pytest.mark.parametrize("c", [0.25, 0.5, 1.0])
def test_contraste_escala_desvio(melon, c):
    t = melon
    assert texturas.com_contraste(t, c).std() == pytest.approx(
        c * t.std(), rel=1e-6
    )


def test_contraste_zero_uniforme(melon):
    r = texturas.com_contraste(melon, 0.0)
    assert np.all(r == melon.mean())


def test_contraste_um_identidade(melon, tmp_path):
    assert np.allclose(texturas.com_contraste(melon, 1.0), melon, rtol=0, atol=1e-15)
    caminho = texturas.arquivo_textura(1.0, pasta=tmp_path)
    lido = np.array(Image.open(caminho)).astype(np.uint16) / 65535.0
    assert np.abs(lido - melon).max() <= 1 / 65535 + 1e-12


def test_arquivo_textura_round_trip_16_bits(melon, tmp_path):
    caminho = texturas.arquivo_textura(1.0, pasta=tmp_path)
    assert caminho == tmp_path / "melon14-c1.00.png"
    im = Image.open(caminho)
    assert im.mode == "I;16"
    lido = np.array(im).astype(np.uint16)
    # Quantização em 16 bits: o lido deve ser exatamente round(t·65535).
    assert np.array_equal(lido, np.round(melon * 65535).astype(np.uint16))
    assert np.abs(lido / 65535.0 - melon).max() <= 1 / 65535 + 1e-12


def test_png_tem_gama_linear(tmp_path):
    caminho = texturas.arquivo_textura(0.25, pasta=tmp_path)
    assert Image.open(caminho).info.get("gamma") == 1.0


def test_regrava_png_existente_sem_gama(tmp_path):
    caminho = tmp_path / "melon14-c0.75.png"
    Image.fromarray(np.zeros((8, 8), np.uint16)).save(caminho)  # sem gAMA
    assert texturas.arquivo_textura(0.75, pasta=tmp_path) == caminho
    assert Image.open(caminho).info.get("gamma") == 1.0


def test_arquivo_textura_nao_regrava_existente(tmp_path):
    caminho = texturas.arquivo_textura(0.5, pasta=tmp_path)
    antes = caminho.stat().st_mtime_ns
    assert texturas.arquivo_textura(0.5, pasta=tmp_path) == caminho
    assert caminho.stat().st_mtime_ns == antes


def test_arquivo_textura_nao_deixa_tmp(tmp_path):
    p = texturas.arquivo_textura(0.5, tmp_path)
    assert p.exists()
    assert [f.name for f in tmp_path.iterdir()] == [p.name]
