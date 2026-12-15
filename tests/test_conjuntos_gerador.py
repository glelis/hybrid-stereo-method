"""Testes do gerador libmultifok com patch (-seed, -uniformGloss).

Exigem o binário construído por scripts/tese_cap7/conjuntos/gerador/build.sh;
sem ele, os testes são ignorados.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
BIN = RAIZ / "data/tools/libmultifok/test_mfok_scene_make_frame"
ORIG = BIN.with_name(BIN.name + ".orig")
TEXTURA = RAIZ / "data/raw/datasets/tools/libmultifok-textures/noise01.png"

pytestmark = pytest.mark.slow


def _roda(exe, pasta, tipo, gloss, *extra):
    """Renderiza um foco minúsculo e devolve a pasta `sharp/` da saída.

    A cena F exige imagem >= 128x96 (com 64x48 o gerador recusa os objetos).
    """
    if not exe.exists() or not TEXTURA.exists():
        pytest.skip("binário libmultifok ou textura ausente (rode build.sh)")
    cmd = [
        str(exe), "-imageSize", "128", "96", "-sceneType", tipo,
        "-sceneSize", "0", "128", "0", "96", "20", "70",
        "-pixSampling", "0", "-dirSampling", "1",
        "-focusHeight", "40", "to", "40", "step", "25.6",
        "-dephOfFocus", "51.2", "-patternFile", str(TEXTURA),
        "-lightDir", "+0.567", "-0.554", "+0.608",
        "-ambient", "0.00", "-gloss", str(gloss),
        "-stackFolder", str(pasta), *extra,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    return pasta / "sharp"


def _bytes(pasta, nome):
    return (pasta / nome).read_bytes()


def test_patch_sem_opcoes_igual_original(tmp_path):
    a = _roda(ORIG, tmp_path / "a", "F", 0.5)
    b = _roda(BIN, tmp_path / "b", "F", 0.5)
    assert _bytes(a, "sVal.png") == _bytes(b, "sVal.png")
    assert _bytes(a, "hAvg.png") == _bytes(b, "hAvg.png")


def test_uniform_gloss_com_gloss_zero_nao_muda(tmp_path):
    a = _roda(BIN, tmp_path / "a", "Q", 0.0)
    b = _roda(BIN, tmp_path / "b", "Q", 0.0, "-uniformGloss")
    assert _bytes(a, "sVal.png") == _bytes(b, "sVal.png")


def test_uniform_gloss_muda_com_gloss(tmp_path):
    a = _roda(BIN, tmp_path / "a", "Q", 0.9)
    b = _roda(BIN, tmp_path / "b", "Q", 0.9, "-uniformGloss")
    assert _bytes(a, "sVal.png") != _bytes(b, "sVal.png")


def test_seed_reprodutivel_e_muda_cena(tmp_path):
    a = _roda(BIN, tmp_path / "a", "F", 0.5, "-seed", "3")
    b = _roda(BIN, tmp_path / "b", "F", 0.5, "-seed", "3")
    c = _roda(BIN, tmp_path / "c", "F", 0.5, "-seed", "4")
    assert _bytes(a, "hAvg.png") == _bytes(b, "hAvg.png")
    assert _bytes(a, "hAvg.png") != _bytes(c, "hAvg.png")
