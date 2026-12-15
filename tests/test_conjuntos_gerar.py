"""Testes da geração de um conjunto (scripts/tese_cap7/conjuntos/gerar.py)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts/tese_cap7/conjuntos"))

import gerar  # noqa: E402
from dataclasses import replace

from catalogo import BASE, Conjunto, unicos  # noqa: E402

LUZES = RAIZ / "data/raw/datasets/hybrid/stQ-melon14-amb0.00-glo0.00-0512x0384-hs01-kr07/lights.npy"


def _arg(cmd, flag, n=1):
    i = cmd.index(flag)
    return cmd[i + 1:i + 1 + n]


def test_comando_base(tmp_path):
    cmd = gerar.comando(Conjunto(), 3, tmp_path)
    s = " ".join(cmd)
    assert "-sceneType Q" in s
    assert "-focusHeight 7.2000 to 288.8000 step 25.6000" in s
    assert "-dephOfFocus 51.2" in s
    assert "-gloss 0.00" in s and "-ambient 0.00" in s
    assert "-pixSampling 2" in s and "-dirSampling 7" in s
    assert "-uniformGloss" in cmd and "-seed" not in cmd
    luz = [float(x) for x in _arg(cmd, "-lightDir", 3)]
    assert luz == pytest.approx(np.load(LUZES)[3], abs=1e-5)


def test_comando_usa_hs_kr_do_conjunto(tmp_path):
    s = " ".join(gerar.comando(replace(BASE, hs=1, kr=10), 0, tmp_path))
    assert "-pixSampling 1" in s and "-dirSampling 10" in s


def test_comando_replica_tem_seed(tmp_path):
    cmd = gerar.comando(Conjunto(cena="F", seed=3), 0, tmp_path)
    assert _arg(cmd, "-seed") == ["3"]


def _monta(pasta, c, luzes=12):
    for j in range(luzes):
        for k in range(c.n_focos):
            d = pasta / f"L{j:03d}" / f"zf{k:08.4f}-df051.2000"
            d.mkdir(parents=True)
            (d / "sVal.png").write_bytes(b"x")
        (pasta / f"L{j:03d}" / "sharp").mkdir()
        for n in ("hAvg", "sNrm", "sVal"):
            (pasta / f"L{j:03d}" / "sharp" / f"{n}.png").write_bytes(b"x")
    np.save(pasta / "lights.npy", np.load(LUZES))
    (pasta / "lights.npy").exists()


def test_completo_detecta_parcial(tmp_path):
    c = Conjunto(n_focos=4)
    _monta(tmp_path, c)
    assert gerar.completo(tmp_path, c)
    (tmp_path / "L005" / "zf001.0000-df051.2000" / "sVal.png").unlink()
    assert not gerar.completo(tmp_path, c)


def test_tmp_nao_conta_como_luz(tmp_path):
    c = Conjunto(n_focos=4)
    _monta(tmp_path, c)
    (tmp_path / "L005").rename(tmp_path / "L005.tmp")
    assert not gerar.completo(tmp_path, c)


def test_png_vazio_nao_conta(tmp_path):
    c = Conjunto(n_focos=4)
    _monta(tmp_path, c)
    (tmp_path / "L003" / "zf002.0000-df051.2000" / "sVal.png").write_bytes(b"")
    assert not gerar.completo(tmp_path, c)


def test_completo_exige_lights(tmp_path):
    c = Conjunto(n_focos=4)
    _monta(tmp_path, c)
    (tmp_path / "lights.npy").unlink()
    assert not gerar.completo(tmp_path, c)


def test_completo_exige_n_quadros(tmp_path):
    c = Conjunto(n_focos=4)
    _monta(tmp_path, c)
    d = tmp_path / "L002" / "zf009.0000-df051.2000"
    d.mkdir()
    (d / "sVal.png").write_bytes(b"x")
    assert not gerar.completo(tmp_path, c)


@pytest.mark.slow
def test_gerar_retoma(tmp_path, monkeypatch):
    if not gerar.BIN.exists():
        pytest.skip("binário ausente")
    c = Conjunto(cena="F", n_focos=4, hs=0, kr=1)  # N=3 daria zf_min < 0 na cena F
    pasta = gerar.gerar(c, j=4, dest=tmp_path, tamanho=(128, 96))
    assert pasta == tmp_path / c.nome()
    assert gerar.completo(pasta, c)
    meta = json.loads((pasta / "conjunto.json").read_text())
    assert meta["cena"] == "F" and meta["uniform_gloss"] is True
    assert meta["jslibs_commit"] == gerar.JSLIBS_COMMIT
    import shutil
    shutil.rmtree(pasta / "L005")
    assert not gerar.completo(pasta, c)
    chamadas = []
    orig = gerar.renderiza_luz
    monkeypatch.setattr(gerar, "renderiza_luz", lambda *a, **k: chamadas.append(a[1]) or orig(*a, **k))
    # execução em processos próprios não vê o monkeypatch; usa execução serial
    gerar.gerar(c, j=1, dest=tmp_path, tamanho=(128, 96))
    assert chamadas == [5]
    assert gerar.completo(pasta, c)


@pytest.mark.slow
def test_numero_de_quadros_por_geometria(tmp_path):
    if not gerar.BIN.exists():
        pytest.skip("binário ausente")
    vistos = {}
    for c in unicos():
        vistos.setdefault((c.z_faixa(), c.n_focos), c)
    for i, ((faixa, n), c) in enumerate(vistos.items()):
        c = Conjunto(cena=c.cena, n_focos=n, hs=0, kr=1)  # hs/kr não afetam a renderização
        pasta = tmp_path / str(i)
        cmd = gerar.comando(c, 0, pasta)  # sceneSize real 512x384
        i0 = cmd.index("-imageSize")
        cmd[i0 + 1:i0 + 3] = ["128", "96"]  # só a imagem é reduzida
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, (faixa, n, r.stderr[-400:])
        assert len(list(pasta.glob("zf*"))) == n, (faixa, n)


def test_textura_criada_antes_do_pool(tmp_path, monkeypatch):
    ordem = []
    monkeypatch.setattr(gerar, "arquivo_textura", lambda c: ordem.append("textura"))
    monkeypatch.setattr(gerar, "renderiza_luz", lambda *a: ordem.append("luz"))
    gerar.gerar(Conjunto(), j=1, dest=tmp_path)
    assert ordem[0] == "textura" and ordem.count("textura") == 1 and "luz" in ordem
