"""metricas_run == campos de linha() para um run F real do d1."""
import glob
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts/tese_cap7"))
import coleta_metricas as CM  # noqa: E402


def test_metricas_run_igual_linha():
    rd = CM.run_dir("F", "d1", "hibrida_uh1_hw0.3")
    if rd is None:
        pytest.skip("run F do d1 ausente")
    m = CM.metricas_run(rd)
    l = CM.linha("F", "d1", "hibrida_uh1_hw0.3", "x")
    assert {k: v for k, v in l.items() if k not in ("dataset", "config", "run")} == m
    assert l["dataset"] == "d1" and l["config"] == "x"
    assert m["r_syn"] > 0.9 and "ganho_rmse" in m


# ---- coleta dos conjuntos sintéticos (scripts/tese_cap7/conjuntos/coleta.py) ----
sys.path.insert(0, str(RAIZ / "scripts/tese_cap7/conjuntos"))
import coleta  # noqa: E402
from catalogo import Conjunto  # noqa: E402


def _reg(*cs):
    return {c.nome(): {"input": "i", "data_folder": c.nome(), "pixel_size": 1.0, "sy": -1,
                       "grupos": ["base"], "z_faixa": list(c.z_faixa())} for c in cs}


def test_faltando_listados(tmp_path):
    a, b = Conjunto(), Conjunto(cena="F")
    res = tmp_path / "res"
    fake = lambda rd: {"rmse_syn_gt": 5.0, "rmse_em_gt": 10.0}  # noqa: E731
    # a tem run final e ef_only; b não tem nenhum
    for cfg in ("final", "ef_only"):
        (res / a.nome() / cfg).mkdir(parents=True)
    linhas = coleta.coletar(_reg(a, b), res, tmp_path / "saida",
                            run_dir=lambda n, c: res / n / c if n == a.nome() else None,
                            metricas=fake)
    assert {l["conjunto"] for l in linhas} == {a.nome()}
    assert len(linhas) == 2
    falt = (tmp_path / "saida/faltando.txt").read_text().split("\n")
    assert f"{b.nome()}/final" in falt and f"{b.nome()}/ef_only" in falt
    assert not any(a.nome() in x for x in falt)
    assert (tmp_path / "saida/conjuntos_metricas.csv").exists()


def test_norm(tmp_path):
    f = Conjunto(cena="F")
    res = tmp_path / "res"
    fake = lambda rd: {"rmse_syn_gt": 5.0, "rmse_em_gt": 10.0}  # noqa: E731
    linhas = coleta.coletar(_reg(f), res, tmp_path / "saida",
                            run_dir=lambda n, c: res / n / c, metricas=fake)
    l = linhas[0]
    assert l["z_faixa_mm"] == 50
    assert l["rmse_syn_norm"] == l["rmse_syn_gt"] / 50 == 0.1
    assert l["rmse_em_norm"] == 0.2
    assert l["cena"] == "F" and l["cfg"] in ("final", "ef_only") and l["grupos"] == "base"


def test_run_incompleto_vai_para_faltando(tmp_path):
    a, b = Conjunto(), Conjunto(cena="F")
    res = tmp_path / "res"

    def met(rd):
        if a.nome() in str(rd):
            raise FileNotFoundError("metrics.json")
        return {"rmse_syn_gt": 5.0, "rmse_em_gt": 10.0}

    linhas = coleta.coletar(_reg(a, b), res, tmp_path / "saida",
                            run_dir=lambda n, c: res / n / c, metricas=met)
    assert {l["conjunto"] for l in linhas} == {b.nome()}
    falt = (tmp_path / "saida/faltando.txt").read_text().splitlines()
    assert any(x.startswith(f"{a.nome()}/final") and "incompleto" in x for x in falt)
    assert a.nome() not in (tmp_path / "saida/conjuntos_metricas.csv").read_text()


def test_erro_de_programacao_propaga(tmp_path):
    res = tmp_path / "res"

    def met(rd):
        raise KeyError("integration_height_object")

    with pytest.raises(KeyError):
        coleta.coletar(_reg(Conjunto()), res, tmp_path / "saida",
                       run_dir=lambda n, c: res / n / c, metricas=met)


def test_faixa_escala_coluna(tmp_path):
    rd = tmp_path / "run"
    (rd / "evaluation").mkdir(parents=True)
    (rd / "evaluation" / "metrics.json").write_text('{"meta": {"scale_band_rows": 38}}')
    assert coleta.faixa_escala(rd) == 38
    assert coleta.faixa_escala(tmp_path / "nao_existe") is None
    f = Conjunto(cena="F")
    res = tmp_path / "res"
    fake = lambda rd: {"rmse_syn_gt": 5.0, "rmse_em_gt": 10.0}  # noqa: E731
    linhas = coleta.coletar(_reg(f), res, tmp_path / "saida", run_dir=lambda n, c: rd, metricas=fake)
    assert all(l["scale_band_rows"] == 38 for l in linhas)
