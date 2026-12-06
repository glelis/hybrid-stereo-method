"""Testes dos runs dos conjuntos (scripts/tese_cap7/conjuntos/rodar.py), sem rodar o pipeline."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts/tese_cap7/conjuntos"))
sys.path.insert(0, str(RAIZ / "scripts/tese_cap7"))

import rodar  # noqa: E402

ENT = {"input": "data/raw/datasets/hybrid/gen", "data_folder": "abc", "pixel_size": 1.23, "sy": -1,
       "grupos": [], "z_faixa": [0, 1]}


def _dif(a, b, pref=""):
    """Caminhos (a.b.c) em que dois dicts aninhados diferem."""
    out = set()
    for k in a.keys() | b.keys():
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            out |= _dif(va, vb, f"{pref}{k}.")
        elif va != vb:
            out.add(f"{pref}{k}")
    return out


def test_params_sobrescreve_so_o_necessario():
    t = rodar.template()
    p = rodar.params("x/y", ENT)
    assert _dif(t, p) <= {"experiment.paths.input", "experiment.paths.data_folder",
                          "experiment.paths.output", "hybrid.integration.pixel_size", "hybrid.integration.slopes_scale",
                          "multifocus.parameters.z_foc"}
    assert p["experiment"]["paths"]["input"] == ENT["input"]
    assert p["experiment"]["paths"]["data_folder"] == "abc"
    assert p["hybrid"]["integration"]["pixel_size"] == 1.23
    assert "sy" not in p["hybrid"]["integration"]
    assert p["hybrid"]["integration"]["slopes_scale"] == [t["hybrid"]["integration"]["slopes_scale"][0], -1.0]
    assert p["multifocus"]["parameters"]["z_foc"] == "auto"
    assert rodar.params("x", {**ENT, "sy": 1})["hybrid"]["integration"]["slopes_scale"][1] == 1.0
    assert p["hybrid"]["integration"]["hints_weight"] == 0.3
    assert "rerun" not in p
    assert p["experiment"]["paths"]["output"] == str(rodar.RES / "x/y" / "final")


def test_ef_only():
    s = dict((c, (m, p)) for c, m, p in rodar.specs("n", ENT))
    assert list(s) == ["final", "ef_only"]
    assert s["final"][0] == "full" and s["ef_only"][0] == "integration"
    f, e = s["final"][1], s["ef_only"][1]
    assert e["hybrid"]["integration"]["use_hints"] is False
    assert e["hybrid"]["integration"]["initial_method"] == "zero"
    assert _dif(f, e) <= {"hybrid.integration.use_hints", "hybrid.integration.initial_method"}


def test_pula_sem_calibracao(capsys):
    for campo in ("pixel_size", "sy"):
        capsys.readouterr()
        assert rodar.specs("n", {**ENT, campo: None}) == []
        assert campo in capsys.readouterr().out


def test_agendamento_cadeias(monkeypatch, tmp_path):
    monkeypatch.setattr(rodar, "RES", tmp_path)
    chamadas = []

    def fake(cmd, **kw):
        chamadas.append(cmd)
        # simula run concluído para ultimo()
        out = Path(cmd[cmd.index("--param_file") + 1]).parent
        (out / "20260101_0000_x" / "evaluation").mkdir(parents=True)
        (out / "20260101_0000_x" / "evaluation" / "metrics.json").write_text("{}")

        class R:
            returncode = 0
        return R()

    monkeypatch.setattr(rodar.subprocess, "run", fake)
    ents = {"a": ENT, "_v/b": ENT, "c": {**ENT, "sy": None}}
    monkeypatch.setattr(rodar, "carregar", lambda: ents)
    rodar.rodar_todos(["a", "_v/b", "c"], j=2, threads=1)
    assert len(chamadas) == 4
    for nome in ("a", "_v/b"):
        cmds = [c for c in chamadas if str(tmp_path / nome) in " ".join(c)]
        full = [c for c in cmds if "hybrid.main" in " ".join(c)]
        rer = [c for c in cmds if "hybrid.rerun" in " ".join(c)]
        assert len(full) == 1 and len(rer) == 1
        assert chamadas.index(full[0]) < chamadas.index(rer[0])
        assert rer[0][rer[0].index("--source_run") + 1] == str(rodar.run_dir(nome, "final"))
    # idempotente
    rodar.rodar_todos(["a"], j=1, threads=1)
    assert len(chamadas) == 4


def test_template_le_metodo_congelado():
    assert rodar.METODO.name == "metodo.yaml" and rodar.METODO.is_file()
    t = rodar.template()
    fm = t["multifocus"]["focus_measure"]
    assert fm["method"] == "laplacian" and fm["parameters"]["kernel_size"] == 9
    pre = fm["preprocessing"]
    assert pre["smooth"] is True and pre["smooth_mode"] == "gaussian" and pre["smooth_sigma"] == 2.5
    assert pre["spatial_median_filter"] is False
    assert t["multifocus"]["parameters"]["interpolation"] == "quadratic_interpolation"
    ig = t["hybrid"]["integration"]
    assert ig["hints_weight"] == 0.3 and ig["use_hints"] is True and ig["initial_method"] == "hints"
    assert "rerun" not in t
