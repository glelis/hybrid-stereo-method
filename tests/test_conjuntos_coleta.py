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
