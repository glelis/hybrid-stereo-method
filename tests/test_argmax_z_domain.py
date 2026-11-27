"""Item 8 (revisoes/2026-11-27-divergencias): parábola ajustada sobre Z_j, não sobre j."""
import numpy as np
import pytest

from hybrid_stereo_method.multifocus.argmax_fuzzy import (
    compute_argmax_fuzzy,
    compute_argmax_fuzzy_1d,
)


def _curva(z, z_pico, k=0.01, topo=10.0):
    return np.maximum(topo - k * (np.asarray(z) - z_pico) ** 2, 0.0)


def test_passo_uniforme_da_o_mesmo_indice_que_o_ajuste_por_indice():
    z = np.arange(12) * 25.6 + 7.2
    rng = np.random.default_rng(1)
    for z_pico in rng.uniform(40, 260, 20):
        f = _curva(z, z_pico) + rng.uniform(0, 0.05, z.size)
        k_idx, c_idx = compute_argmax_fuzzy_1d(f, [0, 0], False, "", {})
        k_z, c_z = compute_argmax_fuzzy_1d(f, [0, 0], False, "", {}, z_positions=z)
        assert k_z == pytest.approx(k_idx, abs=1e-6)
        # a confiança muda só por um fator de escala (1/passo^2), comum a todos os pixels
        assert c_z == pytest.approx(c_idx / 25.6**2, rel=1e-6)


def test_passo_irregular_recupera_o_pico_verdadeiro():
    z = np.array([0, 5, 10, 20, 35, 55, 80, 110, 145.0])
    z_pico = 30.0
    f = _curva(z, z_pico, k=0.002)
    k_z, _ = compute_argmax_fuzzy_1d(f, [0, 0], False, "", {}, z_positions=z)
    z_est = np.interp(k_z, np.arange(z.size), z)
    k_idx, _ = compute_argmax_fuzzy_1d(f, [0, 0], False, "", {})
    z_idx = np.interp(k_idx, np.arange(z.size), z)
    assert abs(z_est - z_pico) < 0.5
    assert abs(z_idx - z_pico) > abs(z_est - z_pico)


def test_pilha_inteira_aceita_z_positions():
    z = np.linspace(10, 120, 12)
    f = np.stack([_curva(z, 60.0)[j] * np.ones((4, 5)) for j in range(z.size)])
    iSel, wSel = compute_argmax_fuzzy(f, False, "", {}, z_positions=z)
    assert np.allclose(np.interp(iSel, np.arange(z.size), z), 60.0, atol=1e-6)


def test_limiar_de_degeneracao_em_unidades_de_indice():
    # curvatura por índice 2e-9 (> eps 1e-9): válida nos dois domínios, mesmo com passo grande
    z = np.arange(12) * 25.6
    j = np.arange(12)
    f = 5.0 - 2e-9 * (j - 6.3) ** 2
    _, c_idx = compute_argmax_fuzzy_1d(f, [0, 0], False, "", {})
    _, c_z = compute_argmax_fuzzy_1d(f, [0, 0], False, "", {}, z_positions=z)
    assert c_idx > 0 and c_z > 0
