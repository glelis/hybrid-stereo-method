"""Item 1 (revisoes/2026-11-27-divergencias): todas as luzes refocadas no Z^em comum."""
import numpy as np
import pytest

from hybrid_stereo_method.hybrid.main import refocus_stack_common


def test_refoco_comum_interpola_cada_luz_no_mesmo_indice():
    m, h, w = 5, 3, 4
    # quadro j vale j*10 em todos os pixels; luz 2 tem o dobro do brilho
    pilha1 = np.stack([np.full((h, w, 3), 10.0 * j) for j in range(m)])
    pilha2 = 2.0 * pilha1
    iSel = np.full((h, w), 2.5)
    iSel[0, 0] = 1.0
    z = [0.0, 1.0, 2.0, 3.0, 4.0]
    m1 = refocus_stack_common(pilha1, iSel, z, "linear_interpolation")
    m2 = refocus_stack_common(pilha2, iSel, z, "linear_interpolation")
    assert m1[1, 1, 0] == pytest.approx(25.0)
    assert m1[0, 0, 0] == pytest.approx(10.0)
    # mesmo índice em todas as luzes: a razão entre luzes é preservada pixel a pixel
    assert np.allclose(m2, 2.0 * m1)


def test_refoco_comum_rejeita_tamanho_errado():
    with pytest.raises(ValueError):
        refocus_stack_common(np.zeros((4, 2, 2, 3)), np.zeros((3, 3)), [0, 1, 2, 3], "linear_interpolation")
