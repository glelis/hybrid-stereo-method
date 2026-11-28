"""Itens 3 e 4 (revisoes/2026-11-27-divergencias, na tese): W^em = agudeza x c1 e
suavização gaussiana ponderada por W^2."""
import cv2
import numpy as np
import pytest

from hybrid_stereo_method.multifocus.argmax_fuzzy import (
    compute_argmax_fuzzy,
    compute_argmax_fuzzy_1d,
    peak_strength,
)
from hybrid_stereo_method.multifocus.indicators.applicator import weighted_gaussian_smooth


def _pilha(contrastes, m=9, pico=4.3):
    """(m, 1, n): uma curva de foco parabólica por pixel, escalada pelo contraste."""
    j = np.arange(m, dtype=np.float64)
    base = np.maximum(1.0 - 0.04 * (j - pico) ** 2, 0.0)
    return np.stack([base * c for c in contrastes], axis=-1)[:, None, :]


def test_return_peak_devolve_mu_no_vertice():
    f = _pilha([0.8])[:, 0, 0]
    k, conf, mu = compute_argmax_fuzzy_1d(f, [0, 0], False, "", {}, return_peak=True)
    assert k == pytest.approx(4.3, abs=1e-6)
    assert mu == pytest.approx(0.8, rel=1e-6)
    assert compute_argmax_fuzzy_1d(f, [0, 0], False, "", {}) == pytest.approx((k, conf))


def test_sharpness_e_invariante_ao_contraste_e_a_hibrida_nao():
    st = _pilha([1.0, 0.5, 0.01, 0.0])  # o último pixel (sem sinal) fixa o mínimo em 0
    _, w_old = compute_argmax_fuzzy(st, False, "", {}, confidence_params={"method": "sharpness"})
    _, w_new = compute_argmax_fuzzy(st, False, "", {}, confidence_params={"method": "sharpness_x_strength",
                                                                        "strength_epsilon": 0.25})
    # mesma forma de curva => mesma agudeza relativa, qualquer que seja o contraste
    assert np.allclose(w_old[0], [1.0, 1.0, 1.0, 0.0])
    # a híbrida multiplica por c1 = mu / (mu + eps1) sem renormalizar
    esperado = w_old[0] * peak_strength(np.array([1.0, 0.5, 0.01, 0.0]), 0.25)
    assert np.allclose(w_new[0], esperado)
    assert w_new[0, 2] < 0.05 * w_new[0, 0]


def test_padrao_e_a_hibrida():
    st = _pilha([1.0, 0.1, 0.0])
    _, w_pad = compute_argmax_fuzzy(st, False, "", {})
    _, w_hib = compute_argmax_fuzzy(st, False, "", {}, confidence_params={"method": "sharpness_x_strength"})
    assert np.array_equal(w_pad, w_hib)


def test_metodo_invalido():
    with pytest.raises(ValueError, match="confidence.method"):
        compute_argmax_fuzzy(_pilha([1.0]), False, "", {}, confidence_params={"method": "tese"})
    with pytest.raises(ValueError):
        peak_strength(np.ones(3), 0.0)


def test_peso_uniforme_reduz_a_gaussiana():
    rng = np.random.default_rng(0)
    st = rng.uniform(size=(3, 32, 32))
    out = weighted_gaussian_smooth(st, np.full((32, 32), 0.7), 2.0)
    for j in range(3):
        assert np.allclose(out[j], cv2.GaussianBlur(st[j], (0, 0), 2.0))


def test_pixel_de_peso_zero_nao_contamina_vizinhos():
    st = np.zeros((1, 21, 21))
    st[0, 10, 10] = 100.0  # valor espúrio
    w = np.ones((21, 21))
    w[10, 10] = 0.0
    out = weighted_gaussian_smooth(st, w, 2.0)
    assert np.abs(out).max() < 1e-9
    assert np.abs(cv2.GaussianBlur(st[0], (0, 0), 2.0)).max() > 1.0


def test_suavizacao_ponderada_exige_sigma():
    with pytest.raises(ValueError, match="smooth_sigma"):
        weighted_gaussian_smooth(np.zeros((1, 4, 4)), np.ones((4, 4)), None)
