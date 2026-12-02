"""Interpolação quadrática das imagens refocadas (mosaic) e Z sempre linear."""
import numpy as np

from hybrid_stereo_method.multifocus.math_utils import (
    linear_interpolation,
    quadratic_interpolation,
    quadratic_interpolation_weights,
)
from hybrid_stereo_method.multifocus.mosaic import mosaic


def test_weights_reproduce_a_parabola_exactly():
    val = [3.0 - 0.5 * (k - 6.2) ** 2 for k in range(12)]
    for kf in (0.3, 1.7, 4.49, 6.2, 9.9, 10.6):
        k0, c = quadratic_interpolation_weights(12, kf)
        assert abs(c @ np.array(val[k0:k0 + len(c)]) - (3.0 - 0.5 * (kf - 6.2) ** 2)) < 1e-9
        assert abs(c.sum() - 1.0) < 1e-9  # preserva constantes


def test_mosaic_quadratic_images_and_linear_z():
    rng = np.random.default_rng(0)
    n, h, w = 9, 4, 5
    stack = rng.random((n, h, w, 3))
    z = [0.0, 1.0, 3.0, 4.0, 7.5, 8.0, 12.0, 13.0, 20.0]  # passo irregular
    iSel = rng.uniform(0, n - 1.01, (h, w))
    sMos, zMos = mosaic(iSel, stack, z, "quadratic_interpolation")
    for i in range(h):
        for j in range(w):
            assert zMos[i, j] == linear_interpolation(z, iSel[i, j])
            k0, coef = quadratic_interpolation_weights(n, iSel[i, j])
            jan = stack[k0:k0 + len(coef), i, j, :]
            for c in range(3):
                q = quadratic_interpolation(stack[:, i, j, c], iSel[i, j])
                assert abs(sMos[i, j, c] - np.clip(q, jan[:, c].min(), jan[:, c].max())) < 1e-12


def test_mosaic_quadratic_never_overshoots_a_step():
    # degrau nítido 0 -> 65535: a parábola sozinha daria valores negativos
    n = 9
    stack = np.zeros((n, 1, 1, 3))
    stack[5:] = 65535.0
    z = list(range(n))
    for kf in np.linspace(0, n - 1.01, 50):
        sMos, _ = mosaic(np.array([[kf]]), stack, z, "quadratic_interpolation")
        assert 0.0 <= sMos.min() and sMos.max() <= 65535.0
