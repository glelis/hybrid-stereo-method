"""Funções puras da integração robusta (spec 2026-12-11-integracao-robusta)."""
import numpy as np

from hybrid_stereo_method.hybrid import robust as R


def test_mad_scale_gaussian():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0, 2.0, 200_000)
    s = R.mad_scale(r, np.ones_like(r, dtype=bool))
    assert abs(s - 2.0) / 2.0 < 1e-2


def test_tukey_shape():
    u = np.linspace(0, 4.685, 50)
    w = R.tukey_weights(u)
    assert w[0] == 1.0
    assert R.tukey_weights(np.array([4.685]))[0] == 0.0
    assert R.tukey_weights(np.array([10.0]))[0] == 0.0
    assert np.all(np.diff(w) <= 0)
    assert R.tukey_weights(np.array([-1.0]))[0] == R.tukey_weights(np.array([1.0]))[0]


def test_huber_shape():
    assert R.huber_weights(np.array([1.0]))[0] == 1.0
    assert abs(R.huber_weights(np.array([2.69]))[0] - 0.5) < 1e-6


def test_factors_floor_and_outside():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0, 1.0, 10_000)
    r[0] = 100.0
    mask = np.ones_like(r, dtype=bool)
    mask[1] = False
    r[1] = 1e6
    f, s = R.robust_factors(r, mask, "tukey", None, 0.001)
    assert f[0] == 0.001
    assert f[1] == 1.0
    assert 0.9 < s < 1.1
    assert np.all((f >= 0.001) & (f <= 1.0))


def test_factors_zero_scale():
    r = np.zeros(100)
    f, s = R.robust_factors(r, np.ones(100, dtype=bool), "huber", None, 0.001)
    assert s == 0.0
    assert np.all(f == 1.0)


def test_anchor_residuals_mask():
    H = np.zeros((3, 3, 2))
    H[..., 0] = 5.0
    H[..., 1] = 1.0
    H[0, 0, 1] = 0.0
    H[1, 1, 0] = np.nan
    Z = np.full((3, 3), 2.0)
    r, m = R.anchor_residuals(H, Z)
    assert not m[0, 0] and not m[1, 1]
    assert m.sum() == 7
    assert np.allclose(r[m], 3.0)


def test_slope_residuals_plane():
    a, b = 0.3, -0.7
    yy, xx = np.mgrid[0:9, 0:11].astype(float)
    Z = a * xx + b * yy
    G = np.zeros((8, 10, 3))
    G[..., 0] = a * R._SX
    G[..., 1] = b * R._SY
    G[..., 2] = 1.0
    r, m = R.slope_residuals(G, Z)
    assert m.all()
    assert np.max(np.abs(r)) < 1e-12
