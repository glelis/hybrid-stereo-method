"""Confiança do EF pela consistência do rotacional (tese, cap. 5, seção Consistência do Gradiente)."""
import numpy as np
import pytest

from hybrid_stereo_method.photometric.confidence import (
    combine_confidence,
    curl_confidence,
    curl_map,
)


def normals_from_height(z: np.ndarray) -> np.ndarray:
    """Normais (H, W, 3) de um campo de altura, com gradiente = (-nx/nz, -ny/nz)."""
    gy, gx = np.gradient(z)
    n = np.stack([-gx, -gy, np.ones_like(z)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def test_campo_integravel_tem_rotacional_quase_nulo():
    y, x = np.mgrid[0:40, 0:50].astype(float)
    n = normals_from_height(0.01 * (x - 25) ** 2 + 0.02 * (y - 20) ** 2)
    R = curl_map(n)
    assert np.nanmax(np.abs(R[2:-2, 2:-2])) < 1e-10


def test_campo_rotacional_puro_e_detectado():
    # G = (-y, x) tem rotacional constante 2: não é gradiente de nenhuma altura.
    y, x = np.mgrid[0:20, 0:20].astype(float) * 0.01
    n = np.stack([y, -x, np.ones_like(x)], axis=-1)  # gx = -nx/nz = -y; gy = x
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    R = curl_map(n)
    assert np.allclose(R[2:-2, 2:-2], 2 * 0.01, rtol=1e-2)


def test_curl_confidence_formula_e_faixa():
    y, x = np.mgrid[0:20, 0:20].astype(float) * 0.01
    n = np.stack([y, -x, np.ones_like(x)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    eps = 0.02
    w = curl_confidence(n, epsilon=eps, eta=1.0)
    R = curl_map(n)
    assert np.allclose(w[5, 5], eps**2 / (eps**2 + R[5, 5] ** 2))
    assert np.all((w > 0) & (w <= 1))


def test_normal_nan_zera_a_confianca_dos_vizinhos():
    n = normals_from_height(np.zeros((10, 10)))
    n[5, 5] = np.nan
    w = curl_confidence(n, epsilon=0.01)
    assert np.isfinite(w).all()
    assert w[5, 5] == 0 and w[5, 4] == 0 and w[4, 5] == 0
    assert w[0, 0] == pytest.approx(1.0)


def test_combine_modos():
    wr = np.full((3, 3), 0.5)
    wc = np.full((3, 3), 0.4)
    assert np.allclose(combine_confidence(wr, wc, "residual"), 0.5)
    assert np.allclose(combine_confidence(wr, wc, "curl"), 0.4)
    assert np.allclose(combine_confidence(wr, wc, "product"), 0.2)
    with pytest.raises(ValueError):
        combine_confidence(wr, wc, "outro")


# --- item 9: intensidades das luzes (E^i) ------------------------------------

from synthetic_utils import gaussian_bump, render_lambertian, ring_lights  # noqa: E402

from hybrid_stereo_method.photometric.wps import (  # noqa: E402
    divide_by_light_intensities,
    estimate_normals_argmax_lstsq_robust,
    load_light_intensities,
)


def _erro_medio(n_est, n_gt):
    v = np.isfinite(n_est).all(axis=-1)
    cos = np.clip(np.sum(n_est[v] * n_gt[v], axis=-1), -1, 1)
    return float(np.degrees(np.arccos(cos)).mean())


def test_intensidades_diferentes_sao_compensadas():
    n_gt = normals_from_height(gaussian_bump(32, amplitude=4.0))
    lights = ring_lights(6, tilt_deg=30.0)
    E = np.array([1.0, 0.5, 2.0, 1.5, 0.8, 1.2])
    imgs = [Ei * render_lambertian(n_gt, L, albedo=100.0) for Ei, L in zip(E, lights, strict=True)]
    n_sem, *_ = estimate_normals_argmax_lstsq_robust(imgs, lights, {})
    n_com, *_ = estimate_normals_argmax_lstsq_robust(divide_by_light_intensities(imgs, E), lights, {})
    assert _erro_medio(n_sem, n_gt) > 5.0
    assert _erro_medio(n_com, n_gt) < 0.5


def test_load_light_intensities(tmp_path):
    assert load_light_intensities(None, 4) is None
    assert np.allclose(load_light_intensities([1, 2, 3, 4], 4), [1, 2, 3, 4])
    np.save(tmp_path / "E.npy", np.array([2.0, 2.0]))
    assert np.allclose(load_light_intensities(str(tmp_path / "E.npy"), 2), [2, 2])
    with pytest.raises(ValueError):
        load_light_intensities([1, 2], 3)
    with pytest.raises(ValueError):
        load_light_intensities([1, 0], 2)
