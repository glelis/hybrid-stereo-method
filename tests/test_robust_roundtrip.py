"""Ida e volta pelo sistema que o C grava em level-00 (fixa as convenções de sinal)."""
import dataclasses

import numpy as np
import pytest

from hybrid_stereo_method.hybrid import robust as R
from hybrid_stereo_method.hybrid.integrate import (
    DEFAULT_EXECUTABLE,
    integrate_normals_to_height,
    integrate_slopes_to_height,
)
from hybrid_stereo_method.hybrid.main import build_integration_config

needs_binary = pytest.mark.skipif(
    not DEFAULT_EXECUTABLE.exists(),
    reason="binário C não compilado (cd csrc/integrate_recursive && make)",
)

N = 32
PIX = 1.8


def paraboloid_normals(n: int = N) -> np.ndarray:
    """Normais de z = 0,02·((x−c)² + 0,5·(y−c)²) nos centros de célula, frame numpy."""
    yc, xc = np.mgrid[0:n, 0:n].astype(float) + 0.5
    c = n / 2.0
    gx = 0.04 * (xc - c)
    gy = 0.02 * (yc - c)
    v = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _cfg(sy: float, hints: bool):
    return build_integration_config(
        {
            "slopes_scale": [1.0, sy],
            "pixel_size": PIX,
            "use_hints": hints,
            "initial_method": "hints" if hints else "zero",
        },
        debug=False,
    )


@needs_binary
@pytest.mark.parametrize("sy", [1.0, -1.0])
def test_reintegrate_from_solved_system_reproduces_height(tmp_path, sy):
    rng = np.random.default_rng(3)
    cfg = _cfg(sy, True)
    z0 = integrate_normals_to_height(
        paraboloid_normals(), tmp_path / "a", "r", config=_cfg(sy, False)
    )
    hints = np.stack([z0 + rng.normal(0, 0.5, z0.shape), np.full(z0.shape, 0.5)], axis=-1)
    z1 = integrate_normals_to_height(
        paraboloid_normals(), tmp_path / "b", "r", config=cfg, hints_map=hints, hints_weight=0.3
    )
    G, H = R.load_solved_system(tmp_path / "b" / "r-iters")
    assert H is not None
    cfg2 = dataclasses.replace(cfg, slopes_scale=(1.0, 1.0), report_step=0)
    z2 = integrate_slopes_to_height(
        G, tmp_path / "c", "r", config=cfg2, hints_map=H, hints_weight=0.3
    )
    assert np.allclose(z1, z2, atol=1e-6 * np.ptp(z1))


@needs_binary
@pytest.mark.parametrize("sy", [1.0, -1.0])
def test_slope_residual_zero_on_integrable_field(tmp_path, sy):
    z = integrate_normals_to_height(paraboloid_normals(), tmp_path, "r", config=_cfg(sy, False))
    G, H = R.load_solved_system(tmp_path / "r-iters")
    assert H is None
    r, m = R.slope_residuals(G, z)
    gnorm = np.linalg.norm(G[..., :2], axis=-1)
    assert np.median(r[m]) < 1e-3 * np.median(gnorm[m])
