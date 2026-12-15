"""Laço IRLS da integração e a opção hybrid.integration.robust."""
import copy
import json

import numpy as np
import pytest

from hybrid_stereo_method.hybrid import robust as R
from hybrid_stereo_method.hybrid.integrate import (
    DEFAULT_EXECUTABLE,
    integrate_normals_to_height,
)
from hybrid_stereo_method.hybrid.main import build_integration_config
from hybrid_stereo_method.hybrid.rerun import check_upstream_compatible
from hybrid_stereo_method.hybrid.stages import run_integration_stage

needs_binary = pytest.mark.skipif(
    not DEFAULT_EXECUTABLE.exists(),
    reason="binário C não compilado (cd csrc/integrate_recursive && make)",
)

N = 48
AX, AY = 0.05, -0.03


def plane_normals(n: int = N) -> np.ndarray:
    v = np.array([-AX, -AY, 1.0]) / np.sqrt(1 + AX**2 + AY**2)
    return np.broadcast_to(v, (n, n, 3)).copy()


def plane_vertices(n: int = N) -> np.ndarray:
    y, x = np.mgrid[0 : n + 1, 0 : n + 1].astype(float)
    return AX * x + AY * y + 10.0


def _cfg(hints: bool):
    return build_integration_config(
        {"slopes_scale": [1.0, 1.0], "use_hints": hints,
         "initial_method": "hints" if hints else "zero"},
        debug=False,
    )


def _first(tmp_path, hints):
    """1ª integração (a de hoje); devolve a pasta -iters e a altura."""
    kw = {}
    if hints is not None:
        kw = {"hints_map": hints, "hints_weight": 0.3}
    z = integrate_normals_to_height(
        plane_normals(), tmp_path, "height", config=_cfg(hints is not None), **kw
    )
    return tmp_path / "height-iters", z


def _rmse_plane(z):
    gt = plane_vertices()
    d = (z - z.mean()) - (gt - gt.mean())
    return float(np.sqrt(np.mean(d**2)))


def test_parse_defaults_and_validation():
    rc = R.parse_robust_config({})
    assert (rc.enabled, rc.family, rc.function, rc.c, rc.max_iter, rc.tol, rc.floor) == (
        False, "both", "tukey", None, 5, 0.01, 0.001)
    assert R.parse_robust_config(None) == rc
    for bad in ({"family": "x"}, {"function": "cauchy"}, {"max_iter": 0},
                {"tol": 0}, {"floor": 0}, {"floor": 1.0}, {"unknown": 1}):
        with pytest.raises(ValueError):
            R.parse_robust_config(bad)


@needs_binary
def test_outlier_anchors_rejected(tmp_path):
    rng = np.random.default_rng(7)
    gt = plane_vertices()
    h = gt.copy()
    bad = rng.random(h.shape) < 0.01
    h[bad] += 500.0
    hints = np.stack([h, np.ones_like(h)], axis=-1)
    iters, z0 = _first(tmp_path, hints)
    rc = R.parse_robust_config({"enabled": True, "family": "anchors", "function": "tukey"})
    res = R.robust_integrate(iters, tmp_path / "irls", _cfg(True), 0.3, rc)
    assert _rmse_plane(res.height) < 0.5 * _rmse_plane(z0)
    assert np.all(res.factors_Z[bad] < 0.01)
    assert res.factors_G is None
    assert len(res.log) >= 1


@needs_binary
def test_no_valid_anchors_skips_Z(tmp_path):
    gt = plane_vertices()
    hints = np.stack([gt, np.zeros_like(gt)], axis=-1)
    iters, _ = _first(tmp_path, hints)
    rc = R.parse_robust_config({"enabled": True})
    res = R.robust_integrate(iters, tmp_path / "irls", _cfg(True), 0.3, rc)
    assert res.factors_Z is None
    assert res.factors_G is not None


@needs_binary
def test_without_hints_gradients_only(tmp_path):
    iters, _ = _first(tmp_path, None)
    rc = R.parse_robust_config({"enabled": True, "family": "both"})
    res = R.robust_integrate(iters, tmp_path / "irls", _cfg(False), 0.3, rc)
    assert res.factors_Z is None
    assert res.factors_G.shape == (N, N)
    assert np.isfinite(res.height).all()


@needs_binary
def test_loop_keeps_first_integration_files(tmp_path):
    gt = plane_vertices()
    iters, _ = _first(tmp_path, np.stack([gt, np.ones_like(gt)], axis=-1))
    cfg = build_integration_config(
        {"slopes_scale": [1.0, 1.0], "use_hints": True, "initial_method": "hints",
         "report_step": 3}, debug=False)
    rc = R.parse_robust_config({"enabled": True, "max_iter": 2})
    R.robust_integrate(iters, tmp_path / "irls", cfg, 0.3, rc)
    assert (iters / "level-00" / "end-Z.npy").exists()
    assert not list((tmp_path / "irls").rglob("it-*.fni"))


def _stage_fixture(tmp_path, robust):
    out = tmp_path / "run"
    ps = out / "photometric_stereo"
    ps.mkdir(parents=True)
    np.save(ps / "normal_map.npy", plane_normals())
    np.save(ps / "confidence_map.npy", np.ones((N, N)))
    integ = {"slopes_scale": [1.0, 1.0], "use_hints": False, "initial_method": "zero"}
    if robust is not None:
        integ["robust"] = robust
    params = {"hybrid": {"integration": integ},
              "experiment": {"settings": {"debug": False}}}
    return out, params


@needs_binary
def test_stage_disabled_is_identical(tmp_path):
    out_a, p_a = _stage_fixture(tmp_path / "a", None)
    out_b, p_b = _stage_fixture(tmp_path / "b", {"enabled": False})
    run_integration_stage(str(out_a), p_a)
    run_integration_stage(str(out_b), p_b)
    a = (out_a / "integration" / "height_map.npy").read_bytes()
    b = (out_b / "integration" / "height_map.npy").read_bytes()
    assert a == b
    assert not (out_b / "integration" / "robust_log.json").exists()


@needs_binary
def test_stage_enabled_writes_robust_outputs(tmp_path):
    out, p = _stage_fixture(tmp_path, {"enabled": True, "max_iter": 2})
    h = run_integration_stage(str(out), p)
    integ = out / "integration"
    assert (integ / "height_map_irls0.npy").exists()
    assert (integ / "robust_weights_G.npy").exists()
    assert not (integ / "robust_weights_Z.npy").exists()
    log = json.loads((integ / "robust_log.json").read_text())
    assert {"iter", "s_G", "s_Z", "frac_G_lt_0.5", "frac_Z_lt_0.5", "max_change"} <= set(log[0])
    np.testing.assert_array_equal(np.load(integ / "height_map.npy"), h)


def test_stage_rejects_bad_robust_config(tmp_path):
    out, p = _stage_fixture(tmp_path, {"enabled": True, "family": "x"})
    with pytest.raises(ValueError):
        run_integration_stage(str(out), p)


def test_rerun_accepts_robust_key():
    src = {"experiment": {"paths": {}}, "multifocus": {"a": 1}, "photometric": {"b": 2},
           "hybrid": {"integration": {"hints_weight": 0.3}}}
    new = copy.deepcopy(src)
    new["hybrid"]["integration"]["robust"] = {"enabled": True}
    assert check_upstream_compatible(new, src, "integration") == []
