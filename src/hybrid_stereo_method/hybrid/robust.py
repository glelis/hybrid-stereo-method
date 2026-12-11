"""Integração robusta: repesagem iterativa (IRLS) das equações do integrador.

Spec: docs/superpowers/specs/2026-12-11-integracao-robusta-design.md.

A integração é um mínimos quadrados com duas famílias de equações: inclinação (EF, por
célula) e âncora (EM, por vértice). Uma equação muito errada puxa a solução com força
proporcional ao quadrado do erro. Aqui cada equação recebe um fator robusto φ(r/s) do
seu resíduo contra a solução corrente (estimador M: Tukey ou Huber, constantes padrão
de 95 % de eficiência gaussiana), com a escala s tirada da própria cena (MAD).
"""
from __future__ import annotations

import numpy as np

TUKEY_C = 4.685
HUBER_K = 1.345
MAD_TO_SIGMA = 1.4826

# Sinal de cada eixo de dZ no frame do array lido de beg-G.fni (fixado pelo teste de
# ida e volta em tests/test_robust_roundtrip.py: +1, +1 para sy = ±1; trocar
# qualquer um dos dois faz o teste falhar). beg-H.fni traz o peso sem ζ.
_SX = 1.0
_SY = 1.0


def mad_scale(r: np.ndarray, mask: np.ndarray) -> float:
    """1,4826 · mediana de |r − mediana(r)| sobre ``mask`` (0 se vazio)."""
    v = np.asarray(r)[mask]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    return float(MAD_TO_SIGMA * np.median(np.abs(v - np.median(v))))


def tukey_weights(u: np.ndarray, c: float = TUKEY_C) -> np.ndarray:
    u = np.abs(np.asarray(u, dtype=float))
    return np.where(u < c, (1.0 - (u / c) ** 2) ** 2, 0.0)


def huber_weights(u: np.ndarray, k: float = HUBER_K) -> np.ndarray:
    u = np.abs(np.asarray(u, dtype=float))
    with np.errstate(divide="ignore"):
        return np.where(u <= k, 1.0, k / np.maximum(u, 1e-300))


def robust_factors(
    r: np.ndarray, mask: np.ndarray, function: str, c: float | None, floor: float
) -> tuple[np.ndarray, float]:
    """Fator em [floor, 1] dentro de ``mask`` e 1 fora; devolve (fator, escala s)."""
    f = np.ones(np.shape(r), dtype=float)
    s = mad_scale(r, mask)
    if not np.isfinite(s) or s <= 0.0:
        return f, s
    u = np.asarray(r, dtype=float)[mask] / s
    if function == "tukey":
        w = tukey_weights(u, TUKEY_C if c is None else c)
    elif function == "huber":
        w = huber_weights(u, HUBER_K if c is None else c)
    else:
        raise ValueError(f"função robusta desconhecida: {function!r}")
    f[mask] = np.maximum(np.nan_to_num(w, nan=0.0), floor)
    return f, s


def anchor_residuals(H: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """r = H₀ − Z nos vértices; máscara = peso > 0 e tudo finito."""
    h, w = H[..., 0], H[..., 1]
    r = h - Z
    m = np.isfinite(h) & np.isfinite(w) & (w > 0) & np.isfinite(Z)
    return np.where(m, r, 0.0), m


def cell_gradient(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dZ/dX, dZ/dY por célula: média das duas diferenças de vértices de cada eixo."""
    gx = 0.5 * ((Z[:-1, 1:] - Z[:-1, :-1]) + (Z[1:, 1:] - Z[1:, :-1]))
    gy = 0.5 * ((Z[1:, :-1] - Z[:-1, :-1]) + (Z[1:, 1:] - Z[:-1, 1:]))
    return _SX * gx, _SY * gy


def slope_residuals(G: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """r = ‖G[..., :2] − ∇Z‖ por célula; máscara = peso > 0 e tudo finito."""
    gx, gy = cell_gradient(Z)
    dx = G[..., 0] - gx
    dy = G[..., 1] - gy
    r = np.hypot(dx, dy)
    m = np.isfinite(r) & np.isfinite(G[..., 2]) & (G[..., 2] > 0)
    return np.where(m, r, 0.0), m


def max_change(new: np.ndarray, old: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    return float(np.max(np.abs(new[mask] - old[mask])))


def load_solved_system(iters_dir) -> tuple[np.ndarray, np.ndarray | None]:
    """Sistema que o C resolveu no nível 0: (G (H, W, 3), H (H+1, W+1, 2) ou None).

    ``G`` = ``level-00/beg-G.fni``: inclinações já escaladas (slopes_scale) e peso.
    ``H`` = ``level-00/beg-H.fni``: âncoras e peso, se houve ``-hints``.
    Reintegrar com ``slopes_scale`` (1, 1), ``hints_map=H`` e o mesmo ζ reproduz a altura.
    """
    from pathlib import Path

    from hybrid_stereo_method.infrastructure.io.image_io import read_fni_to_image_array

    lv = Path(iters_dir) / "level-00"
    G = read_fni_to_image_array(lv / "beg-G.fni")
    h_path = lv / "beg-H.fni"
    H = read_fni_to_image_array(h_path) if h_path.exists() else None
    return G, H
