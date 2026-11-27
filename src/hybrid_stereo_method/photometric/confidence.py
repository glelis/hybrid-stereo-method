"""Confiança do gradiente do EF pela consistência do rotacional (tese, cap. 5).

Um campo de gradiente G = (Gx, Gy) que vem de uma altura Z tem rotacional nulo:
dGy/dx - dGx/dy = 0. Normais erradas (bordas de objetos, pixels que misturam
duas superfícies, reflexos não rejeitados) produzem G localmente não integrável.
O rotacional é estimado no centro de cada pixel por diferenças centradas,

    R[x,y] = (Gy[x+1,y] - Gy[x-1,y]) / 2 - (Gx[x,y+1] - Gx[x,y-1]) / 2,

e a confiança é W = eps^2 / (eps^2 + eta R^2), em (0, 1].

O sinal da convenção de y (imagem y-baixo × cena y-cima) troca o sinal de R
mas não |R|, então a confiança não depende dela.

Avaliação (revisoes/2026-11-27-divergencias na tese): com eps da ordem do
rotacional típico de um pixel bom (mediana de |R|, ~2e-6 nos sintéticos) o
escore vira binário e piora a integração; com eps ~ percentil 90 de |R| num
conjunto de referência (0,015 no stQ-melon14) ele melhora os quatro conjuntos.
"""
from __future__ import annotations

import numpy as np

CONFIDENCE_MODES = ("residual", "curl", "product")


def curl_map(normals: np.ndarray) -> np.ndarray:
    """Rotacional discreto R (H, W) do gradiente derivado das normais (H, W, 3).

    Gradiente: Gx = -nx/nz, Gy = -ny/nz (eixo x = colunas, y = linhas). Bordas
    replicadas. NaN em qualquer normal do estêncil propaga NaN para R.
    """
    n = np.asarray(normals, dtype=np.float64)[..., :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        gx = -n[..., 0] / n[..., 2]
        gy = -n[..., 1] / n[..., 2]
    gxp = np.pad(gx, 1, mode="edge")
    gyp = np.pad(gy, 1, mode="edge")
    dgy_dx = (gyp[1:-1, 2:] - gyp[1:-1, :-2]) / 2.0
    dgx_dy = (gxp[2:, 1:-1] - gxp[:-2, 1:-1]) / 2.0
    return dgy_dx - dgx_dy


def curl_confidence(normals: np.ndarray, epsilon: float, eta: float = 1.0) -> np.ndarray:
    """W = eps^2 / (eps^2 + eta R^2); 0 onde R não é finito (normal ausente no estêncil)."""
    if epsilon <= 0:
        raise ValueError(f"curl epsilon must be > 0, got {epsilon}")
    if eta < 0:
        raise ValueError(f"curl eta must be >= 0, got {eta}")
    R = curl_map(normals)
    e2 = float(epsilon) ** 2
    with np.errstate(invalid="ignore"):
        w = e2 / (e2 + float(eta) * R**2)
    w = np.where(np.isfinite(w), w, 0.0)
    # o próprio pixel sem normal também não tem confiança
    w[~np.isfinite(np.asarray(normals)[..., :3]).all(axis=-1)] = 0.0
    return w


def combine_confidence(residual: np.ndarray, curl: np.ndarray, mode: str) -> np.ndarray:
    """Escolhe/combina o escore do resíduo (por pixel) e o do rotacional (entre vizinhos)."""
    if mode == "residual":
        return np.asarray(residual)
    if mode == "curl":
        return np.asarray(curl)
    if mode == "product":
        return np.asarray(residual) * np.asarray(curl)
    raise ValueError(f"photometric.confidence.method must be one of {CONFIDENCE_MODES}, got {mode!r}")
