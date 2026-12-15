"""Texturas melon14 (produto de dois ruídos) e contraste para o libmultifok.

melon14 = noise01 × noise04, ambos uint16 normalizados por 65535, em [0, 1].
O contraste t' = m + c·(t − m), com m a média de melon14, reduz a amplitude
da textura sem alterar a média; para c ≤ 1 os valores ficam em [0, 1].
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

RAIZ = Path(__file__).resolve().parents[3]
PASTA_NOISE = RAIZ / "data/raw/datasets/tools/libmultifok-textures"
PASTA_TEXTURAS = RAIZ / "data/tools/libmultifok/texturas"
MAX_16 = 65535


def _le_ruido(nome: str) -> np.ndarray:
    """Lê um PNG de 16 bits em escala de cinza e normaliza para [0, 1]."""
    im = np.array(Image.open(PASTA_NOISE / nome)).astype(np.uint16)
    return im / MAX_16


def melon14() -> np.ndarray:
    """Produto noise01 × noise04 como float64 1024×1024 em [0, 1]."""
    return _le_ruido("noise01.png") * _le_ruido("noise04.png")


def com_contraste(t: np.ndarray, c: float) -> np.ndarray:
    """Aplica t' = m + c·(t − m), mantendo a média m de t. Não faz recorte."""
    m = t.mean()
    return m + c * (t - m)


def _tem_gama_linear(caminho: Path) -> bool:
    """True se o PNG traz gAMA = 1.0 (o renderer decodifica linear só com ele)."""
    return Image.open(caminho).info.get("gamma") == 1.0


def arquivo_textura(c: float, pasta: Path = PASTA_TEXTURAS) -> Path:
    """Devolve o PNG 16 bits de melon14 com contraste c, gravando-o se faltar.

    Nome: melon14-c{c:.2f}.png dentro de `pasta`. O PNG leva gAMA = 1.0
    (sem sRGB): sem o chunk, o libimg decodifica com gamma BT709 e distorce
    os valores. Um arquivo existente sem gAMA linear é regravado.
    """
    caminho = Path(pasta) / f"melon14-c{c:.2f}.png"
    if caminho.exists() and _tem_gama_linear(caminho):
        return caminho
    t = com_contraste(melon14(), c)
    if t.min() < 0.0 or t.max() > 1.0:
        raise ValueError(f"contraste c={c} leva a textura para fora de [0, 1]")
    caminho.parent.mkdir(parents=True, exist_ok=True)
    quantizado = np.round(t * MAX_16).astype(np.uint16)
    info = PngImagePlugin.PngInfo()
    info.add(b"gAMA", struct.pack(">I", 100000))  # gamma 1.0 × 100000
    # gravação atômica: processos concorrentes nunca veem um PNG parcial
    tmp = caminho.with_name(f"{caminho.name}.{os.getpid()}.tmp")
    try:
        Image.fromarray(quantizado).save(tmp, format="PNG", pnginfo=info)
        os.replace(tmp, caminho)
    finally:
        tmp.unlink(missing_ok=True)
    return caminho
