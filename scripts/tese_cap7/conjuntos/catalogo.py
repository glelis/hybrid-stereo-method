"""Catálogo declarativo dos conjuntos sintéticos (um fator por vez).

Cada conjunto é identificado por Conjunto.nome(); a geração, a calibração e as
execuções posteriores usam esse nome como chave.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

HS, KR = 2, 7  # alterados só pela decisão da Task 7

ALTURA = 384        # linhas da imagem (512x384)
LARGURA = 512
# Token de resolução do nome: a avaliação só exclui a faixa de escala de 38 linhas do topo dos PNGs
# (loaders.scale_band_rows) se o nome da pasta tiver WxH. Vale só para o tamanho padrão.
TOKEN_TAMANHO = f"{LARGURA:04d}x{ALTURA:04d}"
Z_MIN = 20.0

# Extensão em z de cada cena (make_images.py de Stolfi)
_EXTENSAO = {
    "Q": 2 * ALTURA / 3,
    "R": 50.0, "F": 50.0, "T": 50.0,
    "D": float(ALTURA), "B": float(ALTURA), "C": float(ALTURA), "P": float(ALTURA),
}

NIVEIS_CONTRASTE = (0.0, 0.25, 0.5, 1.0)
NIVEIS_GLOSS = (0.0, 0.25, 0.5, 0.9)
NIVEIS_AMBIENTE = (0.0, 0.1, 0.25)
# 9 e não 6: com N=6 em Q o zf_min seria < 0 (renderizador exige Z >= 0, multifok_scene_raytrace.c:61)
NIVEIS_FOCOS = (9, 12, 24)
CENAS = ("D", "B", "C", "P", "R", "F", "T")
SEEDS = (None,) + tuple(range(1, 10))


@dataclass(frozen=True)
class Conjunto:
    cena: str = "Q"
    contraste: float = 1.0
    gloss: float = 0.0
    ambiente: float = 0.0
    n_focos: int = 12
    seed: int | None = None
    hs: int = HS
    kr: int = KR

    def nome(self) -> str:
        s = "NA" if self.seed is None else f"{self.seed:02d}"
        return (f"g{self.cena}-{TOKEN_TAMANHO}-c{self.contraste:.2f}-g{self.gloss:.2f}-a{self.ambiente:.2f}"
                f"-f{self.n_focos}-s{s}-hs{self.hs:02d}-kr{self.kr:02d}")

    def z_faixa(self) -> tuple[float, float]:
        return (Z_MIN, Z_MIN + _EXTENSAO[self.cena])

    def focos(self) -> tuple[float, float, float, float]:
        """(zf_min, zf_max, passo, df): focos de zMin - passo/2 a zMax + passo/2."""
        z0, z1 = self.z_faixa()
        passo = (z1 - z0) / (self.n_focos - 2)
        return (z0 - passo / 2, z1 + passo / 2, passo, 2 * passo)


BASE = Conjunto()


def catalogo() -> list[tuple[str, Conjunto]]:
    """Lista (grupo, conjunto); pode conter repetições entre grupos."""
    itens: list[tuple[str, Conjunto]] = [("base", BASE)]
    itens += [("contraste", replace(BASE, contraste=c)) for c in NIVEIS_CONTRASTE if c != BASE.contraste]
    itens += [("gloss", replace(BASE, gloss=g)) for g in NIVEIS_GLOSS if g != BASE.gloss]
    itens += [("ambiente", replace(BASE, ambiente=a)) for a in NIVEIS_AMBIENTE if a != BASE.ambiente]
    itens += [("focos", replace(BASE, n_focos=n)) for n in NIVEIS_FOCOS if n != BASE.n_focos]
    itens += [("grade", replace(BASE, contraste=c, gloss=g))
              for c in NIVEIS_CONTRASTE for g in NIVEIS_GLOSS]
    itens += [("cena", replace(BASE, cena=x)) for x in CENAS]
    itens += [("replica", replace(BASE, cena="F", seed=s)) for s in SEEDS]
    return itens


def unicos() -> list[Conjunto]:
    """Conjuntos sem repetição, na ordem do catálogo."""
    vistos: dict[Conjunto, None] = {}
    for _, c in catalogo():
        vistos.setdefault(c, None)
    return list(vistos)


def amostragem_etapa0() -> list[Conjunto]:
    """BASE com (hs, kr) = (1,7), (2,7), (2,10)."""
    return [replace(BASE, hs=h, kr=k) for h, k in ((1, 7), (2, 7), (2, 10))]
