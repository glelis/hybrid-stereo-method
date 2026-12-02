from math import cos, floor, pi
import numpy as np

def quadratic_interpolation_weights(nframes, k_fuzzy):
    """Coeficientes da interpolação quadrática ponderada no índice fracionário k_fuzzy.

    O valor interpolado é linear nas amostras: v = sum_j c[j] * val[k0 + j]. Devolve
    (k0, c), para que um único conjunto de coeficientes sirva a vários canais.
    """
    # Passo 1: Calcular o índice inteiro mais próximo de k_fuzzy
    kint = int(floor(k_fuzzy + 0.5))

    # Passo 2: Definir a janela de interpolação
    if kint <= 1:
        k0 = 0
        k1 = 2
    elif kint >= nframes - 2:
        k0 = nframes - 3
        k1 = nframes - 1
    else:
        k0 = kint - 2
        k1 = kint + 2

    m = k1 - k0 + 1

    # Passo 3: Calcular a diferença fracionária s
    s = k_fuzzy - kint
    assert -0.5 <= s <= 0.5

    # Passo 4: abscissas da janela
    x = np.arange(k0, k0 + m, dtype=np.float64)

    # Passo 5: Calcular os pesos w (janela de Hann centrada em k_fuzzy com
    # meia-largura 0.5*(m+1): peso 1 no centro, decaindo a 0 na borda da janela)
    a = pi / (0.5 * (m + 1))
    w = 0.5 * (1 + np.cos(a * (x - k_fuzzy)))

    # Passo 6: Regressão quadrática ponderada, v = [1 k k^2] (X'WX)^-1 X'W y
    X = np.vstack([np.ones(m), x, np.square(x)]).T
    XtW = X.T * w
    M = XtW @ X
    try:
        Minv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        # Adicionar regularização para evitar singularidade
        Minv = np.linalg.inv(M + 1e-8 * np.eye(3))

    # Passo 7: coeficientes do valor interpolado em k_fuzzy
    c = np.array([1.0, k_fuzzy, k_fuzzy**2]) @ Minv @ XtW
    return k0, c


def quadratic_interpolation(val, k_fuzzy):
    k0, c = quadratic_interpolation_weights(len(val), k_fuzzy)
    return float(c @ np.asarray(val[k0 : k0 + len(c)], dtype=np.float64))


def linear_interpolation(val, k_fuzzy):
    nframes = len(val)

    # Passo 1: Calcular o índice inteiro mais próximo de k_fuzzy
    kint = int(floor(k_fuzzy))

    # Passo 2: Definir os índices de interpolação
    if kint < 0:
        k0 = 0
        k1 = 1
    elif kint >= nframes - 1:
        k0 = nframes - 2
        k1 = nframes - 1
    else:
        k0 = kint
        k1 = kint + 1

    # Passo 3: Calcular a diferença fracionária s
    s = k_fuzzy - k0
    assert 0 <= s <= 1

    # Passo 4: Calcular o valor interpolado
    vsel = (1 - s) * val[k0] + s * val[k1]

    # Passo 5: Retornar o valor interpolado
    return vsel
