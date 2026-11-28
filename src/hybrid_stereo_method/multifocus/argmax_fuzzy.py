import csv
import logging
import os

import numpy as np

from hybrid_stereo_method.multifocus.utils import normalize

# Confiança W^em do máximo interpolado (revisoes/2026-11-27-divergencias, item 3, na tese):
#   sharpness            : |a2| / mu~ normalizada mín.-máx. na imagem (comportamento antigo).
#                          Invariante ao contraste: ordena bem os pixels, mas não distingue
#                          "pico agudo" de "não há sinal" (cena sem textura).
#   sharpness_x_strength : sharpness x c1, c1 = mu~ / (mu~ + eps1) (força absoluta do pico,
#                          tese cap. 4). Empata com sharpness nos conjuntos com textura e vai
#                          a ~0 sem textura, dispensando a regra manual "sem textura, zeta = 0".
WEM_METHODS = ("sharpness", "sharpness_x_strength")
# mediana de mu~ (indicador normalizado pelo máximo da pilha) no stQ-melon14 (C1)
DEFAULT_STRENGTH_EPSILON = 0.25


def peak_strength(fnoc: np.ndarray, epsilon: float) -> np.ndarray:
    """c1 = mu~ / (mu~ + eps1), 0 onde mu~ <= 0 (pixel sem pico)."""
    if epsilon <= 0:
        raise ValueError(f"multifocus.confidence.strength_epsilon must be > 0, got {epsilon}")
    mu = np.maximum(np.asarray(fnoc, dtype=np.float64), 0.0)
    return mu / (mu + float(epsilon))


def compute_argmax_fuzzy(
    focus_indicator_stack: np.ndarray,
    debug: bool,
    debug_data_path: str,
    fuzzy_params: dict = None,
    z_positions=None,
    confidence_params: dict = None,
) -> tuple:
    """
    Calcula o argmax difuso (fuzzy) para uma pilha de indicadores de foco e confiança.

    Args:
        focus_indicator_stack (list[np.ndarray]): Pilha de imagens com medidas de foco.

    Returns:
        tuple: Duas imagens, iSel e wSel em [0, 1] contendo, respectivamente,
               os valores de argmax fuzzy e as confiabilidades associadas.

    confidence_params: bloco multifocus.confidence ({method, strength_epsilon});
    None = sharpness_x_strength com eps1 = DEFAULT_STRENGTH_EPSILON.
    """
    confidence_params = confidence_params or {}
    wem_method = confidence_params.get("method", "sharpness_x_strength")
    if wem_method not in WEM_METHODS:
        raise ValueError(f"multifocus.confidence.method must be one of {WEM_METHODS}, got {wem_method!r}")
    strength_epsilon = float(confidence_params.get("strength_epsilon", DEFAULT_STRENGTH_EPSILON))

    if debug:
        # Cria um arquivo CSV para salvar informações de depuração
        if not os.path.exists(debug_data_path):
            os.makedirs(debug_data_path)
        with open(os.path.join(debug_data_path, "debug.csv"), "w", newline="") as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(
                [
                    "pixel_i",
                    "pixel_j",
                    "focus_values",
                    "x_list",
                    "y_list",
                    "w_list",
                    "k_fuzzy",
                    "conf",
                    "fnoc",
                    "A",
                    "B",
                    "C",
                ]
            )

    logging.debug(
        f"Calculating argmax fuzzy for array {focus_indicator_stack.shape}, min_all: {np.min(focus_indicator_stack)}, max_all: {np.max(focus_indicator_stack)}"
    )

    # Dimensões da pilha de foco
    _, height, width = focus_indicator_stack.shape

    # Inicializa as imagens de resultado e confiança com zeros (tipo float64)
    iSel = np.zeros((height, width), dtype=np.float64)
    wSel = np.zeros((height, width), dtype=np.float64)
    peak = np.zeros((height, width), dtype=np.float64)

    # Itera sobre cada pixel das imagens
    for i in range(height):
        for j in range(width):
            # Extrai as medidas de foco para o pixel atual ao longo dos frames
            focus_values = np.array([frame[i, j] for frame in focus_indicator_stack])

            # Calcula o argmax fuzzy e a confiança para o pixel atual
            iSel[i, j], wSel[i, j], peak[i, j] = compute_argmax_fuzzy_1d(
                focus_values, [i, j], debug, debug_data_path, fuzzy_params, z_positions,
                return_peak=True,
            )

            # normaliza o indicador de foco pixel por pixel e salvando na pilha de indicadores de foco
    #            if np.max(focus_values) == 0:
    #                focus_values_normalized = focus_values
    #            else:
    #                focus_values_normalized = [val /np.max(focus_values) for val in focus_values]
    #
    #            for k in range(n_frames):
    #                focus_indicator_stack[k, i, j] = focus_values_normalized[k]

    wSel = normalize(wSel)
    if wem_method == "sharpness_x_strength":
        # sem renormalizar: a média baixa de c1 numa cena sem textura é o sinal útil
        wSel = wSel * peak_strength(peak, strength_epsilon)

    return iSel, wSel


def find_index_of_max_sum(focus_values: np.array) -> int:
    """
    Encontra o índice do valor máximo da soma de três elementos consecutivos em uma lista de valores de foco.

    Args:
        focus_values (np.array): Lista ou array de valores de foco.

    Returns:
        int: O índice do valor máximo da soma de três elementos consecutivos.
    """
    max_sum = -np.inf
    max_index = -1
    for i in range(1, len(focus_values) - 1):
        current_sum = focus_values[i - 1] + focus_values[i] + focus_values[i + 1]
        if current_sum > max_sum:
            max_sum = current_sum
            max_index = np.argmax([focus_values[i - 1], focus_values[i], focus_values[i + 1]])
            index = i + max_index - 1
    return index


def calculate_weights(focus_values: np.array) -> np.array:
    """
    Calculate weights for the focus values. Higher focus values will have higher weights.

    Args:
        focus_values (list): List of focus values.

    Returns:
        list: List of weights corresponding to the focus values.
    """
    total_focus = sum(focus_values)
    if total_focus == 0:
        return [1] * len(focus_values)  # Avoid division by zero, return equal weights
    # Add small regularization to avoid zero weights which can cause SVD to not converge
    return [(value / total_focus) + 1e-6 for value in focus_values]


def compute_argmax_fuzzy_1d(
    focus_values, pixel_location, debug, debug_data_path, fuzzy_params=None, z_positions=None,
    return_peak=False,
):
    """Máximo interpolado da curva de foco de um pixel (tese, seção Máximos Interpolados).

    z_positions: cotas Z_j dos planos de foco. Se dadas, a parábola é ajustada sobre
    (Z_j, mu_j), como na tese, e o vértice Z* é convertido de volta para índice
    fracionário (interpolação linear em Z_j); com passo uniforme o índice é idêntico
    ao do ajuste sobre j. Se None, ajusta sobre os índices j (comportamento antigo).
    A confiança |a2| / mu(Z*) fica nas unidades do domínio do ajuste.
    return_peak: devolve também mu~ = mu(Z*) (0 sem pico), usado em c1.
    """
    if fuzzy_params is None:
        fuzzy_params = {}
    
    n = len(focus_values)
    k_max = find_index_of_max_sum(focus_values)

    if focus_values[k_max] == 0:
        return (n / 2, 0, 0.0) if return_peak else (n / 2, 0)

    # Calcula o raio r da regressão
    r_max = fuzzy_params.get("r_max", 2)
    r = r_max
    if k_max - r < 0:
        r = k_max
    elif k_max + r >= n:
        r = n - k_max - 1
    if r <= 0:
        r = 1

    # m = 2*r+1 #numero de pontos da regressao

    assert n >= 2 * r + 1, "insuficient images"

    # Escolha k0 e k1, de modo que k1-k0=2r e k0..k1, esta contigo em 0..n-1
    k0 = k_max - r  # ponto inicial da regressao
    k1 = k_max + r  # ponto final da regressao
    # ajusta k0 e k1 para que estejam dentro do intervalo
    if k0 < 0:
        r = r - 1
        k1 = k1 - k0
        k0 = 0
    if k1 >= n:
        k0 = k0 - (k1 - n + 1)
        k1 = n - 1

    # considera todas as imagens
    # k0 = 0
    # k1 = n -1

    # aproxima uma funcao de segundo grau nos valores focus_values[k0..k1]
    if z_positions is not None:
        z_positions = np.asarray(z_positions, dtype=np.float64)
        # centrado no plano do máximo discreto, para o polyfit ficar bem condicionado
        z_ref = z_positions[k_max]
        x_list = [float(z_positions[i] - z_ref) for i in range(k0, k1 + 1)]
    else:
        x_list = [i for i in range(k0, k1 + 1)]  # posicao dos pontos
    y_list = [(focus_values[i]) for i in range(k0, k1 + 1)]
    w_list = calculate_weights(focus_values[k0 : k1 + 1])

    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            A, B, C = tuple(
                np.polyfit(x_list, y_list, 2, w=w_list)
            )  # coeficientes da funcao de segundo grau
    except np.linalg.LinAlgError:
        try:
            A, B, C = tuple(
                np.polyfit(x_list, y_list, 2)
            )
        except np.linalg.LinAlgError:
            # If all fits fail, fallback to returning the max index
            return (k_max, 0, 0.0) if return_peak else (k_max, 0)

    polyfit_epsilon = fuzzy_params.get("polyfit_epsilon", 1.0e-9)
    # o limiar de degeneração vale em unidades de índice: A em Z vira A * passo^2
    A_idx = A * float(np.median(np.diff(z_positions))) ** 2 if z_positions is not None else A
    if A > 0 or abs(A_idx) < polyfit_epsilon:  # se a funcao for convexa ou muito proxima de zero
        # Marcador degenerado unificado: mesmo valor usado quando o foco
        # máximo é zero (frame central, confiança 0), evitando dois valores
        # físicos distintos de zMos para o mesmo conceito de "sem dado".
        k_fuzzy = n / 2
        conf = 0
        fnoc = 0

    else:  # calcula o ponto de maximo da funcao
        k_fuzzy = -B / (2 * A)  # ponto de maximo da funcao x
        if z_positions is not None:
            # vértice em Z -> índice fracionário (fora da pilha: satura nas pontas)
            k_fuzzy = float(np.interp(k_fuzzy + z_ref, z_positions, np.arange(n)))
        # garante que o ponto esta no dominio valido de indices de frame [0, n-1]
        k_fuzzy = max(0.0, min(n - 1, k_fuzzy))

        fnoc = -(B**2) / (4 * A) + C  # valor do foco funcao no ponto maximo y(x)
        # conf = conf/(3*(rlap**2)) #normaliza a confianca
        if fnoc < 0:
            conf = 0
            # k_fuzzy = 0
        else:
            # conf = 1/(fnoc) #confianca do ponto de minimo
            conf = abs(A) / fnoc  # confianca do ponto de maximo

    if debug:
        # Save debug information to a CSV file
        with open(os.path.join(debug_data_path, "debug.csv"), "a", newline="") as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(
                [
                    pixel_location[0],
                    pixel_location[1],
                    [float(focus_values[i]) for i in range(len(focus_values))],
                    [int(x) for x in x_list],
                    [float(y) for y in y_list],
                    [float(w) for w in w_list],
                    float(k_fuzzy),
                    float(conf),
                    float(fnoc),
                    float(A),
                    float(B),
                    float(C),
                ]
            )

    if return_peak:
        return k_fuzzy, conf, float(max(fnoc, 0.0))
    return k_fuzzy, conf
