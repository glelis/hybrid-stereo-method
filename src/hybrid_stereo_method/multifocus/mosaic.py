import logging

import numpy as np

from hybrid_stereo_method.multifocus.math_utils import linear_interpolation, quadratic_interpolation_weights


def mosaic(iSel, image_stack: np.array, zFoc: list, interpolation_type: str):
    """
    Generates an all-in-focus image and a depth map from a stack of multi-focus images.

    Parameters:
        iSel (np.array): A 2D array (height x width) containing the fuzzy indices for each pixel.
        image_stack (np.array): A 4D array (n_frames x height x width x channels) representing the stack of multi-focus images.
        zFoc (list): A list of focus distances corresponding to each frame in the image stack.
        interpolation_type (str): The type of interpolation to use. Options are:
            - 'crop': Uses the nearest frame without interpolation.
            - 'quadratic_interpolation': images by weighted quadratic interpolation (5 frames,
              Hann weights), clamped to the range of the window samples; the depth stays linear, the exact inverse of the fuzzy index.
            - 'linear_interpolation': Uses linear interpolation for smoother transitions.

    Returns:
        tuple:
            - sMos (np.array): The all-in-focus image (height x width x channels).
            - zMos (np.array): The depth map (height x width x channels).

    Notes:
        - The function processes each pixel independently, selecting or interpolating the appropriate focus value
          and corresponding pixel intensity from the image stack.
        - The interpolation type determines the method used to compute intermediate values when the focus index is not an integer.
    """

    valid_types = ("crop", "quadratic_interpolation", "linear_interpolation")
    if interpolation_type not in valid_types:
        raise ValueError(
            f"Unknown interpolation_type: {interpolation_type!r}. "
            f"Valid options are: {', '.join(valid_types)}"
        )

    n_frames, height, width, chanels = image_stack.shape

    logging.debug(
        f"Mosaic      height: {height}, width: {width}, n_frames: {n_frames}, chanels: {chanels}"
    )

    sMos = np.zeros((height, width, chanels))
    zMos = np.zeros((height, width))

    # Calculo da imagem all_in_focus
    for i in range(height):  # linha
        for j in range(width):  # coluna
            if interpolation_type == "crop":
                K_indice = int(iSel[i, j])
                if K_indice < 0:
                    zMos[i, j] = zFoc[0]
                    sMos[i, j, :] = image_stack[0, i, j, :]

                elif K_indice >= n_frames:
                    zMos[i, j] = zFoc[n_frames - 1]
                    sMos[i, j, :] = image_stack[n_frames - 1, i, j, :]

                else:
                    zMos[i, j] = zFoc[K_indice]
                    sMos[i, j, :] = image_stack[K_indice, i, j, :]

            elif interpolation_type == "quadratic_interpolation":
                k_fuzzy = iSel[i, j]
                i0 = int(np.floor(k_fuzzy))
                i1 = i0 + 1

                if i0 < 0:
                    zMos[i, j] = zFoc[0]
                    sMos[i, j, :] = image_stack[0, i, j, :]

                elif i1 >= n_frames:
                    zMos[i, j] = zFoc[n_frames - 1]
                    sMos[i, j, :] = image_stack[n_frames - 1, i, j, :]

                else:
                    # Z continua linear: k_fuzzy vem de np.interp(Z*, zFoc, j), e a
                    # interpolação linear devolve Z* exato mesmo com passo irregular.
                    zMos[i, j] = linear_interpolation(zFoc, k_fuzzy)
                    k0, coef = quadratic_interpolation_weights(n_frames, k_fuzzy)
                    janela = image_stack[k0 : k0 + len(coef), i, j, :]
                    # a parábola ajustada ultrapassa as amostras perto de bordas
                    # nítidas (intensidades negativas); limita ao intervalo da janela
                    sMos[i, j, :] = np.clip(coef @ janela, janela.min(axis=0), janela.max(axis=0))

            elif interpolation_type == "linear_interpolation":
                k_fuzzy = iSel[i, j]
                i0 = int(np.floor(k_fuzzy))
                i1 = i0 + 1

                if i0 < 0:
                    zMos[i, j] = zFoc[0]
                    sMos[i, j, :] = image_stack[0, i, j, :]

                elif i1 >= n_frames:
                    zMos[i, j] = zFoc[n_frames - 1]
                    sMos[i, j, :] = image_stack[n_frames - 1, i, j, :]

                else:
                    zMos[i, j] = linear_interpolation(zFoc, k_fuzzy)
                    for c in range(3):
                        sMos[i, j, c] = linear_interpolation(image_stack[:, i, j, c], k_fuzzy)

    return sMos, zMos
