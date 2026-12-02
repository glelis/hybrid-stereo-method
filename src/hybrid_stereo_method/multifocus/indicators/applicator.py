import logging

import cv2
import numpy as np

from hybrid_stereo_method.multifocus.indicators.fourier import calculate_fourier_focus_indicator
from hybrid_stereo_method.multifocus.indicators.laplacian import calculate_laplacian_focus_indicator
from hybrid_stereo_method.multifocus.indicators.wavelet import calculate_wavelet_focus_indicator
from hybrid_stereo_method.multifocus.utils import zero_borders


def focus_indicator(
    image_stack: np.ndarray,
    focus_indicator_type: str,
    laplacian_kernel_size=None,
    radius=None,
    square=False,
    smooth=False,
    spatial_median_filter=False,
    zero_border=False,
    mask=False,
    mask_img=None,
    median_ksize=5,
    smooth_sigma=None,
    filter_order="smooth_median",
) -> np.ndarray:
    """median_ksize: abertura do medianBlur (3 ou 5; float32 só aceita esses).
    smooth_sigma: None = kernel binomial 3x3; float = GaussianBlur com esse sigma.
    filter_order: "smooth_median" (gaussiana e depois mediana; ordem histórica) ou
    "median_smooth" (mediana remove os picos isolados antes de a gaussiana espalhá-los)."""
    if median_ksize not in (3, 5):
        raise ValueError(f"median_ksize must be 3 or 5 (cv2.medianBlur on float32), got {median_ksize!r}")
    if filter_order not in FILTER_ORDERS:
        raise ValueError(f"filter_order must be one of {FILTER_ORDERS}, got {filter_order!r}")
    logging.debug(
        f"Calculating focus indicator ({focus_indicator_type}) shape: {image_stack.shape}, min_all: {np.min(image_stack)}, max_all: {np.max(image_stack)}"
    )

    focus_indicator_stack = []

    # Process each image individually
    for i, img in enumerate(image_stack):
        if focus_indicator_type == "fourier":
            focus_indicator = calculate_fourier_focus_indicator(img, radius)

        elif focus_indicator_type == "laplacian":
            focus_indicator = calculate_laplacian_focus_indicator(img, laplacian_kernel_size)

        elif focus_indicator_type == "wavelet":
            focus_indicator = calculate_wavelet_focus_indicator(img)

        else:
            raise ValueError(
                f"Unknown focus indicator {focus_indicator_type!r}; "
                "expected 'fourier', 'laplacian' or 'wavelet'."
            )

        if square:
            # Square the reconstructed image (enhances differences)
            focus_indicator = focus_indicator**2
        if spatial_median_filter and filter_order == "median_smooth":
            focus_indicator = cv2.medianBlur(np.float32(focus_indicator), median_ksize)
        if smooth:
            # Apply smoothing kernel
            if smooth_sigma is None:
                kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
                focus_indicator = cv2.filter2D(focus_indicator, -1, kernel)
            else:
                focus_indicator = cv2.GaussianBlur(focus_indicator, (0, 0), float(smooth_sigma))
        if zero_border:
            # Zero out borders of the computed INDICATOR (removes edge
            # artifacts). Zeroing the input image instead would create a sharp
            # intensity step at the ring boundary - the strongest possible
            # high-frequency structure - giving those pixels spurious maximal
            # focus in every frame.
            focus_indicator = zero_borders(focus_indicator, 40)


        if spatial_median_filter and filter_order == "smooth_median":
            # apply spatial median filter using cv2
            focus_indicator = np.float32(focus_indicator)
            # median blur requires a bit specific formats or we can use generic scipy median filter
            # Since cv2 medianBlur natively supports float32
            focus_indicator = cv2.medianBlur(focus_indicator, median_ksize)

        if mask:
            focus_indicator = focus_indicator * mask_img

        # print_img_statistics(f'{focus_indicator}: img_final {i}', focus_indicator)
        focus_indicator_stack.append(focus_indicator)

    # Convert to numpy array for vectorized operations
    focus_indicator_stack = np.array(focus_indicator_stack)

    assert np.max(focus_indicator_stack) >= 0, "Focus indicator max values should be non-negative."

    # Statistics before normalization
    min_val = np.min(focus_indicator_stack)
    max_val = np.max(focus_indicator_stack)
    percentile = np.percentile(focus_indicator_stack, 90)

    logging.debug(
        f"Focus indicator before normalization ({focus_indicator_type}) min_val: {min_val}, max_val: {max_val}, percentil_90: {percentile}."
    )

    # Remove outliers by clipping values. Note: Do NOT clip focus peaks since that destroys the focal curve
    # Removed p90 clipping to keep strict physical values on focus peak intact
    # Only clip strictly below zero: a positive floor (e.g. the 1st percentile)
    # flattens weak-but-real focal curves into constants and biases the
    # subpixel vertex of curves whose regression window touches the floor.
    focus_indicator_stack = np.clip(focus_indicator_stack, 0, np.inf)

    min_val = np.min(focus_indicator_stack)
    max_val = np.max(focus_indicator_stack)

    # Normalize to [0,1] range
    if min_val < 0:
        focus_indicator_stack = focus_indicator_stack - min_val
    if max_val > 0:
        focus_indicator_stack = focus_indicator_stack / max_val

    logging.debug(
        f"Focus indicator after normalization ({focus_indicator_type}) min_val: {np.min(focus_indicator_stack)}, max_val: {np.max(focus_indicator_stack)}"
    )

    return focus_indicator_stack


SMOOTH_MODES = ("gaussian", "weighted_gaussian")
FILTER_ORDERS = ("smooth_median", "median_smooth")


def weighted_gaussian_smooth(stack: np.ndarray, weights: np.ndarray, sigma: float) -> np.ndarray:
    """Média gaussiana de cada quadro ponderada por W^2 (tese, cap. 4, suavização do indicador).

    F~_j = G_sigma * (W^2 F_j) / G_sigma * (W^2): pixels de confiança baixa (W da primeira
    passada, sem suavização) quase não contaminam os vizinhos. Onde a soma dos pesos é
    nula, o quadro fica com 0. Avaliação (revisoes/2026-11-27-divergencias, item 4, na
    tese): Z^em ligeiramente melhor em C2/C3 que a gaussiana simples, mas integração final
    pior nos três conjuntos com textura; por isso não é o padrão.
    """
    if sigma is None or float(sigma) <= 0:
        raise ValueError(f"weighted_gaussian smoothing needs smooth_sigma > 0, got {sigma!r}")
    stack = np.asarray(stack, dtype=np.float64)
    w2 = np.asarray(weights, dtype=np.float64) ** 2
    den = cv2.GaussianBlur(w2, (0, 0), float(sigma))
    out = np.empty_like(stack)
    for j in range(stack.shape[0]):
        num = cv2.GaussianBlur(w2 * stack[j], (0, 0), float(sigma))
        out[j] = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    return out
