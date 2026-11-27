# Woodham implementation

import os

import numpy as np


def estimate_normals_argmax(images, light_sources, wps_params=None):
    """
    Estimates surface normals using the brightest pixels from multiple images.

    This function selects the 3 brightest images for each pixel and solves
    a linear system to estimate the surface normal.

    Args:
        images: List of grayscale images captured under different lighting.
        light_sources: Array of light source directions for each image.

    Returns:
        normals: Array of estimated surface normals for each pixel.
        selected_areas: Binary mask indicating which images were used for each pixel.
    """
    if wps_params is None:
        wps_params = {}
    
    epsilon = wps_params.get("epsilon", 1e-6)
    top_k = wps_params.get("top_k", 3)

    images = np.stack(images, axis=-1)  # Convert list of images to a 3D array
    images = images + epsilon  # Add a small value to avoid division by zero

    h, w, num_images = images.shape
    normals = np.zeros((h, w, 3), dtype=np.float32)
    selected_areas = np.zeros((h, w, num_images), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            pixel_values = images[i, j, :]
            top_indices = np.argsort(pixel_values)[-top_k:]
            selected_values = pixel_values[top_indices]
            selected_lights = light_sources[top_indices, :]

            # Directly solve the linear system I = L * N
            normal = np.dot(np.linalg.inv(selected_lights), selected_values)

            # Normalize the normal
            normal /= np.linalg.norm(normal)
            normals[i, j, :] = normal

            selected_areas[i, j, top_indices] = 255

    return normals, selected_areas


def estimate_normals_argmax_lstsq(images, light_sources, wps_params=None):
    """
    Estimates surface normals using least squares fitting on all pixels.

    This function uses the least squares method to solve the linear system
    for estimating surface normals, and also computes residuals for confidence.

    Args:
        images: List of grayscale images captured under different lighting.
        light_sources: Array of light source directions for each image.

    Returns:
        normals: Array of estimated surface normals for each pixel.
        residuals: Array of least squares residuals for each pixel.
        confidence: Confidence map based on inverse residuals.
        selected_areas: Binary mask indicating which images were used for each pixel.
    """
    if wps_params is None:
        wps_params = {}

    epsilon = wps_params.get("epsilon", 1e-6)

    images = np.stack(images, axis=-1)  # Convert list of images to a 3D array
    images = images + epsilon  # Add a small value to avoid division by zero

    h, w, num_images = images.shape
    normals = np.zeros((h, w, 3), dtype=np.float32)
    selected_areas = np.zeros((h, w, num_images), dtype=np.float32)
    residuals = np.zeros((h, w), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            pixel_values = images[i, j, :]
            top_indices = np.argsort(pixel_values)  # Use all indices
            selected_values = pixel_values[top_indices]
            selected_lights = light_sources[top_indices, :]

            # Solve the linear system I = L * N using least squares
            normal, _, _, _ = np.linalg.lstsq(selected_lights, selected_values.T, rcond=None)

            # lstsq returns an EMPTY residual array when the system has only
            # 3 equations or is rank deficient; compute it explicitly.
            residual = np.linalg.norm(np.dot(selected_lights, normal) - selected_values)

            # Normalize the normal
            normal /= np.linalg.norm(normal)
            normals[i, j, :] = normal
            residuals[i, j] = residual

            selected_areas[i, j, top_indices] = 255

    # Convert residuals to confidence values; 1/(1+r) avoids the division by
    # zero (and the resulting inf that collapsed the min-max normalization)
    # for pixels with an exact fit.
    confidence = 1 / (1 + residuals)
    conf_range = np.max(confidence) - np.min(confidence)
    if conf_range > 0:
        confidence = (confidence - np.min(confidence)) / conf_range
    else:
        confidence = np.ones_like(confidence)

    return normals, residuals, confidence, selected_areas


def estimate_normals_argmax_lstsq_robust(images, light_sources, wps_params=None):
    """
    Estimates surface normals using a robust least squares approach.

    This function implements a robust estimation by:
    1. Rejecting shadowed pixels
    2. Iteratively removing outliers based on residuals
    3. Computing confidence metrics based on available data and residual quality

    Args:
        images: List of grayscale images captured under different lighting.
        light_sources: Array of light source directions for each image.

    Returns:
        normals: Array of estimated surface normals for each pixel.
        albedo: Estimated albedo for each pixel.
        confidence: Confidence map based on available data and residual quality.
        selected_areas: Binary mask indicating which images were used for each pixel.
    """
    if wps_params is None:
        wps_params = {}

    epsilon = wps_params.get("epsilon", 1e-6)
    shadow_threshold = wps_params.get("shadow_threshold", 1e-3)
    outlier_threshold_multiplier = wps_params.get("outlier_threshold_multiplier", 3)

    images = np.stack(images, axis=-1)  # Convert list of images to a 3D array
    images = images + epsilon  # Add a small value to avoid division by zero

    h, w, num_images = images.shape

    normals = np.zeros((h, w, 3), dtype=np.float32)
    albedo = np.zeros((h, w), dtype=np.float32)
    confidence = np.zeros((h, w), dtype=np.float32)
    selected_areas = np.zeros((h, w, num_images), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            pixel_values = images[i, j, :]
            v_max = np.max(pixel_values)
            valid_indices = pixel_values / v_max > shadow_threshold  # Step (1): Reject shadowed pixels

            if np.sum(valid_indices) < 3:  # Step (2): Not enough valid images
                normals[i, j, :] = np.nan
                confidence[i, j] = 0
                continue

            selected_values = pixel_values[valid_indices]
            selected_lights = light_sources[valid_indices, :]
            original_indices = np.where(valid_indices)[0]  # Map to original indices

            while True:
                # Solve the linear system using least squares
                normal, _, _, _ = np.linalg.lstsq(selected_lights, selected_values.T, rcond=None)

                # Adjust residuals to match the size of selected_values
                residuals = np.abs(
                    np.dot(selected_lights, normal) - selected_values
                )  # Compute residuals for each equation
                r_avg = np.mean(residuals)  # Step (4): Compute average residual

                # Step (5): Discard outliers
                mask = residuals <= outlier_threshold_multiplier * r_avg
                if np.sum(mask) == len(selected_values):  # Step (6): Stabilization
                    break

                selected_values = selected_values[mask]
                selected_lights = selected_lights[mask, :]
                original_indices = original_indices[mask]  # Update original indices

                if len(selected_values) < 3:  # Not enough valid images
                    normals[i, j, :] = np.nan
                    confidence[i, j] = 0
                    break

            if len(selected_values) >= 3:
                # In the model I = albedo*(L.n) the lstsq solution is
                # g = albedo*n_hat, so the albedo is its magnitude BEFORE
                # normalization (the previous formula used the normalized
                # vector and was a purely geometric quantity).
                albedo[i, j] = np.linalg.norm(normal)

                # Normalize the normal vector
                normal /= np.linalg.norm(normal)
                normals[i, j, :] = normal

                # Confidence decreases with fewer data and higher residuals.
                # The residual spread is taken RELATIVE to the pixel's peak
                # intensity: in absolute units it depends on the bit depth
                # (16-bit sMos.npy gave residuals ~257x larger than 8-bit),
                # which shifted the normals-vs-hints balance in the integration.
                N = len(selected_values)
                M = num_images
                relative_residual_std = np.std(residuals) / v_max
                confidence[i, j] = (N / M) * (1 / (1 + relative_residual_std))

                # Update selected_areas using original indices
                selected_areas[i, j, original_indices] = 255

    return normals, albedo, confidence, selected_areas


def load_light_intensities(spec, n_lights: int):
    """Intensidades E^i das luzes (tese, cap. 5): None, lista de números ou caminho .npy.

    None = todas iguais (comportamento anterior). Valores devem ser finitos e > 0.
    """
    if spec is None:
        return None
    E = np.load(spec) if isinstance(spec, (str, os.PathLike)) else np.asarray(spec, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64).ravel()
    if E.size != n_lights:
        raise ValueError(f"light_intensities has {E.size} values for {n_lights} lights")
    if not np.all(np.isfinite(E) & (E > 0)):
        raise ValueError(f"light_intensities must be finite and > 0, got {E.tolist()}")
    return E


def divide_by_light_intensities(images, intensities):
    """S^i / E^i: com luzes de intensidades diferentes, o modelo I = albedo E^i (u^i . n)
    vira o de luzes iguais. intensities=None devolve as imagens inalteradas."""
    if intensities is None:
        return list(images)
    return [np.asarray(img, dtype=np.float64) / float(E) for img, E in zip(images, intensities, strict=True)]
