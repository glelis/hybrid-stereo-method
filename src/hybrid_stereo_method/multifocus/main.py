import argparse
import logging
import os
from datetime import datetime

import numpy as np

from hybrid_stereo_method.infrastructure.io.image_io import (
    convert_image_array_to_fni,
    find_all_files,
    log_parameters,
    read_image,
    read_images,
    read_yaml_parameters,
    save_image,
)
from hybrid_stereo_method.infrastructure.utils import convert_to_grayscale, resolve_z_foc
from hybrid_stereo_method.multifocus.argmax_fuzzy import compute_argmax_fuzzy
from hybrid_stereo_method.multifocus.indicators.applicator import (
    SMOOTH_MODES,
    focus_indicator,
    weighted_gaussian_smooth,
)
from hybrid_stereo_method.multifocus.mosaic import mosaic
from hybrid_stereo_method.multifocus.utils import calculate_error_image, normalize


def main(parameters):
    experiment_type = parameters.get("experiment", {}).get("type")
    
    if experiment_type == "hybrid":
        # Define paths
        data_path = os.path.join(parameters["experiment"]["paths"]["input"])

        # Input files
        images_path = os.path.join(data_path, "images")
        reference_images_path = os.path.join(data_path, "references")

        # Output files
        # For hybrid mode, output_path_multifocus is passed dynamically or derived, 
        # but here we rely on what passed in parameters or structure. 
        # In the original code, 'output_path_multifocus' was a top-level key set by hybrid/main.py
        # We need to ensure hybrid/main.py sets this key, or we check if it exists.
        output_path = parameters.get("output_path_multifocus") 
        # Note: hybrid/main.py sets 'output_path_multifocus' directly in the dict before calling this.
        
        focus_save_path = os.path.join(output_path, "focus_indicator")
        error_image_path = os.path.join(output_path, "error_image")
        debug_data_path = os.path.join(output_path, "debug_data")

        if not os.path.exists(output_path):
            os.makedirs(output_path)

    else:
        # Define paths
        current_time = datetime.now().strftime("%Y%m%d_%H%M")
        
        input_path = parameters["experiment"]["paths"]["input"]
        data_foldername = parameters["experiment"]["paths"]["data_folder"]
        
        data_path = os.path.join(input_path, data_foldername)

        # Input files
        images_path = os.path.join(data_path, "images")
        reference_images_path = os.path.join(data_path, "references")

        # Output files
        base_output_path = parameters["experiment"]["paths"]["output"]
        output_path = os.path.join(base_output_path, f"{current_time}_{data_foldername}")

        focus_save_path = os.path.join(output_path, "focus_indicator")
        error_image_path = os.path.join(output_path, "error_image")
        debug_data_path = os.path.join(output_path, "debug_data")

        if not os.path.exists(output_path):
            os.makedirs(output_path)

        # **Logging Configuration**
        logging.basicConfig(
            level=logging.DEBUG,  # Minimum log level
            format="%(asctime)s - %(levelname)s - %(message)s",  # Log format
            handlers=[
                logging.StreamHandler(),  # Output to console
                logging.FileHandler(
                    os.path.join(output_path, f"multifocus_stereo_{current_time}.log")
                ),  # Output to file
            ],
        )

        # Log parameter information
        logging.info("Starting multifocus stereo experiment")

        # Log all parameters recursively
        log_parameters(parameters)

    # Load images
    logging.info("... Reading images ...")

    if experiment_type == "hybrid":
        image_list = read_images(parameters.get("filtered_dir"), info=True)

    else:
        images_paths = find_all_files(images_path)
        image_list = read_images(images_paths, info=True)

    image_stack = np.asarray(image_list)
    gray_image_stack = np.asarray([convert_to_grayscale(img) for img in image_stack])

    # Calcula o indicador de foco para cada imagem
    logging.info("... Calculating focus indicator ...")
    
    mf_params = parameters["multifocus"]
    focus_measure_params = mf_params["focus_measure"]
    preprocess_params = focus_measure_params["preprocessing"]
    
    # smooth_mode (tese, cap. 4): "gaussian" (padrão) suaviza cada quadro com G_sigma;
    # "weighted_gaussian" calcula o indicador sem suavização, tira W^em de uma primeira
    # passada do máximo interpolado e faz a média gaussiana ponderada por W^2.
    smooth_mode = preprocess_params.get("smooth_mode", "gaussian")
    if smooth_mode not in SMOOTH_MODES:
        raise ValueError(f"multifocus.focus_measure.preprocessing.smooth_mode must be one of {SMOOTH_MODES}, got {smooth_mode!r}")
    weighted = bool(preprocess_params["smooth"]) and smooth_mode == "weighted_gaussian"

    focus_indicator_stack = focus_indicator(
        gray_image_stack,
        focus_measure_params["method"],
        focus_measure_params["parameters"]["kernel_size"],
        focus_measure_params["parameters"]["radius"],
        preprocess_params["square"],
        preprocess_params["smooth"] and not weighted,
        preprocess_params.get("spatial_median_filter", False),
        preprocess_params["zero_border"],
        median_ksize=int(preprocess_params.get("median_ksize", 5)),
        smooth_sigma=preprocess_params.get("smooth_sigma"),
        filter_order=preprocess_params.get("filter_order", "smooth_median"),
    )

    # Cotas Z_j dos planos de foco (resolvidas antes do ajuste: a parábola usa Z_j)
    frame_paths = parameters.get("filtered_dir") if experiment_type == "hybrid" else images_paths
    zFoc = resolve_z_foc(mf_params["parameters"].get("z_foc"), frame_paths)
    if len(zFoc) != image_stack.shape[0]:
        error_msg = f"Erro Crítico: A lista z_foc no arquivo YAML possui {len(zFoc)} elementos, mas a pasta contém {image_stack.shape[0]} imagens. Cada imagem deve possuir seu valor z_foc."
        logging.error(error_msg)
        raise ValueError(error_msg)

    logging.info("... Calculating argmax fuzzy ...")
    # Calcula argmax fuzzy e confiança. fit_domain "z" (padrão, tese): parábola sobre
    # (Z_j, mu_j); "index": sobre (j, mu_j), comportamento anterior. Idênticos com
    # passo uniforme; diferem com planos de foco irregularmente espaçados.
    fuzzy_params = mf_params["optimization"]
    fit_domain = fuzzy_params.get("fit_domain", "z")
    if fit_domain not in ("z", "index"):
        raise ValueError(f"multifocus.optimization.fit_domain must be 'z' or 'index', got {fit_domain!r}")
    debug_mode = parameters["experiment"]["settings"]["debug"]
    z_fit = zFoc if fit_domain == "z" else None
    if weighted:
        logging.info("... Weighted smoothing: first pass of the argmax fuzzy ...")
        _, w_first = compute_argmax_fuzzy(
            focus_indicator_stack, False, debug_data_path, fuzzy_params,
            z_positions=z_fit, confidence_params={"method": "sharpness"},
        )
        focus_indicator_stack = weighted_gaussian_smooth(
            focus_indicator_stack, w_first, preprocess_params.get("smooth_sigma")
        )
    # W^em: multifocus.confidence (método sharpness | sharpness_x_strength, eps1)
    iSel, wSel = compute_argmax_fuzzy(
        focus_indicator_stack, debug_mode, debug_data_path, fuzzy_params,
        z_positions=z_fit, confidence_params=mf_params.get("confidence"),
    )

    logging.info("... Calculating mosaic ...")
    
    interpolation_type = mf_params["parameters"]["interpolation"]
    sMos, zMos = mosaic(iSel, image_stack, zFoc, interpolation_type)

    # Salvando imagens
    logging.info("... Saving Data ...")

    logging.info("saving iSel and wSel")
    save_image(output_path, "iSel.png", iSel)
    save_image(output_path, "wSel.png", wSel)
    np.save(os.path.join(output_path, "wSel.npy"), wSel.astype(np.float32))
    convert_image_array_to_fni(normalize(iSel), os.path.join(output_path, "iSel.fni"))
    convert_image_array_to_fni(wSel, os.path.join(output_path, "wSel.fni"))

    logging.info("saving sMos and zMos")
    save_image(output_path, "sMos.png", sMos)
    save_image(output_path, "zMos.png", zMos)
    # Lossless copy of sMos with the original radiometry: this is the file that
    # downstream consumers (photometric stereo) must read. The PNG above is
    # min-max normalized per image and is for visualization only.
    np.save(os.path.join(output_path, "sMos.npy"), sMos.astype(np.float32))
    convert_image_array_to_fni(normalize(sMos), os.path.join(output_path, "sMos.fni"))
    
    # Do NOT normalize zMos, we need it to keep physical Z distance values
    convert_image_array_to_fni(zMos, os.path.join(output_path, "zMos.fni"))

    # Add confidence as a new channel to zMos. wSel já está em [0, 1]; NÃO renormalizar:
    # com sharpness_x_strength a escala absoluta (c1 ~ 0 sem textura) é o sinal, e o
    # peso de cada âncora no integrador é w^Z = zeta * W^em (zeta = hints_weight).
    zMos_with_confidence = np.stack((zMos, wSel), axis=-1)
    convert_image_array_to_fni(
        zMos_with_confidence, os.path.join(output_path, "zMos_with_confidence.fni")
    )

    logging.info("... Saving images ...")

    logging.info("Saving focus indicator images")
    for i, focus_indicator_img in enumerate(focus_indicator_stack):
        save_image(focus_save_path, f"{i:03d}_focus_indicator.png", focus_indicator_img)

    if parameters["experiment"]["settings"]["gabaritos"]:
        reference_image = read_image(find_all_files(reference_images_path)[0], info=True)
        logging.info("Saving error image")
        error_image = calculate_error_image(reference_image, zMos)
        save_image(error_image_path, "error_image.png", error_image)
        logging.info("Done!")

    logging.info("... All operations complete and exiting main function ...")

    return iSel, wSel, sMos, zMos


def cli() -> None:
    """Console entry point: ``--param_file <yaml>``."""
    parser = argparse.ArgumentParser(description="Run multifocus stereo method.")
    parser.add_argument(
        "--param_file", type=str, required=True, help="Path to the YAML parameter file."
    )
    args = parser.parse_args()
    main(read_yaml_parameters(args.param_file))


if __name__ == "__main__":
    cli()
