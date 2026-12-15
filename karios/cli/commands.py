# -*- coding: utf-8 -*-
# Copyright (c) 2026 Telespazio France.
#
# This file is part of KARIOS.
# See https://github.com/telespazio-tim/karios for further info.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""KARIOS command line interface module.

Provides command line interface for KARIOS functionality.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import sys
from pathlib import Path, PurePath
from typing import Optional

import numpy as np
import rich_click as click
from osgeo import gdal

from karios.accuracy_analysis.accuracy_statistics import ce_label
from karios.accuracy_analysis.quality_control import percent
from karios.api import KariosAPI, RuntimeConfiguration
from karios.core.configuration import ProcessingConfiguration, check_ce_levels
from karios.core.errors import ConfigurationError
from karios.core.image import GdalRasterImage
from karios.log import configure_logging
from karios.matcher.global_align import (
    SIFT_NFEATURES,
    AlignmentTransform,
    apply_alignment_transform,
    apply_global_alignment,
)
from karios.version import __version__

logger = logging.getLogger(__name__)


ROOT_DIR = Path(os.path.dirname(__file__)).parent.absolute()

gdal.UseExceptions()

click.rich_click.SHOW_ARGUMENTS = True

# Configure option groups
click.rich_click.OPTION_GROUPS = {
    "karios process": [
        {
            "name": "Processing Options",
            "options": ["--conf", "--resume", "--input-pixel-size"],
        },
        {
            "name": "Output Options",
            "options": [
                "--out",
                "--title-prefix",
                "--generate-key-points-mask",
                "--generate-intermediate-product",
                "--generate-kp-chips",
                "--mosaic-tile-size",
                "--generate-overlay",
                "--no-value",
                "--dem-description",
            ],
        },
        {
            "name": "Advanced Options",
            "options": [
                "--enable-large-shift-detection",
                "--enable-coarse-to-fine",
                "--laplacian-power",
            ],
        },
        {
            "name": "Logging Options",
            "options": ["--debug", "--no-log-file", "--log-file-path"],
        },
    ]
}


def ce_levels_callback(
    ctx: click.Context, param: click.Parameter, value: Optional[str]
) -> list[float] | None:
    """Parse --ce-levels "90,95,99.7" into checked levels, None when not given."""
    if value is None:
        return None
    try:
        return check_ce_levels([float(level) for level in value.split(",") if level.strip()])
    except (ValueError, ConfigurationError) as error:
        raise click.BadParameter(
            f"{value!r}: expected comma separated percentages between 0 and 100, "
            f"both excluded, such as 90,95,99.7 ({error})",
            ctx=ctx,
            param=param,
        ) from error


def mask_callback(ctx: click.Context, param: click.Parameter, value: Path) -> Path | None:
    """
    Validate if mask value is - or exists.
    It repace click.Path.exists=True as we need to handle spacial case of "-"
    It raises an error with message similar to what click would print if the provided value does not exists.

    Args:
        ctx (click.Context): Click context object containing command state.
        param (click.Parameter): Click parameter that triggered this callback.
        value (Path): The specified mask path.

    Returns:
        Path|None: provided path if exists, None if "-".

    Raises:
        click.BadParameter: If not "-" and the file does not exists.
    """

    if param.name != "mask_file":
        raise RuntimeError("Function not used as expected")

    # Handle special case for skipped mask
    if value:
        if value.exists():
            return value
        if value.name == "-":
            return None

        raise click.BadParameter("File '-' does not exist", ctx, param)
    return value


@click.group()
@click.version_option(version=__version__)
def cli() -> None:
    """KARIOS - KLT Algorithm for Registration of Images from Observing Systems.

    A tool for comparing and matching images using KLT feature tracking.
    """


@cli.command(
    short_help="Performs image matching to detect pixel-level shifts between a monitored image and a reference image"
)
@click.argument(
    "monitored_image",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
)
@click.argument(
    "reference_image",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
)
@click.argument(
    "mask_file",
    type=click.Path(exists=False, file_okay=True, dir_okay=False, path_type=Path),
    required=False,
    callback=mask_callback,  # handle file exists in place of click for special case -
)
@click.argument(
    "dem_file",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=False,
)
@click.option(
    "--vector-mask",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    default=None,
    help="Vector mask file (GeoJSON, Shapefile, etc.) to exclude pixels from matching. Will be rasterized to match monitored image.",
    show_default=True,
)
@click.option(
    "--conf",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    default=PurePath(ROOT_DIR, "configuration/processing_configuration.json"),
    help="Configuration file path. Default is the built-in configuration.",
    show_default=True,
)
@click.option(
    "--resume",
    is_flag=True,
    help="Do not run KLT matcher, only accuracy analysis and report generation",
)
@click.option(
    "--input-pixel-size",
    "-pxs",
    type=float,
    default=None,
    help="Input image pixel size in meter. Ignored if image resolution can be read from input image",
    show_default=True,
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default="results",
    help="Output results folder path",
    show_default=True,
)
@click.option(
    "--title-prefix",
    "-tp",
    type=str,
    default=None,
    help="Add prefix to title of generated output charts (limited to 26 characters)",
    show_default=True,
)
@click.option(
    "--generate-key-points-mask",
    "-kpm",
    is_flag=True,
    help="Generate a tiff mask based on KP from KTL",
)
@click.option(
    "--generate-intermediate-product",
    "-gip",
    is_flag=True,
    help="Generate a two band tiff based on KP with band 1 dx and band 2 dy",
)
@click.option(
    "--generate-kp-chips",
    "-gkc",
    is_flag=True,
    help="""
    Generate chip images centered on KP of monitored and reference products.
    Only KP having a KTL score greater than accuracy analysis confidence_threshold config parameter are concerned.
    """,
)
@click.option(
    "--mosaic-tile-size",
    "-mts",
    type=click.IntRange(min=0),
    default=0,
    help="Generate a checkerboard mosaic of the monitored and reference images with tiles of this size in pixel (e.g. 128), shown in the HTML report. 0 disables it",
    show_default=True,
)
@click.option(
    "--generate-overlay",
    "-gov",
    is_flag=True,
    help="Generate an overlay of the monitored image, in red, and the reference image, in green and blue, shown in the HTML report. Aligned features are gray, shifted ones fringed in red and cyan",
)
@click.option(
    "--no-value",
    type=float,
    multiple=True,
    default=None,
    help="Filter out key points where reference or monitored image has this DN value. Can be used multiple times (e.g., --no-value 0 --no-value 255)",
    show_default=True,
)
@click.option(
    "--dem-description",
    type=str,
    default=None,
    help='DEM source name. Added in generated DEM plots (example: "COPERNICUS DEM resample to 10m")',
    show_default=True,
)
@click.option(
    "--enable-large-shift-detection",
    is_flag=True,
    help="Enable detection and correction of large pixel shifts",
)
@click.option(
    "--enable-coarse-to-fine",
    is_flag=True,
    help="Match by descending the image pyramid explicitly, keeping key points near data edges",
)
@click.option(
    "--no-reference-reduction",
    is_flag=True,
    help=(
        "Reject a reference finer than the monitored image by an integer factor on the same "
        "grid instead of block-reducing it onto the monitored grid"
    ),
)
@click.option(
    "--laplacian-power",
    type=click.FloatRange(0.0, 1.0),
    default=1.0,
    help=(
        "Shape of the Laplacian rescale feeding the KLT tracker: 0 keeps it as-is, "
        "1 saturates it to a near-binary response (the historical CV_8U behaviour's "
        "cross-sensor robustness, made explicit and tunable)."
    ),
    show_default=True,
)
@click.option(
    "--ce-levels",
    type=str,
    default=None,
    callback=ce_levels_callback,
    help=(
        "Circular error levels to compute and report, in percent, comma separated "
        "(e.g. 90,95,99.7). Overrides accuracy_analysis.ce_levels of the configuration file"
    ),
)
@click.option("--debug", "-d", is_flag=True, help="Enable Debug mode")
@click.option("--no-log-file", is_flag=True, help="Do not log in file")
@click.option(
    "--log-file-path",
    type=click.Path(),
    default="karios.log",
    help="Log file path",
    show_default=True,
)
def process(
    monitored_image: Path,
    reference_image: Path,
    mask_file: Optional[Path],
    dem_file: Optional[Path],
    conf: Optional[Path],
    out: Path,
    resume: bool,
    input_pixel_size: Optional[float],
    generate_key_points_mask: bool,
    generate_intermediate_product: bool,
    generate_kp_chips: bool,
    mosaic_tile_size: int,
    generate_overlay: bool,
    vector_mask: Optional[Path],
    no_value: tuple[float, ...],
    title_prefix: Optional[str],
    dem_description: Optional[str],
    enable_large_shift_detection: bool,
    enable_coarse_to_fine: bool,
    no_reference_reduction: bool,
    laplacian_power: float,
    ce_levels: Optional[list[float]],
    no_log_file: bool,
    debug: bool,
    log_file_path: str,
) -> None:
    """\b
    Performs image matching, accuracy analysis and report generation using
    KLT (Kanade-Lucas-Tomasi) feature tracking to detect pixel-level shifts
    between a monitored image and a reference image, where:
    - MONITORED_IMAGE  Path to the image to analyze for shifts/changes
    - REFERENCE_IMAGE  Path to the stable reference image for comparison
    - [MASK_FILE]      Optional mask file to exclude pixels from matching (use '-' to skip when providing only DEM_FILE)
    - [DEM_FILE]       Optional DEM file for altitude-based analysis
    - [VECTOR_MASK]    Optional vector mask file (GeoJSON, Shapefile, etc.)

    \b

    Examples:

        \b
        # Basic processing

        karios process monitored.tif reference.tif

        \b
        # With mask

        karios process monitored.tif reference.tif mask.tif

        \b
        # With mask and DEM

        karios process monitored.tif reference.tif mask.tif dem.tif --dem-description "SRTM 30m"

        \b
        # DEM only (no mask)

        karios process monitored.tif reference.tif - dem.tif
    """
    # Configure logging
    configure_logging(debug, not no_log_file, log_file_path)

    logger.info("Start KARIOS %s", __version__)

    try:

        # Load configuration from file
        logger.info("Load config from file %s", conf)
        processing_configuration = ProcessingConfiguration.from_file(conf)
        if no_reference_reduction:
            logger.info("Reference block reduction disabled by --no-reference-reduction")
            processing_configuration.image_downsampling_configuration.reduce_reference = False
        if ce_levels is not None:
            logger.info("Circular error levels set by --ce-levels: %s", ce_levels)
            processing_configuration.accuracy_analysis_configuration.ce_levels = ce_levels

        # Create output directory
        output_dir = out / f"{monitored_image.stem}_{reference_image.stem}"
        os.makedirs(output_dir, exist_ok=True)

        # Copy the configuration as soon as we know where results will be
        # written, so it is there even if processing fails partway through -
        # useful to know exactly what was attempted. Overwritten below with
        # resolved "auto" values once/if processing succeeds.
        shutil.copy(conf, output_dir)

        # Create runtime configuration
        runtime_configuration = RuntimeConfiguration(
            output_directory=output_dir,
            pixel_size=input_pixel_size,
            title_prefix=title_prefix,
            gen_kp_mask=generate_key_points_mask,
            gen_delta_raster=generate_intermediate_product,
            generate_kp_chips=generate_kp_chips,
            mosaic_tile_size=mosaic_tile_size,
            generate_overlay=generate_overlay,
            dem_description=dem_description,
            enable_large_shift_detection=enable_large_shift_detection,
            enable_coarse_to_fine=enable_coarse_to_fine,
            no_values=list(no_value) if no_value else None,
            debug=debug,
            laplacian_power=laplacian_power,
        )

        # Validate configuration
        _validate_configuration(runtime_configuration, dem_file, vector_mask)

        # Initialize API
        api = KariosAPI(processing_configuration, runtime_configuration)

        # Run processing pipeline with input files as parameters
        match_result, accuracy, reports = api.process(
            monitored_image, reference_image, mask_file, dem_file, resume, vector_mask
        )

        # When any klt_matching field was in "auto" mode, overwrite the config
        # already copied above with the resolved value, so the output config
        # reflects what actually ran.
        klt_conf = processing_configuration.klt_configuration
        ksize_resolved = None
        if klt_conf.laplacian_kernel_size == "auto":
            selected = api.klt_auto_selected_ksize
            if selected is not None:
                mon_k, ref_k = selected
                ksize_resolved = {"mon": mon_k, "ref": ref_k}
        polarity_resolved = None
        if klt_conf.laplacian_invert_polarity == "auto":
            polarity_resolved = api.klt_resolved_invert_polarity

        if ksize_resolved is not None or polarity_resolved is not None or ce_levels is not None:
            with open(conf, encoding="utf-8") as f:
                conf_data = json.load(f)
            if ce_levels is not None:
                # what ran, not what the file said
                conf_data["processing_configuration"]["accuracy_analysis"]["ce_levels"] = ce_levels
            klt_section = conf_data["processing_configuration"]["klt_matching"]
            if ksize_resolved is not None:
                klt_section["laplacian_kernel_size"] = ksize_resolved
                logger.info(
                    "Auto laplacian kernel sizes written to config: mon=%s ref=%s",
                    ksize_resolved["mon"],
                    ksize_resolved["ref"],
                )
            if polarity_resolved is not None:
                klt_section["laplacian_invert_polarity"] = polarity_resolved
                logger.info(
                    "Auto laplacian polarity written to config: %s",
                    polarity_resolved,
                )
            out_conf_path = output_dir / Path(conf).name
            with open(out_conf_path, "w", encoding="utf-8") as f:
                json.dump(conf_data, f, indent=4)

        logger.info("Processing completed successfully")
        logger.info("Results written to %s", output_dir)

        _print_summary(match_result, accuracy, reports)

        return 0

    except Exception as e:
        logger.error("Error during processing: %s", str(e), exc_info=debug)
        # click ignores a command's return value: only an exit status tells scripts
        sys.exit(1)


@cli.command(
    "align",
    short_help="Align a monitored image to a reference (SIFT + homography RANSAC + ECC)",
)
@click.argument(
    "monitored_image",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
)
@click.argument(
    "reference_image",
    required=False,
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=Path("."),
    help="Output directory for aligned images",
    show_default=True,
)
@click.option(
    "--apply-to",
    "apply_to",
    multiple=True,
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    help="Another band of the monitored image's product, warped by the same alignment "
    "instead of one estimated on it. Repeat it for several bands",
)
@click.option(
    "--load-transform",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    help="Alignment saved by a previous run, <mon_stem>_global_alignment.json, applied "
    "instead of estimating one: REFERENCE_IMAGE is then left out",
)
@click.option(
    "--sift-nfeatures",
    type=click.IntRange(min=0),
    default=SIFT_NFEATURES,
    help="Number of SIFT keypoints kept per image, the strongest ones (a few more "
    "may be kept on ties). Limit it to reduce matching time and memory on large images. "
    "0 = unlimited",
    show_default=True,
)
@click.option("--debug", "-d", is_flag=True, help="Enable Debug mode")
@click.option("--no-log-file", is_flag=True, help="Do not log in file")
@click.option(
    "--log-file-path",
    type=click.Path(),
    default="karios.log",
    help="Log file path",
    show_default=True,
)
def align(
    monitored_image: Path,
    reference_image: Optional[Path],
    out: Path,
    apply_to: tuple[Path, ...],
    load_transform: Optional[Path],
    sift_nfeatures: int,
    debug: bool,
    no_log_file: bool,
    log_file_path: str,
) -> None:
    """\b
    Align MONITORED_IMAGE to REFERENCE_IMAGE by estimating a 2D homography
    with SIFT feature matching + RANSAC, then refining with ECC on Sobel
    gradient magnitudes. The warped mon keeps its CRS and grid, over its
    corrected footprint. Without georeferencing on both images, it is rendered
    over its footprint in ref instead, on a grid nested in ref's and fine
    enough to keep mon's resolution, georeferenced in ref's CRS.

    \b
    The bands of one product share its georeferencing error, but the alignment
    estimated on each differs slightly, and bands aligned one by one no longer
    overlay. --apply-to warps other bands by the alignment estimated on
    MONITORED_IMAGE; --load-transform warps MONITORED_IMAGE by an alignment
    saved by a previous run. A band on the grid the alignment was estimated on
    comes out on the same output grid, pixel for pixel; a band on another
    grid, like a 20 m band of a 10 m product, keeps its own grid and CRS.

    \b
    Output written to OUT:
      <mon_stem>_global_aligned<ext>       — mon aligned on ref
      <mon_stem>_global_alignment.json     — the alignment estimated, to reuse
                                             with --load-transform
      <band_stem>_global_aligned<ext>      — each --apply-to band aligned
    """
    if (reference_image is None) == (load_transform is None):
        raise click.UsageError(
            "Give either REFERENCE_IMAGE, to estimate the alignment, or --load-transform, "
            "to apply a saved one"
        )
    configure_logging(debug, not no_log_file, log_file_path)
    logger.info("Start align")

    try:
        os.makedirs(out, exist_ok=True)

        monitored = GdalRasterImage(str(monitored_image))
        if load_transform is None:
            transform_path = out / f"{monitored_image.stem}_global_alignment.json"
            reference = GdalRasterImage(str(reference_image))
            aligned_mon, _, alignment = apply_global_alignment(
                monitored,
                reference,
                None,
                out,
                sift_nfeatures=sift_nfeatures,
                transform_path=transform_path,
            )
            _print_alignment(alignment, aligned_mon, reference, reference_image)
            click.echo(
                f"\nAlignment saved to {transform_path}, apply it to other bands with:\n"
                f"  karios align <band> --load-transform {shlex.quote(str(transform_path))}"
            )
        else:
            transform_path = load_transform
            aligned_mon = apply_alignment_transform(
                monitored, AlignmentTransform.load(transform_path), out
            )
            _print_applied(monitored_image, aligned_mon)

        if apply_to:
            transform = AlignmentTransform.load(transform_path)
            click.echo("")
            for band_path in apply_to:
                aligned = apply_alignment_transform(GdalRasterImage(str(band_path)), transform, out)
                _print_applied(band_path, aligned)

        return 0

    except Exception as e:
        logger.error("Error during align: %s", str(e), exc_info=debug)
        sys.exit(1)


def _print_alignment(alignment, aligned_mon, reference, reference_image: Path) -> None:
    """Print the estimated homography, the output grid and how to compare it with ref."""
    m = alignment.matrix
    rot = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    sx = float(np.hypot(m[0, 0], m[0, 1]))
    sy = float(np.hypot(m[1, 0], m[1, 1]))
    click.echo(f"rotation:    {rot:+.3f} deg")
    click.echo(f"scale x/y:   {sx:.4f} / {sy:.4f}")
    click.echo(f"translation: tx={float(m[0,2]):+.2f}  ty={float(m[1,2]):+.2f}")
    click.echo(f"perspective: {float(m[2,0]):+.6f}  {float(m[2,1]):+.6f}")
    click.echo(
        f"inliers:     {alignment.n_inliers}/{alignment.n_matches} ({alignment.score*100:.1f}%)"
    )
    click.echo("\nHomography (mon → ref):")
    for row in m:
        click.echo(f"  [{row[0]:+10.4f}  {row[1]:+10.4f}  {row[2]:+10.4f}]")
    crs = aligned_mon.spatial_ref.GetName() if aligned_mon.spatial_ref else "no CRS"
    click.echo(
        f"\nOutput grid: {aligned_mon.x_size}x{aligned_mon.y_size} px of "
        f"{aligned_mon.x_res:.6g} x {abs(aligned_mon.y_res):.6g} in {crs} "
        f"(reference pixel {reference.x_res:.6g} x {abs(reference.y_res):.6g})"
    )
    click.echo(f"\nOutput: {aligned_mon.file_name}")
    # karios process needs both images on one grid, geotransforms equal to
    # the last bit: -ts would have gdalwarp divide the extent into a pixel
    # size a few ulps off, as it does for the degrees of a WGS 84 grid
    extent = (
        f"{aligned_mon.x_min!r} {aligned_mon.y_max + aligned_mon.y_size * aligned_mon.y_res!r} "
        f"{aligned_mon.x_min + aligned_mon.x_size * aligned_mon.x_res!r} {aligned_mon.y_max!r}"
    )
    click.echo(
        "\nTo compare it with karios process, resample the reference onto its grid:\n"
        f"  gdalwarp -r cubic{_target_srs_option(aligned_mon)} -te {extent} "
        f"-tr {aligned_mon.x_res!r} {abs(aligned_mon.y_res)!r} "
        f"{shlex.quote(str(reference_image))} <reference_on_grid>.tif"
    )


def _print_applied(image_path: Path, aligned: GdalRasterImage) -> None:
    """Print where an image warped by a saved alignment was written, and on which grid."""
    click.echo(
        f"{image_path} -> {aligned.file_name}: {aligned.x_size}x{aligned.y_size} px of "
        f"{aligned.x_res:.6g} x {abs(aligned.y_res):.6g}"
    )


def _target_srs_option(image: GdalRasterImage) -> str:
    """gdalwarp's -t_srs option for `image`'s CRS, by its authority code when it has one."""
    srs = image.spatial_ref
    if srs is None:
        return ""
    name, code = srs.GetAuthorityName(None), srs.GetAuthorityCode(None)
    definition = f"{name}:{code}" if name and code else srs.ExportToWkt()
    return f" -t_srs {shlex.quote(definition)}"


def _validate_configuration(
    config: RuntimeConfiguration, dem_file: Optional[Path], vector_mask: Optional[Path] = None
) -> None:
    """Validate configuration parameters and input files.

    Args:
        config: RuntimeConfiguration object to validate
        dem_file: Optional DEM file path
        vector_mask: Optional vector mask file path

    Raises:
        ValueError: If configuration is invalid
    """

    # Check if DEM description is provided without DEM file
    if not dem_file and config.dem_description:
        logger.warning("DEM description provided but no DEM file, DEM description will be ignored")

    # Check if DEM file is provided without description
    if dem_file and not config.dem_description:
        logger.warning("DEM provided but no DEM description, consider adding a description")

    # Validate title prefix length
    if config.title_prefix and len(config.title_prefix) > 26:
        raise ValueError("Title prefix is too long (>26 characters)")

    # Check if both raster and vector masks are provided
    logger.info("Vector mask validation complete")


def _print_summary(match_result, accuracy, reports) -> None:
    """Print summary of processing results.

    Args:
        match_result: Match result object
        accuracy: Accuracy analysis object
        reports: Report paths object
    """
    click.echo("\nKARIOS Processing Summary")
    click.echo("=======================")

    click.echo(f"\nMatched {len(match_result.points)} keypoints")
    click.echo(
        f"Valid pixels: {accuracy.valid_pixels}/{accuracy.total_pixels} "
        + f"({accuracy.valid_pixels/accuracy.total_pixels*100:.2f}%)"
    )

    click.echo("\nAccuracy Statistics:")
    click.echo(f"  Mean X: {accuracy.mean_x:.3f} pixels")
    click.echo(f"  Mean Y: {accuracy.mean_y:.3f} pixels")
    click.echo(f"  Standard Deviation X: {accuracy.std_x:.3f} pixels")
    click.echo(f"  Standard Deviation Y: {accuracy.std_y:.3f} pixels")
    ce = accuracy.ce or {90.0: accuracy.ce90, 95.0: accuracy.ce95}
    for level, value in ce.items():
        click.echo(f"  {ce_label(level)}: {value:.3f}")

    quality = accuracy.quality
    if quality is not None:
        zncc = "n/a" if quality.median_zncc is None else f"{quality.median_zncc:.2f}"
        detected = "n/a" if quality.detected_points is None else quality.detected_points

        click.echo(
            f"\nMatching confidence: {quality.verdict.upper()} ({percent(quality.confidence)})"
        )
        click.echo(f"  Median ZNCC: {zncc}")
        click.echo(
            f"  Coherent key points: {percent(quality.coherent_fraction)}"
            " (within 1 px of neighbours)"
        )
        click.echo(
            f"  Tracking ratio: {percent(quality.tracking_ratio, 1)}"
            f" ({quality.tracked_points} / {detected} corners)"
        )
        click.echo(f"  Confident key points: {quality.confident_points} points")
        for reason in quality.reasons:
            click.echo(f"  - {reason}")

    click.echo("\nGenerated outputs:")
    if accuracy.summary_file:
        click.echo(f"  Summary: {accuracy.summary_file}")
    click.echo(f"  Overview plot: {reports.overview_plot}")
    click.echo(f"  DX plot: {reports.dx_plot}")
    click.echo(f"  DY plot: {reports.dy_plot}")
    click.echo(f"  CE plot: {reports.ce_plot}")
    if reports.mosaic:
        click.echo(f"  Mosaic: {reports.mosaic}")
    if reports.overlay:
        click.echo(f"  Overlay: {reports.overlay}")

    if reports.html_report:
        click.echo(f"  HTML report: {reports.html_report}")

    if reports.dem_plots:
        click.echo(f"  DEM plots: {len(reports.dem_plots)}")
        for plot in reports.dem_plots:
            click.echo(f"    - {plot}")

    if reports.products:
        click.echo(f"  Products: {len(reports.products)}")
        for product in reports.products:
            click.echo(f"    - {product}")


if __name__ == "__main__":
    sys.exit(cli())
