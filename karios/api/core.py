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
"""KARIOS API core module.

Provides the main entry point for the KARIOS API functionality.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from karios.accuracy_analysis.accuracy_statistics import GeometricStat, ce_key
from karios.accuracy_analysis.quality_control import (
    DOUBTFUL,
    UNRELIABLE,
    QualityControl,
    assess_quality,
    percent,
)
from karios.api.config import RuntimeConfiguration
from karios.core.configuration import ProcessingConfiguration
from karios.core.errors import KariosException
from karios.core.image import GdalRasterImage, get_image_resolution, shift_image
from karios.core.image_downsampling import (
    downsample_raster,
    reduce_reference,
    reference_reduction,
)
from karios.core.radiometry import fast_percentile
from karios.core.utils import get_filename
from karios.matcher.klt import KLT
from karios.matcher.large_offset import LargeOffsetMatcher
from karios.matcher.patch_scores import compute_patch_scores
from karios.report.chip_service import ChipService
from karios.report.circular_error_plot import CircularErrorPlot
from karios.report.coverage_plot import (
    CoveragePlot,
    compute_density_grid,
    coverage_statistics,
)
from karios.report.html_report import HtmlReportGenerator
from karios.report.mosaic import equalized_pair, generate_mosaic, generate_overlay
from karios.report.overview_plot import OverviewPlot
from karios.report.product_generator import ProductGenerator
from karios.report.shift_by_alt_plot import MeanShiftByAltitudeGroupPlot
from karios.report.shift_by_row_col_plot import MeanShiftByRowColGroupPlot

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """Result of image matching process."""

    points: pd.DataFrame
    reference_image: GdalRasterImage
    monitored_image: GdalRasterImage
    mask: Optional[GdalRasterImage] = None
    detected_points: Optional[int] = None
    """Corners KLT tracked, None when the key points were reloaded from the CSV"""


@dataclass
class ShiftedImage:
    """Describe a shifted image"""

    image: GdalRasterImage
    """shifted image"""
    x_offset: int
    """X/col offset compared to original image in pixel"""
    y_offset: int
    """Y/row offset compared to original image in pixel"""


@dataclass
class AccuracyAnalysis:
    """Result of accuracy analysis."""

    statistics: GeometricStat
    mean_x: float
    mean_y: float
    std_x: float
    std_y: float
    ce90: float
    ce95: float
    rmse: float
    min_error: float
    max_error: float
    std_dev: float
    num_points: int
    valid_pixels: int
    total_pixels: int
    quality: Optional[QualityControl] = None
    """Confidence that the key points measure a real misregistration"""
    summary_file: Optional[str] = None
    """summary.json, the statistics and the confidence, machine readable"""
    ce: dict[float, float] = field(default_factory=dict)
    """Circular error at each configured level (accuracy_analysis.ce_levels), by level in percent"""


@dataclass
class ReportPaths:
    """Paths to generated reports."""

    overview_plot: str
    dx_plot: str
    dy_plot: str
    ce_plot: str
    dem_plots: list[str]
    products: list[str]
    html_report: Optional[str] = None
    mosaic: Optional[str] = None
    overlay: Optional[str] = None
    coverage_plot: Optional[str] = None


class KariosAPI:
    """Main API class for KARIOS functionality.

    This class provides the primary interface for image matching, accuracy analysis,
    and report generation. It separates processing configuration from input data,
    allowing the same configuration to be reused for multiple image pairs.

    Example:
        >>> # Create configuration once
        >>> config = RuntimeConfiguration(
        ...     output_directory="/results",
        ...     gen_kp_mask=True,
        ...     pixel_size=1.0
        ... )
        >>> api = KariosAPI(processing_config, config)
        >>>
        >>> # Process multiple image pairs with same configuration
        >>> result1 = api.process("image1.tif", "reference.tif")
        >>> result2 = api.process("image2.tif", "reference.tif")
    """

    def __init__(
        self,
        processing_configuration: ProcessingConfiguration,
        runtime_configuration: RuntimeConfiguration,
    ):
        """Initialize the KARIOS API with processing and runtime configuration.

        Args:
            processing_configuration: Configuration for KLT matching, accuracy analysis,
                and plotting parameters
            runtime_configuration: Runtime configuration specifying output settings,
                optional mask/DEM files, and processing flags.
                Does not include input image paths - these are
                provided to processing methods.
        """
        self._processing_configuration = processing_configuration
        self._runtime_configuration = runtime_configuration

        # Initialize KLT matcher
        self._klt = KLT(
            self._processing_configuration.klt_configuration,
            self._runtime_configuration.gen_delta_raster,
            self._runtime_configuration.output_directory,
            self._runtime_configuration.no_values,
            self._runtime_configuration.enable_coarse_to_fine,
            laplacian_power=self._runtime_configuration.laplacian_power,
        )

        #
        self._large_shift_applied = False
        # Corners KLT detected for the key points, None when reloaded from the CSV
        self._detected_points: Optional[int] = None

        # Prepare output dir
        self._check_output_dir()

    @property
    def klt_auto_selected_ksize(self) -> tuple[int, int] | None:
        """Return the kernel sizes chosen by auto mode, or None if not in auto mode."""
        return self._klt.auto_selected_ksize

    @property
    def klt_resolved_invert_polarity(self) -> bool:
        """Resolved monitored-pixel inversion: configured value, or auto's dominant choice."""
        mode = self._processing_configuration.klt_configuration.laplacian_invert_polarity
        if mode == "auto":
            return self._klt.auto_selected_polarity == "inverted"
        return bool(mode)

    @property
    def klt_ksize_label(self) -> str:
        """Human-readable label for the Laplacian kernel size used during matching."""
        ksize = self._processing_configuration.klt_configuration.laplacian_kernel_size
        if ksize == "auto":
            selected = self._klt.auto_selected_ksize
            if selected is None:
                return "Auto (no tile selected)"
            mon_k, ref_k = selected
            return f"mon={mon_k}, ref={ref_k} (auto)"
        if isinstance(ksize, dict):
            mon_k = ksize.get("mon", ksize.get("ref"))
            ref_k = ksize.get("ref", ksize.get("mon"))
            return f"mon={mon_k}, ref={ref_k}"
        return str(ksize)

    @property
    def klt_polarity_label(self) -> str:
        """Human-readable label for the Laplacian polarity used during matching."""
        mode = self._processing_configuration.klt_configuration.laplacian_invert_polarity
        if mode == "auto":
            dominant = self._klt.auto_selected_polarity
            if dominant is None:
                return "Auto (no tile selected)"
            return f"{dominant} (auto)"
        return "Inverted" if mode else "Normal"

    def match_images(
        self,
        monitored_image_path: Path,
        reference_image_path: Path,
        mask_file_path: Optional[Path] = None,
        resume: bool = False,
        vector_mask_path: Optional[Path] = None,
        dem_file_path: Optional[Path] = None,
    ) -> MatchResult:
        """Match the monitored image against the reference image.

        Args:
            monitored_image_path: Path to the monitored image
            reference_image_path: Path to the reference image
            mask_file_path: Optional path to mask file for excluding pixels from matching.
                Mask should be compatible with the monitored image.
            resume: Whether to resume from previous analysis
            vector_mask_path: Optional path to vector mask file (GeoJSON, Shapefile, etc.)
                for excluding pixels from matching. Will be rasterized to match the monitored image.
            dem_file_path: Optional path to DEM file. When provided, the DEM elevation at each
                key point is added as an "alt" column in the output CSV.

        Returns:
            MatchResult: Object containing match points and statistics
        """

        # Load images
        reference_image, monitored_image = self._load_images(
            reference_image_path, monitored_image_path
        )

        # Load mask if provided (raster or vector)
        mask = self._load_mask(monitored_image, mask_file_path, vector_mask_path)

        # Optionally downsample inputs before any further processing.
        monitored_image, reference_image, mask = self._maybe_downsample(
            monitored_image, reference_image, mask
        )

        # Load DEM if provided, to add elevation to the output CSV
        dem = self._load_dem(reference_image, dem_file_path)

        # Handle large offset detection if enabled
        if self._runtime_configuration.enable_large_shift_detection:
            logger.warning("Large shift detection enable, this is an experimental feature.")
            shifted_image = self._detect_large_offset(reference_image, monitored_image)

            if shifted_image:
                monitored_image.clear_cache()  # force clean
                monitored_image = shifted_image.image

                self._large_shift_applied = True

                logger.info("Switch monitored image to %s", monitored_image.filepath)
                points = self._get_match_points(resume, monitored_image, reference_image, mask, dem)

                # Apply offset to match results
                logger.info("Apply offset to KLT matcher result")
                points["dx"] = points["dx"] + shifted_image.x_offset
                points["dy"] = points["dy"] + shifted_image.y_offset
            else:
                logger.info("Large shift too tight to be applyed, do not apply")
                points = self._get_match_points(resume, monitored_image, reference_image, mask, dem)
        else:
            points = self._get_match_points(resume, monitored_image, reference_image, mask, dem)

        # Filter out key points with specified DN values
        points = self._filter_by_dn_values(
            points, monitored_image, reference_image, self._runtime_configuration.no_values
        )

        return MatchResult(
            points=points,
            reference_image=reference_image,
            monitored_image=monitored_image,
            mask=mask,
            detected_points=self._detected_points,
        )

    def analyze_accuracy(self, match_result: MatchResult) -> AccuracyAnalysis:
        """Analyze the accuracy of image matching.

        Args:
            match_result: Result from match_images

        Returns:
            AccuracyAnalysis: Object containing accuracy statistics
        """
        acc_config = self._processing_configuration.accuracy_analysis_configuration
        stats = GeometricStat(
            acc_config,
            match_result.points,
            match_result.monitored_image.have_pixel_resolution(),
        )

        # Compute number of valid pixels considering mask if any
        masked_image = match_result.monitored_image.array
        if match_result.mask is not None:
            masked_image = np.copy(match_result.monitored_image.array)
            masked_image[match_result.mask.array == 0] = 0

        if self._runtime_configuration.no_values:
            # the mask counts these as data otherwise, overstating the overlap
            masked_image = np.where(
                np.isin(masked_image, self._runtime_configuration.no_values), 0, masked_image
            )

        nb_valid_pixel = np.count_nonzero(masked_image)
        logger.info("NB of valid px %s", nb_valid_pixel)
        logger.info(
            "NB of total px %s",
            match_result.monitored_image.x_size * match_result.monitored_image.y_size,
        )
        total_pixels = match_result.monitored_image.x_size * match_result.monitored_image.y_size

        # Compute stats
        stats.compute_stats(nb_valid_pixel)

        # Save statistics file
        stats.update_statistic_file(
            match_result.reference_image.file_name,
            match_result.monitored_image.file_name,
            str(Path(self._runtime_configuration.output_directory) / "correl_res.txt"),
        )

        # Calculate CE metrics
        img_res = get_image_resolution(
            match_result.monitored_image,
            match_result.reference_image,
            self._runtime_configuration.pixel_size,
        )
        img_res = img_res if img_res is not None else 1.0
        ce90 = stats.compute_percentile(0.9, img_res)
        ce95 = stats.compute_percentile(0.95, img_res)
        ce = stats.compute_ce(img_res)

        # Combined (x, y) error figures, for the QGIS plugin (undefined without any confident point)
        if stats.valid:
            rmse = np.sqrt(stats.mean_x**2 + stats.mean_y**2 + stats.std_x**2 + stats.std_y**2)
            min_error = np.sqrt(stats.min_x**2 + stats.min_y**2)
            max_error = np.sqrt(stats.max_x**2 + stats.max_y**2)
            std_dev = np.sqrt(stats.std_x**2 + stats.std_y**2)
        else:
            rmse = min_error = max_error = std_dev = float("nan")

        quality = assess_quality(
            match_result.points, acc_config.confidence_threshold, match_result.detected_points
        )
        log = {UNRELIABLE: logger.error, DOUBTFUL: logger.warning}.get(quality.verdict, logger.info)
        log(
            "Matching confidence: %s (%s)%s",
            quality.verdict,
            percent(quality.confidence),
            "".join(f"\n  - {reason}" for reason in quality.reasons),
        )

        # Without any confident point, the statistics are left undefined
        nan = float("nan")
        accuracy = AccuracyAnalysis(
            statistics=stats,
            mean_x=stats.mean_x if stats.valid else nan,
            mean_y=stats.mean_y if stats.valid else nan,
            std_x=stats.std_x if stats.valid else nan,
            std_y=stats.std_y if stats.valid else nan,
            ce90=ce90,
            ce95=ce95,
            rmse=rmse,
            min_error=min_error,
            max_error=max_error,
            std_dev=std_dev,
            num_points=stats.sample_pixel if stats.valid else 0,
            valid_pixels=nb_valid_pixel,
            total_pixels=total_pixels,
            quality=quality,
            ce=ce,
        )
        accuracy.summary_file = str(
            Path(self._runtime_configuration.output_directory) / "summary.json"
        )
        self._write_summary(match_result, accuracy, acc_config.confidence_threshold)
        return accuracy

    def _write_summary(
        self, match_result: MatchResult, accuracy: AccuracyAnalysis, confidence_threshold: float
    ) -> None:
        """Write the statistics and the matching confidence to accuracy.summary_file as JSON."""

        def number(value):
            value = float(value)
            return value if math.isfinite(value) else None

        summary = {
            "monitored_image": match_result.monitored_image.file_name,
            "reference_image": match_result.reference_image.file_name,
            "matched_points": len(match_result.points),
            "valid_pixels": int(accuracy.valid_pixels),
            "total_pixels": int(accuracy.total_pixels),
            "confidence_threshold": confidence_threshold,
            # null when no ZNCC selection applied (not configured, or no ZNCC computed)
            "zncc_threshold": accuracy.statistics.zncc_threshold,
            "statistics": {
                # key points the statistics are computed on
                "num_points": int(accuracy.num_points),
                "mean_x": number(accuracy.mean_x),
                "mean_y": number(accuracy.mean_y),
                "std_x": number(accuracy.std_x),
                "std_y": number(accuracy.std_y),
                "ce90": number(accuracy.ce90),
                "ce95": number(accuracy.ce95),
                # the other configured levels: ce99.7...
                **{ce_key(level): number(value) for level, value in accuracy.ce.items()},
            },
            "quality": accuracy.quality.to_dict(),
        }
        with open(accuracy.summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    def generate_reports(
        self,
        match_result: MatchResult,
        accuracy_analysis: AccuracyAnalysis,
        dem_file_path: Optional[Path] = None,
    ) -> ReportPaths:
        """Generate reports and visualizations.

        Args:
            match_result: Result from match_images
            accuracy_analysis: Result from analyze_accuracy
            dem_file_path: Optional path to DEM file for altitude-based analysis.
                DEM should be compatible with the reference image.

        Returns:
            ReportPaths: Object containing paths to generated reports
        """

        output_dir = self._runtime_configuration.output_directory

        # Generate products (mask, rasters, etc.)
        product_generator = ProductGenerator(
            self._runtime_configuration,
            match_result.points,
            match_result.reference_image,
        )
        product_paths = product_generator.generate_products()

        # Generate standard plots...
        overview_path = self._generate_overview_plot(match_result, output_dir)
        dx_plot_path = self._generate_dx_plot(match_result, output_dir)
        dy_plot_path = self._generate_dy_plot(match_result, output_dir)
        ce_plot_path = self._generate_ce_plot(match_result, accuracy_analysis, output_dir)
        # Both images equalized once when the mosaic and the overlay use them
        equalized = None
        config = self._runtime_configuration
        if config.mosaic_tile_size and config.generate_overlay:
            equalized = equalized_pair(
                match_result.monitored_image,
                match_result.reference_image,
                mask=match_result.mask,
                no_values=self._runtime_configuration.no_values,
            )
        mosaic_path = (
            self._generate_mosaic(match_result, output_dir, equalized)
            if self._runtime_configuration.mosaic_tile_size
            else None
        )
        overlay_path = (
            self._generate_overlay(match_result, output_dir, equalized)
            if self._runtime_configuration.generate_overlay
            else None
        )

        # Generate DEM plots if DEM is provided
        dem_plots = self._generate_dem_plots(match_result, output_dir, dem_file_path)

        # Debug mode: also analyze how uniformly key points cover the scene,
        # not just how many were found.
        coverage_plot_path = None
        if self._runtime_configuration.debug:
            coverage_plot_path = self._generate_coverage_plot(match_result, output_dir)

        report_paths = ReportPaths(
            overview_plot=str(overview_path),
            dx_plot=str(dx_plot_path),
            dy_plot=str(dy_plot_path),
            ce_plot=str(ce_plot_path),
            dem_plots=dem_plots,
            products=product_paths,
            mosaic=str(mosaic_path) if mosaic_path else None,
            overlay=str(overlay_path) if overlay_path else None,
            coverage_plot=str(coverage_plot_path) if coverage_plot_path else None,
        )

        # Always generate HTML report
        html_generator = HtmlReportGenerator(
            Path(output_dir),
            match_result,
            accuracy_analysis,
            report_paths,
            self._runtime_configuration,
            dem_file_path,
            laplacian_polarity_label=self.klt_polarity_label,
            laplacian_ksize_label=self.klt_ksize_label,
            processing_config=self._processing_configuration,
        )
        report_paths.html_report = str(html_generator.generate())

        # make sure all are closed
        plt.close("all")

        return report_paths

    def _generate_chips(self, match_result: MatchResult):
        chips_service = ChipService()
        chips_service.generate_chips(
            match_result.monitored_image,
            match_result.reference_image,
            match_result.points,
            self._processing_configuration.accuracy_analysis_configuration.confidence_threshold,
            self._runtime_configuration.output_directory,
            laplacian_ksize=self._resolve_laplacian_ksize(),
            laplacian_power=self._runtime_configuration.laplacian_power,
        )

    def _resolve_laplacian_ksize(self) -> dict[str, int] | None:
        ksize = self._processing_configuration.klt_configuration.laplacian_kernel_size
        if ksize == "auto":
            selected = self._klt.auto_selected_ksize
            if selected is None:
                return None
            mon_k, ref_k = selected
            return {"mon": mon_k, "ref": ref_k}
        if isinstance(ksize, dict):
            return ksize
        return {"mon": ksize, "ref": ksize}

    def process(
        self,
        monitored_image_path: Path,
        reference_image_path: Path,
        mask_file_path: Optional[Path] = None,
        dem_file_path: Optional[Path] = None,
        resume: bool = False,
        vector_mask_path: Optional[Path] = None,
    ) -> tuple[MatchResult, AccuracyAnalysis, ReportPaths]:
        """Complete processing pipeline combining matching, analysis and reporting.

        This method performs the full KARIOS workflow:
        1. Image matching using KLT feature tracking
        2. Accuracy analysis with statistical metrics
        3. Report, visualization generation and chips

        The processing configuration and output settings are defined by the
        RuntimeConfiguration provided during API initialization, while the specific
        input files are provided as parameters to this method.

        Args:
            monitored_image_path: Path to the image to be analyzed for shifts/changes
            reference_image_path: Path to the stable reference image for comparison
            mask_file_path: Optional Path to mask file for excluding pixels from matching.
                        Mask should be compatible with the monitored image.
            dem_file_path: Optional Path to DEM file for altitude-based analysis.
                        DEM should be compatible with the reference image.
            resume: Whether to resume from previous analysis (skip KLT if CSV exists)
            vector_mask_path: Optional Path to vector mask file (GeoJSON, Shapefile, etc.)
                        for excluding pixels from matching. Will be rasterized to match
                        the monitored image.

        Returns:
            Tuple containing:
            - MatchResult: Key point matches and image objects
            - AccuracyAnalysis: Statistical accuracy metrics (CE90, RMSE, etc.)
            - ReportPaths: File paths to generated reports and visualizations

        Raises:
            KariosException: If images are not compatible (different projections/sizes)

        Example:
            >>> api = KariosAPI(proc_config, runtime_config)
            >>> match, accuracy, reports = api.process("mon.tif", "ref.tif", "mask.tif", "dem.tif")
            >>> print(f"CE90: {accuracy.ce90:.3f}")
        """

        logger.info("Process %s", monitored_image_path)

        match_result = self.match_images(
            monitored_image_path,
            reference_image_path,
            mask_file_path,
            resume,
            vector_mask_path,
            dem_file_path,
        )

        accuracy = self.analyze_accuracy(match_result)

        # Generate chips before reports so chips.html can scan the chip directories
        if self._runtime_configuration.generate_kp_chips and not self._large_shift_applied:
            self._generate_chips(match_result)

        reports = self.generate_reports(match_result, accuracy, dem_file_path)

        return match_result, accuracy, reports

    def _check_output_dir(self):
        output_dir_path = Path(self._runtime_configuration.output_directory)
        if not output_dir_path.exists():
            output_dir_path.mkdir(parents=True)
        else:
            logger.warning(
                "Output dir %s already exists, some files could be overridden.",
                output_dir_path,
            )

    def _check_quality(self, monitored_image: GdalRasterImage, reference_image: GdalRasterImage):
        """This function verify input image quality by:
        - verifying dynamic range at 2 and 98 percentile

        Args:
            monitored_image (GdalRasterImage): monitored image to check
            reference_image (GdalRasterImage): reference image to check
        """

        for label, image in (("monitored", monitored_image), ("reference", reference_image)):
            if not self._has_low_dynamic_range(image.array):
                continue
            logger.warning("Low dynamic range detected for %s, you could get poor results", label)

    @staticmethod
    def _has_low_dynamic_range(array) -> bool:
        """Whether the 2-98 percentile span is too narrow to match on.

        The threshold only makes sense against integer digital numbers. A float
        raster carrying reflectance in [0, 1] spans well under 10 by definition,
        so the same test would flag every such product regardless of its quality.
        Floats are judged against their own scale instead.
        """
        if np.issubdtype(array.dtype, np.floating):
            low, high = np.nanpercentile(array, [2, 98])
        else:
            # integers hold no NaN: np.percentile, from a histogram when 8 or 16-bit
            low, high = fast_percentile(array, [2, 98])
        span = high - low
        if np.issubdtype(array.dtype, np.floating):
            return span <= 0.01 * abs(high) if high else True

        return span <= 10

    def _maybe_downsample(
        self,
        monitored_image: GdalRasterImage,
        reference_image: GdalRasterImage,
        mask: Optional[GdalRasterImage],
    ) -> tuple[GdalRasterImage, GdalRasterImage, Optional[GdalRasterImage]]:
        """Apply integer block_reduce downsampling when the config requests it.

        Writes downsampled GeoTIFFs into the output directory so the rest of
        the pipeline (chips, plots, products) works against the reduced
        resolution. The mask is reduced with np.min so any masked sub-pixel
        causes the resulting pixel to be masked.
        """
        ds_conf = self._processing_configuration.image_downsampling_configuration
        ratio = ds_conf.ratio if ds_conf is not None else 1
        if ratio <= 1:
            return monitored_image, reference_image, mask

        logger.info("Image downsampling enabled: ratio=%d", ratio)
        out_dir = Path(self._runtime_configuration.output_directory)
        mon_path = out_dir / f"downsampled_x{ratio}_{monitored_image.file_name}"
        ref_path = out_dir / f"downsampled_x{ratio}_{reference_image.file_name}"
        monitored_image = downsample_raster(monitored_image, ratio, mon_path)
        reference_image = downsample_raster(reference_image, ratio, ref_path)
        if mask is not None:
            mask_path = out_dir / f"downsampled_x{ratio}_{mask.file_name}"
            mask = downsample_raster(mask, ratio, mask_path)
        return monitored_image, reference_image, mask

    def _load_images(
        self, ref_file_path: Path, mon_file_path: Path
    ) -> tuple[GdalRasterImage, GdalRasterImage]:
        """Build GdalRasterImage objects and check compatibility.

        Args:
            ref_file_path: File path to reference image
            mon_file_path: File path to monitored image

        Raises:
            KariosException: If monitored image is not compatible with reference image

        Returns:
            Tuple containing reference image and monitored image
        """
        monitored_image = GdalRasterImage(mon_file_path)
        reference_image = GdalRasterImage(ref_file_path)

        self._check_quality(monitored_image, reference_image)

        if not monitored_image.is_compatible_with(reference_image):
            reduced_reference, hint = self._reduce_reference(reference_image, monitored_image)
            if reduced_reference is None:
                raise KariosException(
                    f"""Monitored image geo info not compatible with reference image:
            * Monitored image : {monitored_image.image_information}
            * Reference image : {reference_image.image_information}
            {hint}"""
                )
            reference_image = reduced_reference

        return reference_image, monitored_image

    def _reduce_reference(
        self, reference_image: GdalRasterImage, monitored_image: GdalRasterImage
    ) -> tuple[Optional[GdalRasterImage], str]:
        """Block-reduce a finer reference onto the monitored grid, when enabled and exact.

        Returns:
            (reduced reference, "") or (None, a hint on why the pair is still
            incompatible, for the error message)
        """
        ds_conf = self._processing_configuration.image_downsampling_configuration
        enabled = ds_conf is not None and ds_conf.reduce_reference
        if not enabled:
            reduction, _ = reference_reduction(reference_image, monitored_image)
            hint = (
                f"The reference is {reduction[0]}x finer on the same grid and could be "
                "block-reduced onto the monitored grid, but this is disabled: remove the "
                "--no-reference-reduction option, or set "
                "processing_configuration.image_downsampling.reduce_reference to true."
                if reduction is not None
                else ""
            )
            return None, hint
        reduced, reason = reduce_reference(
            reference_image, monitored_image, Path(self._runtime_configuration.output_directory)
        )
        if reduced is None:
            return None, f"The reference cannot be block-reduced onto the monitored grid: {reason}."
        return reduced, ""

    def _load_mask(
        self,
        monitored_image: GdalRasterImage,
        mask_file_path: Optional[Path],
        vector_mask_path: Optional[Path] = None,
    ) -> Optional[GdalRasterImage]:
        """Load mask as GdalRasterImage and check compatibility with monitored image.

        When both raster and vector masks are provided, they are combined with a logical AND:
        A pixel is valid only if it is valid in BOTH masks (raster AND vector).

        Args:
            monitored_image: Monitored image to check compatibility against
            mask_file_path: Path to raster mask file
            vector_mask_path: Optional path to vector mask file (GeoJSON, Shapefile, etc.)

        Raises:
            KariosException: If mask is not compatible with monitored image

        Returns:
            Mask if compatible with monitored image, None if no mask provided
        """
        import numpy as np

        raster_mask = None
        vector_mask = None

        # Load raster mask if provided
        if mask_file_path:
            logger.info("Load raster mask file %s", mask_file_path)
            raster_mask = GdalRasterImage(mask_file_path)
            if not raster_mask.is_compatible_with(monitored_image):
                raise KariosException(f"""Mask geo info not compatible with monitored image:
            * Mask image : {raster_mask.image_information}
            * Monitored image : {monitored_image.image_information}
            """)
            logger.info("Raster mask loaded")

        # Load vector mask if provided
        if vector_mask_path:
            logger.info("Load vector mask file %s", vector_mask_path)
            from karios.core.image import rasterize_vector_mask

            # In the output directory rather than a temporary file: the mask is
            # read again by the reports, and temporary files were never removed
            output_dir = Path(self._runtime_configuration.output_directory)
            vector_mask = rasterize_vector_mask(
                str(vector_mask_path), monitored_image, str(output_dir / "vector_mask.tif")
            )
            logger.info("Vector mask rasterized and loaded")

        # If no masks provided, return None
        if raster_mask is None and vector_mask is None:
            logger.info("No mask provided")
            return None

        # If only one mask, return it
        if raster_mask is None:
            return vector_mask
        if vector_mask is None:
            return raster_mask

        # Combine both masks with AND logic
        logger.info("Combining raster and vector masks with AND logic")
        combined_array = np.logical_and(raster_mask.array > 0, vector_mask.array > 0).astype(
            np.uint8
        )

        # Create combined mask, next to the other outputs
        output_dir = Path(self._runtime_configuration.output_directory)
        combined_path = str(output_dir / "combined_mask.tif")
        raster_mask.to_raster(combined_path, combined_array)
        combined_mask = GdalRasterImage(combined_path)

        # Log statistics
        raster_valid = np.sum(raster_mask.array > 0)
        vector_valid = np.sum(vector_mask.array > 0)
        combined_valid = np.sum(combined_array > 0)
        logger.info(
            "Mask combination: raster=%d valid pixels, vector=%d valid pixels, combined=%d valid pixels (AND logic)",
            raster_valid,
            vector_valid,
            combined_valid,
        )

        return combined_mask

    def _load_dem(
        self, reference_image: GdalRasterImage, dem_file_path: Optional[Path]
    ) -> Optional[GdalRasterImage]:
        """Load DEM as GdalRasterImage and check compatibility with reference image.

        Args:
            reference_image: Reference image to check compatibility against
            dem_file_path: Path to DEM file

        Raises:
            KariosException: If DEM is not compatible with reference image

        Returns:
            DEM if present and compatible with reference image, None if no DEM provided
        """
        if not dem_file_path:
            return None

        dem = GdalRasterImage(dem_file_path)
        if not dem.is_compatible_with(reference_image):
            raise KariosException(
                f"""DEM geo info not compatible with reference image shape or resolution:
            * DEM image : {dem.image_information}
            * Reference image : {reference_image.image_information}
            """
            )
        return dem

    def _filter_by_dn_values(
        self,
        points: pd.DataFrame,
        monitored_image: GdalRasterImage,
        reference_image: GdalRasterImage,
        no_values: Optional[list[float]],
    ) -> pd.DataFrame:
        """Filter out key points where reference or monitored image has specified DN values.

        In addition to user-provided no_values (applied to both images), each
        image's GDAL-declared no-data value is excluded from that image only.

        Args:
            points: DataFrame containing match points with x0, y0 coordinates
            monitored_image: Monitored image GdalRasterImage object
            reference_image: Reference image GdalRasterImage object
            no_values: List of DN values to filter out. If None or empty, only
                per-image no-data values from the rasters are applied.

        Returns:
            Filtered DataFrame with key points having excluded DN values removed
        """
        ref_nd = reference_image.no_data_value
        mon_nd = monitored_image.no_data_value

        if not no_values and ref_nd is None and mon_nd is None:
            logger.info("No DN value filtering requested")
            return points

        if no_values:
            logger.info("Filtering key points with DN values: %s", no_values)
        if ref_nd is not None:
            logger.info("Reference image no-data value: %s (auto-applied)", ref_nd)
        if mon_nd is not None:
            logger.info("Monitored image no-data value: %s (auto-applied)", mon_nd)

        # Convert coordinates to integers for pixel access
        x_coords = points["x0"].astype(int).values
        y_coords = points["y0"].astype(int).values

        # Get DN values at key point locations for both images
        ref_values = reference_image.array[y_coords, x_coords]
        mon_values = monitored_image.array[y_coords, x_coords]

        # Create mask for points to keep (points where neither image has excluded values)
        keep_mask = np.ones(len(points), dtype=bool)

        for no_value in no_values or []:
            # Mark points where reference or monitored image has the excluded value
            exclude_mask = (ref_values == no_value) | (mon_values == no_value)
            keep_mask &= ~exclude_mask
            excluded_count = np.sum(exclude_mask)
            if excluded_count > 0:
                logger.info(
                    "Excluded %d key points with DN value %d (reference or monitored image)",
                    excluded_count,
                    no_value,
                )

        # Per-image auto no-data exclusion (each value applies only to its source image)
        for label, image_nd, image_values in (
            ("reference", ref_nd, ref_values),
            ("monitored", mon_nd, mon_values),
        ):
            if image_nd is None:
                continue
            exclude_mask = image_values == image_nd
            keep_mask &= ~exclude_mask
            excluded_count = np.sum(exclude_mask)
            if excluded_count > 0:
                logger.info(
                    "Excluded %d key points with no-data value %s (%s image)",
                    excluded_count,
                    image_nd,
                    label,
                )

        # Apply filter
        filtered_points = points[keep_mask].copy()

        logger.info(
            "Filtered %d/%d key points (%.2f%% removed)",
            len(points) - len(filtered_points),
            len(points),
            (len(points) - len(filtered_points)) / len(points) * 100 if len(points) > 0 else 0,
        )

        return filtered_points

    def _detect_large_offset(
        self, reference_image: GdalRasterImage, monitored_image: GdalRasterImage
    ) -> Optional[ShiftedImage]:
        """Detect and compensate for large offsets between images.

        Args:
            reference_image: Reference image
            monitored_image: Monitored image

        Returns:
            ShiftedImage if shift was applied, None otherwise
        """
        # Compute large offset
        large_offset_matcher = LargeOffsetMatcher(reference_image, monitored_image)
        offsets = large_offset_matcher.match()
        logging.info("Large offset found: %s", offsets)

        offset_threshold = (
            self._processing_configuration.shift_image_processing_configuration.bias_correction_min_threshold
        )

        # Only apply offset if it exceeds threshold
        if abs(offsets[1]) < offset_threshold:
            offsets[1] = 0  # do not shift on this axis
        else:
            logger.info("Will apply X offset %s", offsets[1])

        if abs(offsets[0]) < offset_threshold:
            offsets[0] = 0  # do not shift on this axis
        else:
            logger.info("Will apply Y offset %s", offsets[0])

        # Apply shift if needed
        if offsets[0] != 0 or offsets[1] != 0:
            logger.info("Do shift for large offset")
            new_monitored_array = shift_image(
                monitored_image.array, x_off=offsets[1], y_off=offsets[0]
            )
            mon_filename = Path(monitored_image.file_name)
            shifted_name = f"{mon_filename.stem}_shifted{mon_filename.suffix}"

            shifted_image_path = Path(self._runtime_configuration.output_directory) / shifted_name
            monitored_image.to_raster(str(shifted_image_path), new_monitored_array)
            shifted_monitored_image = GdalRasterImage(str(shifted_image_path))

            return ShiftedImage(shifted_monitored_image, offsets[1], offsets[0])

        return None

    def _get_match_points(
        self,
        resume: bool,
        monitored_image: GdalRasterImage,
        reference_image: GdalRasterImage,
        mask: Optional[GdalRasterImage],
        dem: Optional[GdalRasterImage] = None,
    ) -> pd.DataFrame:
        """Get match points either by running KLT or reading from CSV.

        Args:
            resume: Whether to resume from previous analysis
            monitored_image: Monitored image
            reference_image: Reference image
            mask: Optional mask image
            dem: Optional DEM, used to add an "alt" column to the CSV

        Returns:
            DataFrame containing match points
        """

        filename = f"KLT_matcher_{get_filename(monitored_image.filepath)}_{get_filename(reference_image.filepath)}"
        csv_file = Path(self._runtime_configuration.output_directory) / f"{filename}.csv"
        self._detected_points = None

        if not resume:
            # Run matcher if not resuming
            if csv_file.exists():
                logger.warning("CSV file exists, will overwrite it: %s", str(csv_file))
                csv_file.unlink()
            points = self._compute_matches(monitored_image, reference_image, mask, csv_file, dem)
            self._detected_points = self._klt.detected_points
        elif not csv_file.exists():
            # Run matcher if resuming but CSV doesn't exist
            logger.warning("Cannot resume, CSV file missing, create it : %s", str(csv_file))
            points = self._compute_matches(monitored_image, reference_image, mask, csv_file, dem)
            self._detected_points = self._klt.detected_points
        else:
            # Load from CSV if resuming and CSV exists
            logger.info("Load CSV : %s", str(csv_file))
            points = pd.read_csv(csv_file, sep=";", index_col=False)
            if dem is not None and "alt" not in points.columns:
                logger.info("Add DEM elevation to CSV : %s", str(csv_file))
                self._add_dem_altitude(points, dem)
                points.to_csv(csv_file, sep=";", index=False)

        return points

    def _compute_matches(
        self,
        monitored_image: GdalRasterImage,
        reference_image: GdalRasterImage,
        mask: Optional[GdalRasterImage],
        csv_file: Path,
        dem: Optional[GdalRasterImage] = None,
    ) -> pd.DataFrame:
        """Compute matches using KLT tracker.

        Args:
            monitored_image: Monitored image
            reference_image: Reference image
            mask: Optional mask image
            csv_file: Path to save CSV results
            dem: Optional DEM, used to add an "alt" column to the CSV

        Returns:
            DataFrame containing match points
        """
        dataframe_gen = self._klt.match(monitored_image, reference_image, mask)
        return self._handle_klt_results(
            dataframe_gen, csv_file, monitored_image, reference_image, dem
        )

    def _handle_klt_results(
        self,
        results: pd.DataFrame,
        csv_file: Path,
        monitored_image: GdalRasterImage,
        reference_image: GdalRasterImage,
        dem: Optional[GdalRasterImage] = None,
    ) -> pd.DataFrame:
        """Process KLT results by:
        - computing radial error
        - computing angle error
        - computing zncc for relevant KP
        - adding DEM elevation if a DEM is provided
        - save to CSV.

        Args:
            results: Generator producing DataFrames with KLT results
            csv_file: Path to save CSV results
            monitored_image: Monitored image
            reference_image: Reference image
            dem: Optional DEM, used to add an "alt" column

        Returns:
            Combined DataFrame with all results
        """
        all_frame = pd.DataFrame()
        for dataframe in results:
            dataframe["radial error"] = np.sqrt(dataframe["dx"] ** 2 + dataframe["dy"] ** 2)
            dataframe["angle"] = np.degrees(np.arctan2(dataframe["dy"], dataframe["dx"]))

            # compute and add zncc_score
            if not self._large_shift_applied:

                threshold = (
                    self._processing_configuration.accuracy_analysis_configuration.confidence_threshold
                )

                logger.warning("Compute ZNCC for KP with KLT score > %.2f", threshold)

                zncc_candidates = dataframe[dataframe["score"] >= threshold]

                # ZNCC, Studholme's and normalized mutual information of the
                # candidates' patches, in one pass; NaN for the other points
                logger.info("Compute patch scores for %s points", len(zncc_candidates))
                scores = compute_patch_scores(zncc_candidates, monitored_image, reference_image)
                for column in scores.columns:
                    dataframe[column] = np.nan
                    dataframe.loc[zncc_candidates.index, column] = scores[column]

            else:
                logger.warning("Large shift applied, skip ZNCC")

            if dem is not None:
                self._add_dem_altitude(dataframe, dem)

            if not csv_file.exists():
                logger.info("Write to csv %s", str(csv_file))
                dataframe.to_csv(csv_file, sep=";", index=False)
            else:
                logger.info("Append to csv %s", str(csv_file))
                dataframe.to_csv(csv_file, mode="a", sep=";", index=False, header=False)

            all_frame = pd.concat([all_frame, dataframe])

        return all_frame

    @staticmethod
    def _add_dem_altitude(points: pd.DataFrame, dem: GdalRasterImage) -> None:
        """Add an "alt" column with the DEM elevation at each key point (reference x0, y0)."""
        x_index = points["x0"].to_numpy().astype(int)
        y_index = points["y0"].to_numpy().astype(int)
        points["alt"] = dem.array[y_index, x_index]

    def _generate_overview_plot(self, match_result: MatchResult, output_dir: Path) -> Path:
        """Generate overview plot.

        Args:
            match_result: Match result
            output_dir: Output directory

        Returns:
            Path to the generated plot
        """
        overview_plot = OverviewPlot(
            self._processing_configuration.overview_plot_configuration,
            match_result.monitored_image,
            match_result.reference_image,
            match_result.points,
            self._runtime_configuration.title_prefix,
            mask=match_result.mask,
            no_values=self._runtime_configuration.no_values,
        )
        overview_path = output_dir / "01_overview.png"
        overview_plot.plot(overview_path)
        return overview_path

    def _generate_mosaic(self, match_result: MatchResult, output_dir: Path, equalized=None) -> Path:
        """Generate the checkerboard mosaic of the monitored and reference images.

        Args:
            match_result: Match result
            output_dir: Output directory
            equalized: equalized_pair() of the images, if already computed

        Returns:
            Path to the generated image
        """
        return generate_mosaic(
            match_result.monitored_image,
            match_result.reference_image,
            output_dir / "05_mosaic",
            self._runtime_configuration.mosaic_tile_size,
            mask=match_result.mask,
            no_values=self._runtime_configuration.no_values,
            equalized=equalized,
        )

    def _generate_overlay(
        self, match_result: MatchResult, output_dir: Path, equalized=None
    ) -> Path:
        """Generate the color overlay of the monitored and reference images.

        Args:
            match_result: Match result
            output_dir: Output directory
            equalized: equalized_pair() of the images, if already computed

        Returns:
            Path to the generated image
        """
        return generate_overlay(
            match_result.monitored_image,
            match_result.reference_image,
            output_dir / "06_overlay",
            mask=match_result.mask,
            no_values=self._runtime_configuration.no_values,
            equalized=equalized,
        )

    def _generate_dx_plot(self, match_result: MatchResult, output_dir: Path) -> Path:
        """Generate dx shift plot.

        Args:
            match_result: Match result
            output_dir: Output directory

        Returns:
            Path to the generated plot
        """
        dx_plot = MeanShiftByRowColGroupPlot(
            self._processing_configuration.shift_plot_configuration,
            match_result.monitored_image,
            match_result.reference_image,
            match_result.points,
            "dx",
            self._runtime_configuration.title_prefix,
        )
        dx_path = output_dir / "02_dx.png"
        dx_plot.plot(dx_path)
        return dx_path

    def _generate_dy_plot(self, match_result: MatchResult, output_dir: Path) -> Path:
        """Generate dy shift plot.

        Args:
            match_result: Match result
            output_dir: Output directory

        Returns:
            Path to the generated plot
        """
        dy_plot = MeanShiftByRowColGroupPlot(
            self._processing_configuration.shift_plot_configuration,
            match_result.monitored_image,
            match_result.reference_image,
            match_result.points,
            "dy",
            self._runtime_configuration.title_prefix,
        )
        dy_path = output_dir / "03_dy.png"
        dy_plot.plot(dy_path)
        return dy_path

    def _generate_ce_plot(
        self,
        match_result: MatchResult,
        accuracy_analysis: AccuracyAnalysis,
        output_dir: Path,
    ) -> Path:
        """Generate circular error plot.

        Args:
            match_result: Match result
            accuracy_analysis: Accuracy analysis
            output_dir: Output directory

        Returns:
            Path to the generated plot
        """
        ce_path = output_dir / "04_ce.png"

        monitored_image_resolution = get_image_resolution(
            match_result.monitored_image,
            match_result.reference_image,
            self._runtime_configuration.pixel_size,
        )

        ce_plot = CircularErrorPlot(
            self._processing_configuration.ce_plot_configuration,
            match_result.monitored_image,
            match_result.reference_image,
            accuracy_analysis.statistics,
            monitored_image_resolution,
            self._runtime_configuration.title_prefix,
        )
        ce_plot.plot(ce_path)
        return ce_path

    def _generate_coverage_plot(self, match_result: MatchResult, output_dir: Path) -> Path:
        """Generate the key point density/quality coverage plot (debug mode only).

        Args:
            match_result: Match result
            output_dir: Output directory

        Returns:
            Path to the generated plot
        """
        counts = compute_density_grid(
            match_result.points,
            match_result.monitored_image.x_size,
            match_result.monitored_image.y_size,
            self._processing_configuration.coverage_plot_configuration.grid_size,
        )
        stats = coverage_statistics(counts)
        logger.info(
            "KP coverage: %s points, %s/%s empty cells (%.1f%%), coefficient of variation %.2f "
            "(lower = more uniform)",
            stats["total_points"],
            stats["empty_cells"],
            stats["total_cells"],
            100 * stats["empty_cell_ratio"],
            stats["coefficient_of_variation"],
        )

        coverage_plot = CoveragePlot(
            self._processing_configuration.coverage_plot_configuration,
            match_result.monitored_image,
            match_result.points,
            self._runtime_configuration.title_prefix,
        )
        coverage_path = output_dir / "05_coverage.png"
        coverage_plot.plot(coverage_path)
        return coverage_path

    def _generate_dem_plots(
        self, match_result: MatchResult, output_dir: Path, dem_file_path: Optional[Path]
    ) -> list[str]:
        """Generate DEM-based plots if DEM is available.

        Args:
            match_result: Match result
            output_dir: Output directory
            dem_file_path: Optional path to DEM file

        Returns:
            List of paths to generated DEM plots
        """
        dem_paths = []

        # Try to load DEM
        dem = self._load_dem(match_result.reference_image, dem_file_path)
        if not dem:
            if dem_file_path:
                logger.warning("DEM file provided but not compatible with reference image")
            else:
                logger.info("No DEM file provided, will not plot deviation regarding DEM")
            return dem_paths

        # Extract DEM values for each point, unless already done during matching
        points = match_result.points.copy()
        if "alt" not in points.columns:
            self._add_dem_altitude(points, dem)

        # Configure plot parameters
        conf = self._processing_configuration.dem_plot_configuration

        # Compute min and max for consistent axes
        maxi = math.ceil(max(points["dx"].max(), points["dy"].max(), points["radial error"].max()))
        mini = math.floor(min(points["dx"].min(), points["dy"].min(), points["radial error"].min()))

        # Generate plots for each dimension
        for dimension in ["dx", "dy", "radial error"]:
            report = MeanShiftByAltitudeGroupPlot(
                conf,
                match_result.monitored_image,
                match_result.reference_image,
                dem,
                points,
                dimension,
                self._runtime_configuration.title_prefix,
                self._runtime_configuration.dem_description,
                mini,
                maxi,
            )
            poster_path = output_dir / f"dem_{dimension.replace(' ', '_')}.png"
            report.plot(poster_path)
            dem_paths.append(str(poster_path))

        points = None

        return dem_paths
