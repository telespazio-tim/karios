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
"""Module to plot images, radial error and theta error"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas import DataFrame, Series

from karios.core.configuration import OverviewPlotConfiguration
from karios.core.image import GdalRasterImage
from karios.core.radiometry import percentile_from_counts, value_counts
from karios.report.commons import AbstractPlot

logger = logging.getLogger(__name__)

# Color of the pixels hidden from the image displays (mask, no-data, --no-value)
INVALID_PIXEL_COLOR = "magenta"

# Displayed images are reduced to this many times the size of their axes, in
# output pixels, before matplotlib resamples them: enough for its antialiasing
# to stay unchanged, without converting and resampling a full 10980 px tile.
DISPLAY_OVERSAMPLING = 2

# Pixel types cv2.resize reduces as they are; others are reduced as float32.
_CV2_RESIZE_DTYPES = (np.uint8, np.uint16, np.int16, np.float32)


def reduce_for_display(
    array: np.ndarray, invalid: np.ndarray | None, max_size: int
) -> np.ndarray | np.ma.MaskedArray:
    """Area-average an image down to at most `max_size` pixels per side, for display only.

    A displayed pixel is hidden when any full-resolution pixel of its block is
    invalid, so invalid areas never bleed into the valid pixels next to them.

    Args:
        array: 2D image data.
        invalid: pixels hidden from the display, or None.
        max_size: largest side of the result, in pixels.

    Returns:
        The image itself, masked where `invalid` is True, when it already fits;
        otherwise its reduction, masked the same way.
    """
    height, width = array.shape
    scale = max(height, width) / max_size
    if scale <= 1:
        return np.ma.masked_array(array, mask=invalid) if invalid is not None else array

    size = (max(1, round(width / scale)), max(1, round(height / scale)))
    data = array if array.dtype in _CV2_RESIZE_DTYPES else array.astype(np.float32)
    reduced = cv2.resize(data, size, interpolation=cv2.INTER_AREA)
    if invalid is None:
        return reduced
    # Exact "any" over each block, rows then columns, rather than an area
    # average of the mask: that average is rounded, and one invalid pixel in a
    # large block would round to zero
    rows = (np.arange(size[1]) * height) // size[1]
    cols = (np.arange(size[0]) * width) // size[0]
    hidden = np.logical_or.reduceat(np.logical_or.reduceat(invalid, rows, axis=0), cols, axis=1)
    return np.ma.masked_array(reduced, mask=hidden)


def build_invalid_mask(
    img: GdalRasterImage,
    mask: GdalRasterImage | None = None,
    no_values: list[float] | None = None,
) -> np.ndarray | None:
    """Combine the user-provided mask, the --no-value DN filter, and the
    image's GDAL no-data value into a boolean array marking pixels to hide.

    Args:
        img (GdalRasterImage): displayed image
        mask (GdalRasterImage|None): optional mask, pixels where mask == 0 are hidden
        no_values (list[float]|None): optional DN values to hide

    Returns:
        np.ndarray|None: None when there is nothing to hide so the caller can skip
            masked-array construction.
    """
    invalid = None
    if mask is not None:
        invalid = mask.array == 0
    if no_values:
        no_value_invalid = np.isin(img.array, no_values)
        invalid = no_value_invalid if invalid is None else (invalid | no_value_invalid)
    if img.no_data_value is not None:
        nd_invalid = img.array == img.no_data_value
        invalid = nd_invalid if invalid is None else (invalid | nd_invalid)
    return invalid if invalid is not None and invalid.any() else None


def display_range(img: GdalRasterImage, invalid: np.ndarray | None = None) -> tuple[float, float]:
    """Display contrast bounds of an image, for satellite imagery.

    Uses cumulative count cut (0.5%-99.5%) of the finite, non-zero pixels not
    marked True in `invalid`, falling back to the array min/max without any.

    Args:
        img (GdalRasterImage): displayed image
        invalid (np.ndarray|None): pixels excluded from the contrast computation

    Returns:
        tuple[float, float]: (v_min, v_max)
    """
    # 8 and 16-bit unsigned images: the same percentiles from their histogram,
    # with neither a sort nor a copy of the valid pixels
    counts = value_counts(img.array, invalid)
    if counts is not None:
        counts[0] = 0
        if counts.any():
            v_min = percentile_from_counts(counts, 0.5, img.array.dtype)
            v_max = percentile_from_counts(counts, 99.5, img.array.dtype)
        else:
            v_min = np.nanmin(img.array)
            v_max = np.nanmax(img.array)
    else:
        if invalid is not None:
            valid_pixels = img.array[np.isfinite(img.array) & (img.array != 0) & ~invalid]
        else:
            valid_pixels = img.array[np.isfinite(img.array) & (img.array != 0)]

        if len(valid_pixels) > 0:
            v_min = np.percentile(valid_pixels, 0.5)
            v_max = np.percentile(valid_pixels, 99.5)
        else:
            v_min = np.nanmin(img.array)
            v_max = np.nanmax(img.array)

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "%s : min %s / %s , max %s / %s",
            img.filepath,
            np.nanmin(img.array),
            v_min,
            np.nanmax(img.array),
            v_max,
        )
    return v_min, v_max


class OverviewPlot(AbstractPlot):
    # pylint: disable=too-few-public-methods
    """Overview plot class. It plots :
    - monitored image
    - reference image
    - monitored image radial error as "scatter" (one colored point by KP)
    - monitored image theta error as "scatter" (one colored point by KP)
    """

    def __init__(
        self,
        config: OverviewPlotConfiguration,
        mon_image: GdalRasterImage,
        ref_image: GdalRasterImage,
        points: DataFrame,
        prefix: str | None,
        mask: GdalRasterImage | None = None,
        no_values: list[float] | None = None,
    ):
        """Constructor

        Args:
            config (OverviewPlotConfiguration): plot config
            mon_image (GdalRasterImage): monitored image
            ref_image (GdalRasterImage): reference image
            points (DataFrame): KP data frame with series x0, y0, dx, dy
            prefix (str|None): figure title prefix
            mask (GdalRasterImage|None): optional mask applied to the monitored image
                when plotting. Pixels where mask == 0 are hidden.
            no_values (list[float]|None): optional list of DN values to hide in both
                monitored and reference image displays, matching the CLI --no-value filter.
        """
        super().__init__(prefix, config.fig_size)
        self._config = config
        self._mon_img = mon_image
        self._ref_img = ref_image
        self._points = points
        self._mask = mask
        self._no_values = no_values

    ####################################################
    # Abstract implementation
    #

    @property
    def _figure_title(self) -> str:
        return "Errors overview"

    def _prepare_figure(self, fig_size) -> Figure:
        # Calculate figure size
        fig_width = fig_size * 1.25
        fig_height = fig_size * 1.2

        return plt.figure(figsize=(fig_width, fig_height))

    def _plot(self):
        """Plot overview using manual positioning for precise control"""

        # Define precise positions [left, bottom, width, height] in figure coordinates

        # Header area
        header_pos = [0.05, 0.88, 0.9, 0.08]

        # First row: Monitored image and Radial error
        mon_img_pos = [0.05, 0.48, 0.4, 0.38]
        rad_err_pos = [0.5, 0.48, 0.5, 0.38]

        # Second row: Reference image and Theta error
        ref_img_pos = [0.05, 0.05, 0.4, 0.38]
        theta_err_pos = [0.5, 0.05, 0.5, 0.38]

        # Create plot axes first
        header_ax = self._figure.add_axes(header_pos)
        mon_img_ax = self._figure.add_axes(mon_img_pos)
        rad_err_ax = self._figure.add_axes(rad_err_pos)
        ref_img_ax = self._figure.add_axes(ref_img_pos)
        theta_err_ax = self._figure.add_axes(theta_err_pos)

        # Plot images and errors first
        self._setup_header(header_ax)
        mon_invalid = self._build_invalid_mask(self._mon_img, apply_user_mask=True)
        ref_invalid = self._build_invalid_mask(self._ref_img, apply_user_mask=False)
        self._plot_image(mon_img_ax, self._mon_img, "Monitored", invalid=mon_invalid)
        self._plot_image(ref_img_ax, self._ref_img, "Reference", invalid=ref_invalid)

        # Plot errors with colorbars
        self._plot_radial_error(rad_err_ax)
        self._plot_theta_error(theta_err_ax)

    ####################################################
    # Helper methods
    #

    def _setup_header(self, axes: Axes) -> None:
        """Setup the header with image names (reference under monitored)"""
        axes.axis("off")
        text = f"Monitored : {self._mon_img.file_name}\nReference : {self._ref_img.file_name}".expandtabs()
        axes.text(x=0, y=0.5, s=text, size="14", ha="left", va="center")

    def _build_invalid_mask(self, img: GdalRasterImage, apply_user_mask: bool) -> np.ndarray | None:
        return build_invalid_mask(img, self._mask if apply_user_mask else None, self._no_values)

    def _plot_image(
        self,
        axes: Axes,
        img: GdalRasterImage,
        title: str,
        invalid: np.ndarray | None = None,
    ) -> None:
        """Plot image with the adaptive contrast of `display_range`.

        Pixels marked True in `invalid` are hidden and excluded from the
        contrast computation.
        """
        axes.set_title(title)

        v_min, v_max = display_range(img, invalid)

        # Contrast above comes from every full-resolution pixel; only the
        # drawing works on the reduced image. `extent` keeps the axes in
        # full-resolution pixel coordinates.
        bbox = axes.get_window_extent()
        max_size = DISPLAY_OVERSAMPLING * int(np.ceil(max(bbox.width, bbox.height)))
        display_array = reduce_for_display(img.array, invalid, max_size)
        height, width = img.array.shape
        cmap = plt.get_cmap("gray").copy()
        cmap.set_bad(color=INVALID_PIXEL_COLOR)
        axes.imshow(
            display_array,
            cmap=cmap,
            vmin=v_min,
            vmax=v_max,
            extent=(-0.5, width - 0.5, height - 0.5, -0.5),
        )

    def _plot_radial_error(self, axes: Axes) -> None:
        """Plot radial error with dedicated colorbar"""
        dist = self._points["radial error"]
        logger.debug("Delta min %s / max %s", dist.min(), dist.max())

        lim_min, lim_max = self._radial_error_limits(dist)

        scatter = self._create_error_scatter(
            axes,
            dist,
            "Radial Error (px)",
            self._config.shift_colormap,
            vmin=lim_min,
            vmax=lim_max,
        )

        # Add colorbar
        self._figure.colorbar(scatter, aspect=35)

    def _radial_error_limits(self, dist: Series) -> tuple[float, float]:
        """Radial error colorbar bounds.

        `shift_vmin` / `shift_vmax` win when set. Otherwise the minimum is 0
        and the maximum is `mean + 3 * std` with `shift_auto_axes_limit`, else
        `shift_axes_limit`.
        """
        lim_min = 0.0 if self._config.shift_vmin is None else self._config.shift_vmin
        if self._config.shift_vmax is not None:
            lim_max = self._config.shift_vmax
        elif self._config.shift_auto_axes_limit:
            lim_max = dist.mean() + dist.std() * 3
        else:
            lim_max = self._config.shift_axes_limit

        if lim_max <= lim_min:
            # A perfect match (e.g. an image matched against itself) has zero
            # radial error everywhere, and an explicit shift_vmin can exceed
            # the computed maximum: keep the color scale strictly ascending.
            lim_max = lim_min + 1e-6
        return lim_min, lim_max

    def _plot_theta_error(self, axes: Axes) -> None:
        """Plot theta error with dedicated colorbar"""
        angles = self._points["angle"]

        scatter = self._create_error_scatter(
            axes,
            angles,
            "Angle error (deg), East direction CC",
            self._config.theta_colormap,
            vmin=self._config.theta_vmin,
            vmax=self._config.theta_vmax,
        )

        # Add colorbar
        self._figure.colorbar(scatter, aspect=35)

    def _create_error_scatter(
        self, axes: Axes, values: Series, title: str, colormap: str, **kwargs
    ) -> plt.cm.ScalarMappable:
        """Create scatter plot for error visualization"""
        axes.set_title(title)
        axes.set_xlim(0, self._mon_img.x_size)
        axes.set_ylim(self._mon_img.y_size, 0)
        axes.axis("scaled")

        scatter = axes.scatter(
            self._points["x0"],
            self._points["y0"],
            c=values,
            cmap=colormap,
            s=1,
            **kwargs,
        )

        axes.grid()

        return scatter
