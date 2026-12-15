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

"""
Represents the configuration of the application.

Contains inputs, outputs and processings parameters.
"""

from __future__ import annotations

import json
import logging
import numbers
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

from karios.core.errors import ConfigurationError

LOGGER = logging.getLogger(__name__)


def _replace_v3_key(section: dict[str, Any], old: str, new: str, value: Any) -> None:
    """Set `new` from the KARIOS 3.0.0 key `old`, unless `new` is already set."""
    if new in section:
        LOGGER.warning("Configuration key %s is deprecated and ignored: %s is set", old, new)
        return
    LOGGER.warning("Configuration key %s is deprecated, use %s", old, new)
    section[new] = value


def _migrate_v3_overview_keys(section: dict[str, Any]) -> dict[str, Any]:
    """Map the KARIOS 3.0.0 overview plot keys to their replacements.

    `shift_axes_min_limit` only applied without `shift_auto_axes_limit`;
    `theta_min_limit` / `theta_max_limit` are `theta_vmin` / `theta_vmax`.
    """
    section = dict(section)
    if "shift_axes_min_limit" in section:
        value = section.pop("shift_axes_min_limit")
        if not section.get("shift_auto_axes_limit", False):
            _replace_v3_key(section, "shift_axes_min_limit", "shift_vmin", value)
        else:
            LOGGER.warning("Configuration key shift_axes_min_limit is deprecated, use shift_vmin")
    for old, new in (("theta_min_limit", "theta_vmin"), ("theta_max_limit", "theta_vmax")):
        if old in section:
            _replace_v3_key(section, old, new, section.pop(old))
    return section


def _migrate_v3_ce_keys(section: dict[str, Any]) -> dict[str, Any]:
    """Map the KARIOS 3.0.0 CE plot keys to `ce_scatter_limit`.

    `ce_axes_limit` (default 5.0) only applied with `ce_auto_limit` false.
    """
    section = dict(section)
    if "ce_auto_limit" not in section and "ce_axes_limit" not in section:
        return section
    auto = section.pop("ce_auto_limit", True)
    limit = section.pop("ce_axes_limit", 5.0)
    if auto:
        LOGGER.warning(
            "Configuration keys ce_auto_limit / ce_axes_limit are deprecated, "
            "use ce_scatter_limit (null computes the limit from the data)"
        )
    else:
        _replace_v3_key(section, "ce_auto_limit / ce_axes_limit", "ce_scatter_limit", limit)
    return section


def _check_limits(
    min_name: str, min_value: Optional[float], max_name: str, max_value: Optional[float]
) -> None:
    """Reject a display range whose minimum is not strictly below its maximum.

    Raises:
        ConfigurationError: both bounds are set and min >= max
    """
    if min_value is not None and max_value is not None and min_value >= max_value:
        raise ConfigurationError(
            f"{min_name} ({min_value}) must be lower than {max_name} ({max_value})"
        )


@dataclass
class KLTConfiguration:
    # disable lint for name in order to keep compatible with existing config
    # pylint: disable=invalid-name, too-many-instance-attributes
    """KLT config object"""
    minDistance: int
    blocksize: int
    maxCorners: int
    matching_winsize: int
    qualityLevel: float
    xStart: int
    tile_size: int
    laplacian_kernel_size: Union[int, Dict[str, int], Literal["auto"]]
    outliers_filtering: bool
    laplacian_invert_polarity: Union[bool, Literal["auto"]] = False
    maxLevel: int = 1
    """Pyramid depth for `cv2.calcOpticalFlowPyrLK`. Deeper pyramids capture
    larger shifts but erode matching inward from the image edges, because the
    tracking window covers 2**maxLevel times more of the scene at the coarsest
    level. Raise it only when the pair is measurably misregistered; for an
    already-aligned pair a deeper pyramid only costs edge coverage. Prefer
    `--enable-coarse-to-fine`, which gets the capture range without the erosion."""
    tile_workers: int = 1
    """Tiles matched at the same time, each in its own thread. Memory grows with
    it: about one tile's worth of working memory per worker. Results and their
    order do not depend on it."""

    def __post_init__(self):
        if isinstance(self.tile_workers, bool) or not isinstance(self.tile_workers, int):
            raise ConfigurationError(
                f"klt_matching.tile_workers must be an integer, got {self.tile_workers!r}"
            )
        if self.tile_workers < 1:
            raise ConfigurationError(
                f"klt_matching.tile_workers must be at least 1, got {self.tile_workers}"
            )


@dataclass
class OverviewPlotConfiguration:
    """Overview Plot module configuration class"""

    fig_size: int
    shift_colormap: str
    shift_auto_axes_limit: bool
    shift_axes_limit: float
    theta_colormap: str
    shift_vmin: Optional[float] = None
    """Radial error colorbar minimum. None: 0."""
    shift_vmax: Optional[float] = None
    """Radial error colorbar maximum. None: `shift_axes_limit`, or computed
    when `shift_auto_axes_limit` is true."""
    theta_vmin: float = -180.0
    """Angle error colorbar minimum, in degrees."""
    theta_vmax: float = 180.0
    """Angle error colorbar maximum, in degrees."""

    def __post_init__(self):
        _check_limits(
            "overview.shift_vmin",
            self.shift_vmin,
            "overview.shift_vmax",
            self.shift_vmax,
        )
        _check_limits(
            "overview.theta_vmin",
            self.theta_vmin,
            "overview.theta_vmax",
            self.theta_vmax,
        )


@dataclass
class ShiftPlotConfiguration:
    """Shift by Row Col Plot module configuration class"""

    fig_size: int
    scatter_colormap: str
    scatter_auto_limit: bool
    scatter_min_limit: float
    scatter_max_limit: float
    histo_mean_bin_size: int


@dataclass
class DemPlotConfiguration:
    """Shift by DEM Plot module configuration class"""

    fig_size: int
    show_fliers: bool
    histo_mean_bin_size: int


@dataclass
class CEPlotConfiguration:
    """CE Plot module configuration class"""

    fig_size: int
    ce_scatter_colormap: str
    ce_scatter_limit: Optional[float] = None
    """Circular error scatter X and Y axes limit, in plot unit (meter, or
    pixel without resolution): both axes span [-limit, limit] so that the plot
    stays centered. None: limit computed from the data."""

    def __post_init__(self):
        if self.ce_scatter_limit is not None and self.ce_scatter_limit <= 0:
            raise ConfigurationError(
                f"ce.ce_scatter_limit ({self.ce_scatter_limit}) must be positive"
            )


@dataclass
class CoveragePlotConfiguration:
    """Coverage Plot module configuration class"""

    fig_size: int = 12
    grid_size: int = 20
    quality_colormap: str = "RdYlGn"
    zncc_threshold: float = 0.8


# Circular error levels reported by default, in percent
DEFAULT_CE_LEVELS = (90.0, 95.0)


def check_ce_levels(levels: Any) -> list[float]:
    """Check circular error levels and return them as floats, sorted, without duplicates.

    Args:
        levels: sequence of levels in percent, each strictly between 0 and 100

    Raises:
        ConfigurationError: not a non-empty list of numbers strictly between 0 and 100
    """
    if isinstance(levels, (str, bytes)) or not hasattr(levels, "__iter__"):
        raise ConfigurationError(
            f"accuracy_analysis.ce_levels ({levels!r}) must be a list of percentages"
        )
    checked = set()
    for level in levels:
        # bool is an int: true is no percentage
        if isinstance(level, bool) or not isinstance(level, numbers.Real):
            raise ConfigurationError(f"accuracy_analysis.ce_levels: {level!r} is not a number")
        if not 0.0 < level < 100.0:  # also rejects NaN
            raise ConfigurationError(
                f"accuracy_analysis.ce_levels: {level} must be between 0 and 100, both excluded"
            )
        checked.add(float(level))
    if not checked:
        raise ConfigurationError("accuracy_analysis.ce_levels must hold at least one level")
    return sorted(checked)


@dataclass
class AccuracyAnalysisConfiguration:
    """Accuracy analysis module configuration class"""

    confidence_threshold: float
    zncc_threshold: Optional[float] = None
    """Minimum ZNCC of a key point's patches for its displacement to enter the
    statistics, on top of confidence_threshold. None: no ZNCC selection."""

    ce_levels: list[float] = field(default_factory=lambda: list(DEFAULT_CE_LEVELS))
    """Circular error levels, in percent, computed and reported (CE90, CE95, CE99.7...)."""

    def __post_init__(self):
        if self.zncc_threshold is not None and not -1.0 <= self.zncc_threshold <= 1.0:
            raise ConfigurationError(
                f"accuracy_analysis.zncc_threshold ({self.zncc_threshold}) must be "
                "between -1 and 1"
            )
        self.ce_levels = check_ce_levels(self.ce_levels)


@dataclass
class ShiftConfiguration:
    """Large shift image preprocessing configuration"""

    bias_correction_min_threshold: int


@dataclass
class ImageDownsamplingConfiguration:
    """Image downsampling configuration.

    When `ratio` > 1, monitored, reference and mask rasters are reduced by
    integer block_reduce(np.mean) before matching. ratio=1 disables it.
    """

    ratio: int = 1
    reduce_reference: bool = True
    """When the reference is not on the monitored grid but finer by an integer
    factor on the same CRS (e.g. Sentinel-2 10 m against a 30 m monitored image),
    block-reduce it onto the monitored grid, as sen2like does, instead of
    rejecting the pair. Applied before `ratio`. On by default; false, or the
    --no-reference-reduction CLI option, rejects such a pair instead."""


class ProcessingConfiguration:
    """Application configuration."""

    def __init__(self):
        """Initialize Configuration class."""
        self.klt_configuration: Optional[KLTConfiguration] = None
        self.shift_image_processing_configuration: Optional[ShiftConfiguration] = None
        self.accuracy_analysis_configuration: Optional[AccuracyAnalysisConfiguration] = None
        self.image_downsampling_configuration: Optional[ImageDownsamplingConfiguration] = None
        self.overview_plot_configuration: Optional[OverviewPlotConfiguration] = None
        self.shift_plot_configuration: Optional[ShiftPlotConfiguration] = None
        self.dem_plot_configuration: Optional[DemPlotConfiguration] = None
        self.ce_plot_configuration: Optional[CEPlotConfiguration] = None
        self.coverage_plot_configuration: Optional[CoveragePlotConfiguration] = None

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "ProcessingConfiguration":
        """Create configuration from a dictionary.

        Args:
            config_dict: Dictionary containing configuration

        Returns:
            ProcessingConfiguration: Configured instance
        """
        instance = cls()
        instance._load_configuration(config_dict)
        return instance

    @classmethod
    def from_file(cls, filepath: Union[str, Path]) -> "ProcessingConfiguration":
        """Load configuration from a file.

        Args:
            filepath: Path to configuration file

        Returns:
            ProcessingConfiguration: Configured instance
        """
        filepath_str = str(filepath)
        if not os.path.exists(filepath_str):
            LOGGER.error("%s does not exist.", filepath_str)
            raise ConfigurationError(f"{filepath_str} does not exist.")

        try:
            with open(filepath_str, encoding="utf-8") as json_file:
                config_dict = json.load(json_file)
        except json.JSONDecodeError as error:
            raise ConfigurationError(
                f"{filepath_str} is not a valid configuration file: {error}"
            ) from error

        return cls.from_dict(config_dict)

    def _load_configuration(self, config_dict: dict[str, Any]) -> None:
        """Load configuration from dictionary.

        Args:
            config_dict: Dictionary containing configuration
        """
        self.klt_configuration = KLTConfiguration(
            **config_dict["processing_configuration"]["klt_matching"]
        )
        self.shift_image_processing_configuration = ShiftConfiguration(
            **config_dict["processing_configuration"]["shift_image_processing"]
        )
        self.accuracy_analysis_configuration = AccuracyAnalysisConfiguration(
            **config_dict["processing_configuration"]["accuracy_analysis"]
        )
        downsampling_dict = config_dict["processing_configuration"].get("image_downsampling", {})
        self.image_downsampling_configuration = ImageDownsamplingConfiguration(**downsampling_dict)
        self.overview_plot_configuration = OverviewPlotConfiguration(
            **_migrate_v3_overview_keys(config_dict["plot_configuration"]["overview"])
        )
        self.shift_plot_configuration = ShiftPlotConfiguration(
            **config_dict["plot_configuration"]["shift"]
        )
        self.dem_plot_configuration = DemPlotConfiguration(
            **config_dict["plot_configuration"]["dem"]
        )
        self.ce_plot_configuration = CEPlotConfiguration(
            **_migrate_v3_ce_keys(config_dict["plot_configuration"]["ce"])
        )
        # Optional: absent from older configuration files, defaults apply.
        self.coverage_plot_configuration = CoveragePlotConfiguration(
            **config_dict["plot_configuration"].get("coverage", {})
        )

    def _load_configuration_file(self, filepath: str) -> dict[str, Any]:
        """Check that the provided configuration file exists and is valid.
        And load configuration (json)

        Args:
            filepath: The path of the configuration file.

        Returns:
            dict[str, Any]: Loaded configuration dictionary

        Raises:
            ConfigurationError: If file doesn't exist or contains invalid JSON
        """
        if os.path.exists(filepath):
            LOGGER.info("** Checking %s", filepath)
            try:
                with open(filepath, encoding="utf-8") as json_file:
                    file_content = json.load(json_file)
            except json.JSONDecodeError as error:
                raise ConfigurationError(
                    f"{filepath} is not a valid configuration file: {error}"
                ) from error
        else:
            LOGGER.error("%s does not exist.", filepath)
            raise ConfigurationError(f"{filepath} does not exist.")

        return file_content
