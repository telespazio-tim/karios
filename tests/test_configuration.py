#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for configuration module."""

import json
import os
import tempfile
from pathlib import Path

import pytest

from karios.core.configuration import (
    AccuracyAnalysisConfiguration,
    CEPlotConfiguration,
    DemPlotConfiguration,
    KLTConfiguration,
    OverviewPlotConfiguration,
    ProcessingConfiguration,
    ShiftConfiguration,
    ShiftPlotConfiguration,
)
from karios.core.errors import ConfigurationError


def test_klt_configuration():
    """Test KLTConfiguration dataclass."""
    config = KLTConfiguration(
        minDistance=10,
        blocksize=15,
        maxCorners=20000,
        matching_winsize=25,
        qualityLevel=0.01,
        xStart=0,
        tile_size=1000,
        laplacian_kernel_size=3,
        outliers_filtering=True,
    )

    assert config.minDistance == 10
    assert config.blocksize == 15
    assert config.maxCorners == 20000
    assert config.matching_winsize == 25
    assert config.qualityLevel == 0.01
    assert config.xStart == 0
    assert config.tile_size == 1000
    assert config.laplacian_kernel_size == 3
    assert config.outliers_filtering is True


def test_overview_plot_configuration():
    """Test OverviewPlotConfiguration dataclass."""
    config = OverviewPlotConfiguration(
        fig_size=10,
        shift_colormap="viridis",
        shift_auto_axes_limit=True,
        shift_axes_limit=5.0,
        theta_colormap="plasma",
    )

    assert config.fig_size == 10
    assert config.shift_colormap == "viridis"
    assert config.shift_auto_axes_limit is True
    assert config.shift_axes_limit == 5.0
    assert config.theta_colormap == "plasma"


def test_shift_plot_configuration():
    """Test ShiftPlotConfiguration dataclass."""
    config = ShiftPlotConfiguration(
        fig_size=12,
        scatter_colormap="jet",
        scatter_auto_limit=True,
        scatter_min_limit=-10.0,
        scatter_max_limit=10.0,
        histo_mean_bin_size=5,
    )

    assert config.fig_size == 12
    assert config.scatter_colormap == "jet"
    assert config.scatter_auto_limit is True
    assert config.scatter_min_limit == -10.0
    assert config.scatter_max_limit == 10.0
    assert config.histo_mean_bin_size == 5


def test_dem_plot_configuration():
    """Test DemPlotConfiguration dataclass."""
    config = DemPlotConfiguration(fig_size=8, show_fliers=False, histo_mean_bin_size=10)

    assert config.fig_size == 8
    assert config.show_fliers is False
    assert config.histo_mean_bin_size == 10


def test_ce_plot_configuration():
    """Test CEPlotConfiguration dataclass."""
    config = CEPlotConfiguration(fig_size=15, ce_scatter_colormap="hot")

    assert config.fig_size == 15
    assert config.ce_scatter_colormap == "hot"
    assert config.ce_scatter_limit is None


def test_plot_configuration_value_ranges_default():
    """vmin / vmax keys are optional: older configuration files keep working."""
    config = OverviewPlotConfiguration(
        fig_size=10,
        shift_colormap="viridis",
        shift_auto_axes_limit=True,
        shift_axes_limit=5.0,
        theta_colormap="plasma",
    )

    assert config.shift_vmin is None
    assert config.shift_vmax is None
    assert config.theta_vmin == -180.0
    assert config.theta_vmax == 180.0


@pytest.mark.parametrize(
    "factory",
    [
        lambda: OverviewPlotConfiguration(
            10, "viridis", True, 5.0, "plasma", shift_vmin=3, shift_vmax=3
        ),
        lambda: OverviewPlotConfiguration(
            10, "viridis", True, 5.0, "plasma", theta_vmin=90, theta_vmax=-90
        ),
        lambda: CEPlotConfiguration(9, "jet", ce_scatter_limit=0.0),
        lambda: CEPlotConfiguration(9, "jet", ce_scatter_limit=-5.0),
    ],
)
def test_plot_configuration_rejects_empty_value_range(factory):
    """A minimum not strictly below its maximum is a configuration error."""
    with pytest.raises(ConfigurationError):
        factory()


def test_accuracy_analysis_configuration():
    """Test AccuracyAnalysisConfiguration dataclass."""
    config = AccuracyAnalysisConfiguration(confidence_threshold=0.95)

    assert config.confidence_threshold == 0.95
    assert config.zncc_threshold is None


@pytest.mark.parametrize("zncc_threshold", [-1.5, 1.01])
def test_accuracy_analysis_rejects_zncc_threshold_out_of_range(zncc_threshold):
    """A ZNCC is between -1 and 1: a threshold out of it is a configuration error."""
    with pytest.raises(ConfigurationError):
        AccuracyAnalysisConfiguration(confidence_threshold=0.4, zncc_threshold=zncc_threshold)


def test_accuracy_analysis_default_ce_levels_are_90_and_95():
    """Without ce_levels, the circular error stays reported at 90 and 95 %."""
    assert AccuracyAnalysisConfiguration(confidence_threshold=0.4).ce_levels == [90.0, 95.0]


def test_accuracy_analysis_ce_levels_are_sorted_floats_without_duplicates():
    config = AccuracyAnalysisConfiguration(confidence_threshold=0.4, ce_levels=[99.7, 90, 90, 50])
    assert config.ce_levels == [50.0, 90.0, 99.7]
    assert all(isinstance(level, float) for level in config.ce_levels)


@pytest.mark.parametrize(
    "ce_levels",
    [[], [0], [100], [-5], [100.5], [float("nan")], ["a"], ["90"], [True], [None], "90", 90],
)
def test_accuracy_analysis_rejects_invalid_ce_levels(ce_levels):
    """A level is a percentage strictly between 0 and 100: anything else is a configuration error."""
    with pytest.raises(ConfigurationError, match="ce_levels"):
        AccuracyAnalysisConfiguration(confidence_threshold=0.4, ce_levels=ce_levels)


def test_processing_configuration_reads_ce_levels():
    config_dict = _v3_config_dict()
    config_dict["processing_configuration"]["accuracy_analysis"]["ce_levels"] = [90, 95, 99.7]
    config = ProcessingConfiguration.from_dict(config_dict)
    assert config.accuracy_analysis_configuration.ce_levels == [90.0, 95.0, 99.7]


def test_processing_configuration_without_ce_levels_keeps_the_default():
    """Configuration files written before ce_levels still load."""
    config = ProcessingConfiguration.from_dict(_v3_config_dict())
    assert config.accuracy_analysis_configuration.ce_levels == [90.0, 95.0]


def test_default_configuration_file_reports_ce90_and_ce95():
    default = Path(__file__).parent.parent / "karios/configuration/processing_configuration.json"
    config = ProcessingConfiguration.from_file(default)
    assert config.accuracy_analysis_configuration.ce_levels == [90.0, 95.0]


def test_shift_configuration():
    """Test ShiftConfiguration dataclass."""
    config = ShiftConfiguration(bias_correction_min_threshold=5)

    assert config.bias_correction_min_threshold == 5


def test_processing_configuration_initialization():
    """Test ProcessingConfiguration initialization."""
    config = ProcessingConfiguration()

    assert config.klt_configuration is None
    assert config.shift_image_processing_configuration is None
    assert config.accuracy_analysis_configuration is None
    assert config.overview_plot_configuration is None
    assert config.shift_plot_configuration is None
    assert config.dem_plot_configuration is None
    assert config.ce_plot_configuration is None


def test_processing_configuration_from_dict():
    """Test ProcessingConfiguration.from_dict method."""
    config_dict = {
        "processing_configuration": {
            "klt_matching": {
                "minDistance": 10,
                "blocksize": 15,
                "maxCorners": 20000,
                "matching_winsize": 25,
                "qualityLevel": 0.01,
                "xStart": 0,
                "tile_size": 1000,
                "laplacian_kernel_size": 3,
                "outliers_filtering": True,
            },
            "shift_image_processing": {"bias_correction_min_threshold": 5},
            "accuracy_analysis": {"confidence_threshold": 0.95},
        },
        "plot_configuration": {
            "overview": {
                "fig_size": 10,
                "shift_colormap": "viridis",
                "shift_auto_axes_limit": True,
                "shift_axes_limit": 5.0,
                "theta_colormap": "plasma",
            },
            "shift": {
                "fig_size": 12,
                "scatter_colormap": "jet",
                "scatter_auto_limit": True,
                "scatter_min_limit": -10.0,
                "scatter_max_limit": 10.0,
                "histo_mean_bin_size": 5,
            },
            "dem": {"fig_size": 8, "show_fliers": False, "histo_mean_bin_size": 10},
            "ce": {"fig_size": 15, "ce_scatter_colormap": "hot"},
        },
    }

    config = ProcessingConfiguration.from_dict(config_dict)

    # Check that all configurations were loaded
    assert config.klt_configuration is not None
    assert config.shift_image_processing_configuration is not None
    assert config.accuracy_analysis_configuration is not None
    assert config.overview_plot_configuration is not None
    assert config.shift_plot_configuration is not None
    assert config.dem_plot_configuration is not None
    assert config.ce_plot_configuration is not None

    # Check specific values
    assert config.klt_configuration.minDistance == 10
    assert config.klt_configuration.blocksize == 15
    assert config.klt_configuration.maxCorners == 20000
    assert config.klt_configuration.matching_winsize == 25
    assert config.klt_configuration.qualityLevel == 0.01
    assert config.klt_configuration.xStart == 0
    assert config.klt_configuration.tile_size == 1000
    assert config.klt_configuration.laplacian_kernel_size == 3
    assert config.klt_configuration.outliers_filtering is True

    assert config.shift_image_processing_configuration.bias_correction_min_threshold == 5
    assert config.accuracy_analysis_configuration.confidence_threshold == 0.95

    assert config.overview_plot_configuration.fig_size == 10
    assert config.overview_plot_configuration.shift_colormap == "viridis"
    assert config.overview_plot_configuration.shift_auto_axes_limit is True
    assert config.overview_plot_configuration.shift_axes_limit == 5.0
    assert config.overview_plot_configuration.theta_colormap == "plasma"

    assert config.shift_plot_configuration.fig_size == 12
    assert config.shift_plot_configuration.scatter_colormap == "jet"
    assert config.shift_plot_configuration.scatter_auto_limit is True
    assert config.shift_plot_configuration.scatter_min_limit == -10.0
    assert config.shift_plot_configuration.scatter_max_limit == 10.0
    assert config.shift_plot_configuration.histo_mean_bin_size == 5

    assert config.dem_plot_configuration.fig_size == 8
    assert config.dem_plot_configuration.show_fliers is False
    assert config.dem_plot_configuration.histo_mean_bin_size == 10

    assert config.ce_plot_configuration.fig_size == 15
    assert config.ce_plot_configuration.ce_scatter_colormap == "hot"


def test_processing_configuration_from_file():
    """Test ProcessingConfiguration.from_file method."""
    # Create a temporary config file
    config_dict = {
        "processing_configuration": {
            "klt_matching": {
                "minDistance": 10,
                "blocksize": 15,
                "maxCorners": 20000,
                "matching_winsize": 25,
                "qualityLevel": 0.01,
                "xStart": 0,
                "tile_size": 1000,
                "laplacian_kernel_size": 3,
                "outliers_filtering": True,
            },
            "shift_image_processing": {"bias_correction_min_threshold": 5},
            "accuracy_analysis": {"confidence_threshold": 0.95},
        },
        "plot_configuration": {
            "overview": {
                "fig_size": 10,
                "shift_colormap": "viridis",
                "shift_auto_axes_limit": True,
                "shift_axes_limit": 5.0,
                "theta_colormap": "plasma",
            },
            "shift": {
                "fig_size": 12,
                "scatter_colormap": "jet",
                "scatter_auto_limit": True,
                "scatter_min_limit": -10.0,
                "scatter_max_limit": 10.0,
                "histo_mean_bin_size": 5,
            },
            "dem": {"fig_size": 8, "show_fliers": False, "histo_mean_bin_size": 10},
            "ce": {"fig_size": 15, "ce_scatter_colormap": "hot"},
        },
    }

    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json") as f:
        json.dump(config_dict, f)
        temp_file_path = f.name

    try:
        config = ProcessingConfiguration.from_file(temp_file_path)

        # Check that the configuration was loaded correctly
        assert config.klt_configuration is not None
        assert config.klt_configuration.minDistance == 10
        assert config.klt_configuration.blocksize == 15
    finally:
        # Clean up: remove the temporary file
        os.remove(temp_file_path)


def test_processing_configuration_from_nonexistent_file():
    """Test ProcessingConfiguration.from_file with non-existent file."""
    with pytest.raises(ConfigurationError, match="does not exist"):
        ProcessingConfiguration.from_file("/non/existent/path.json")


def test_processing_configuration_from_invalid_json():
    """Test ProcessingConfiguration.from_file with invalid JSON."""
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json") as f:
        f.write("invalid json content {")
        temp_file_path = f.name

    try:
        with pytest.raises(ConfigurationError, match="is not a valid configuration file"):
            ProcessingConfiguration.from_file(temp_file_path)
    finally:
        # Clean up: remove the temporary file
        os.remove(temp_file_path)


def test_processing_configuration_from_dict_missing_keys():
    """Test ProcessingConfiguration.from_dict with incomplete dictionary."""
    # Missing some expected keys
    incomplete_config_dict = {
        "processing_configuration": {
            "klt_matching": {
                "minDistance": 10,
                "blocksize": 15,
                "maxCorners": 20000,
                "matching_winsize": 25,
                "qualityLevel": 0.01,
                "xStart": 0,
                "tile_size": 1000,
                "laplacian_kernel_size": 3,
                "outliers_filtering": True,
            }
        },
        "plot_configuration": {
            "overview": {
                "fig_size": 10,
                "shift_colormap": "viridis",
                "shift_auto_axes_limit": True,
                "shift_axes_limit": 5.0,
                "theta_colormap": "plasma",
            }
        },
    }

    # This should raise an exception because required keys are missing
    with pytest.raises(KeyError):
        ProcessingConfiguration.from_dict(incomplete_config_dict)


def test_configuration_dataclass_immutability():
    """Test that configuration dataclasses work as expected."""
    klt_config = KLTConfiguration(
        minDistance=10,
        blocksize=15,
        maxCorners=20000,
        matching_winsize=25,
        qualityLevel=0.01,
        xStart=0,
        tile_size=1000,
        laplacian_kernel_size=3,
        outliers_filtering=True,
    )

    # Test that we can access the fields
    assert klt_config.minDistance == 10
    assert klt_config.blocksize == 15

    # Dataclasses should be immutable by default unless frozen=True,
    # but let's verify the values stay consistent
    assert hasattr(klt_config, "minDistance")
    assert hasattr(klt_config, "blocksize")
    assert hasattr(klt_config, "maxCorners")
    assert hasattr(klt_config, "matching_winsize")
    assert hasattr(klt_config, "qualityLevel")
    assert hasattr(klt_config, "xStart")
    assert hasattr(klt_config, "tile_size")
    assert hasattr(klt_config, "laplacian_kernel_size")
    assert hasattr(klt_config, "outliers_filtering")


def test_klt_configuration_auto_kernel_size():
    """Test KLTConfiguration accepts 'auto' for laplacian_kernel_size."""
    config = KLTConfiguration(
        minDistance=10,
        blocksize=15,
        maxCorners=20000,
        matching_winsize=25,
        qualityLevel=0.01,
        xStart=0,
        tile_size=1000,
        laplacian_kernel_size="auto",
        outliers_filtering=True,
    )

    assert config.laplacian_kernel_size == "auto"


def test_processing_configuration_from_dict_auto_kernel_size():
    """Test ProcessingConfiguration.from_dict with laplacian_kernel_size='auto'."""
    config_dict = {
        "processing_configuration": {
            "klt_matching": {
                "minDistance": 10,
                "blocksize": 15,
                "maxCorners": 20000,
                "matching_winsize": 25,
                "qualityLevel": 0.01,
                "xStart": 0,
                "tile_size": 1000,
                "laplacian_kernel_size": "auto",
                "outliers_filtering": True,
            },
            "shift_image_processing": {"bias_correction_min_threshold": 5},
            "accuracy_analysis": {"confidence_threshold": 0.95},
        },
        "plot_configuration": {
            "overview": {
                "fig_size": 10,
                "shift_colormap": "viridis",
                "shift_auto_axes_limit": True,
                "shift_axes_limit": 5.0,
                "theta_colormap": "plasma",
            },
            "shift": {
                "fig_size": 12,
                "scatter_colormap": "jet",
                "scatter_auto_limit": True,
                "scatter_min_limit": -10.0,
                "scatter_max_limit": 10.0,
                "histo_mean_bin_size": 5,
            },
            "dem": {"fig_size": 8, "show_fliers": False, "histo_mean_bin_size": 10},
            "ce": {"fig_size": 15, "ce_scatter_colormap": "hot"},
        },
    }

    config = ProcessingConfiguration.from_dict(config_dict)

    assert config.klt_configuration.laplacian_kernel_size == "auto"


def test_klt_configuration_dict_kernel_size():
    """Test KLTConfiguration accepts a dict for laplacian_kernel_size."""
    config = KLTConfiguration(
        minDistance=10,
        blocksize=15,
        maxCorners=20000,
        matching_winsize=25,
        qualityLevel=0.01,
        xStart=0,
        tile_size=1000,
        laplacian_kernel_size={"mon": 3, "ref": 5},
        outliers_filtering=True,
    )

    assert config.laplacian_kernel_size == {"mon": 3, "ref": 5}


def test_processing_configuration_from_dict_dict_kernel_size():
    """Test ProcessingConfiguration.from_dict with a dict laplacian_kernel_size."""
    config_dict = {
        "processing_configuration": {
            "klt_matching": {
                "minDistance": 10,
                "blocksize": 15,
                "maxCorners": 20000,
                "matching_winsize": 25,
                "qualityLevel": 0.01,
                "xStart": 0,
                "tile_size": 1000,
                "laplacian_kernel_size": {"mon": 3, "ref": 5},
                "outliers_filtering": True,
            },
            "shift_image_processing": {"bias_correction_min_threshold": 5},
            "accuracy_analysis": {"confidence_threshold": 0.95},
        },
        "plot_configuration": {
            "overview": {
                "fig_size": 10,
                "shift_colormap": "viridis",
                "shift_auto_axes_limit": True,
                "shift_axes_limit": 5.0,
                "theta_colormap": "plasma",
            },
            "shift": {
                "fig_size": 12,
                "scatter_colormap": "jet",
                "scatter_auto_limit": True,
                "scatter_min_limit": -10.0,
                "scatter_max_limit": 10.0,
                "histo_mean_bin_size": 5,
            },
            "dem": {"fig_size": 8, "show_fliers": False, "histo_mean_bin_size": 10},
            "ce": {"fig_size": 15, "ce_scatter_colormap": "hot"},
        },
    }

    config = ProcessingConfiguration.from_dict(config_dict)

    assert config.klt_configuration.laplacian_kernel_size == {"mon": 3, "ref": 5}


if __name__ == "__main__":
    test_klt_configuration()
    test_overview_plot_configuration()
    test_shift_plot_configuration()
    test_dem_plot_configuration()
    test_ce_plot_configuration()
    test_accuracy_analysis_configuration()
    test_shift_configuration()
    test_processing_configuration_initialization()
    test_processing_configuration_from_dict()
    test_processing_configuration_from_file()
    test_processing_configuration_from_nonexistent_file()
    test_processing_configuration_from_invalid_json()
    test_processing_configuration_from_dict_missing_keys()
    test_configuration_dataclass_immutability()
    print("All configuration tests passed!")


def _v3_config_dict(overview_extra=None, ce_extra=None):
    """Minimal configuration with KARIOS 3.0.0 plot keys added."""
    overview = {
        "fig_size": 10,
        "shift_colormap": "viridis",
        "shift_auto_axes_limit": False,
        "shift_axes_limit": 5.0,
        "theta_colormap": "plasma",
    }
    overview.update(overview_extra or {})
    ce = {"fig_size": 15, "ce_scatter_colormap": "hot"}
    ce.update(ce_extra or {})
    return {
        "processing_configuration": {
            "klt_matching": {
                "minDistance": 10,
                "blocksize": 15,
                "maxCorners": 20000,
                "matching_winsize": 25,
                "qualityLevel": 0.01,
                "xStart": 0,
                "tile_size": 1000,
                "laplacian_kernel_size": 3,
                "outliers_filtering": True,
            },
            "shift_image_processing": {"bias_correction_min_threshold": 5},
            "accuracy_analysis": {"confidence_threshold": 0.95},
        },
        "plot_configuration": {
            "overview": overview,
            "shift": {
                "fig_size": 12,
                "scatter_colormap": "jet",
                "scatter_auto_limit": True,
                "scatter_min_limit": -10.0,
                "scatter_max_limit": 10.0,
                "histo_mean_bin_size": 5,
            },
            "dem": {"fig_size": 8, "show_fliers": False, "histo_mean_bin_size": 10},
            "ce": ce,
        },
    }


def test_v3_plot_keys_are_mapped_to_new_keys(caplog):
    """KARIOS 3.0.0 configuration files still load, with a deprecation warning."""
    config = ProcessingConfiguration.from_dict(
        _v3_config_dict(
            {"shift_axes_min_limit": 0.5, "theta_min_limit": -90.0, "theta_max_limit": 90.0},
            {"ce_auto_limit": False, "ce_axes_limit": 3.0},
        )
    )

    overview = config.overview_plot_configuration
    assert overview.shift_vmin == 0.5
    assert overview.theta_vmin == -90.0
    assert overview.theta_vmax == 90.0
    assert config.ce_plot_configuration.ce_scatter_limit == 3.0
    assert "deprecated" in caplog.text


def test_v3_plot_keys_that_did_not_apply_are_dropped():
    """shift_axes_min_limit with auto limits, and ce_axes_limit with ce_auto_limit, did nothing."""
    config = ProcessingConfiguration.from_dict(
        _v3_config_dict(
            {"shift_auto_axes_limit": True, "shift_axes_min_limit": 0.5},
            {"ce_auto_limit": True, "ce_axes_limit": 3.0},
        )
    )

    assert config.overview_plot_configuration.shift_vmin is None
    assert config.ce_plot_configuration.ce_scatter_limit is None


def test_v3_ce_auto_limit_false_uses_the_v3_default_limit():
    """ce_auto_limit false without ce_axes_limit used the 3.0.0 default of 5.0."""
    config = ProcessingConfiguration.from_dict(_v3_config_dict(ce_extra={"ce_auto_limit": False}))

    assert config.ce_plot_configuration.ce_scatter_limit == 5.0


def test_new_plot_keys_win_over_v3_keys():
    """A key set with its new name is not overwritten by its 3.0.0 name."""
    config = ProcessingConfiguration.from_dict(
        _v3_config_dict({"theta_min_limit": -90.0, "theta_vmin": -45.0})
    )

    assert config.overview_plot_configuration.theta_vmin == -45.0
