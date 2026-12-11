#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the overview plot."""

from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib import pyplot as plt
from pandas import DataFrame

from karios.core.configuration import OverviewPlotConfiguration
from karios.core.image import GdalRasterImage
from karios.report.overview_plot import OverviewPlot, display_range, reduce_for_display


def _mock_image(size=64):
    img = Mock(spec=GdalRasterImage)
    img.array = np.ones((size, size), dtype=np.uint8) * 128
    img.file_name = "image.tif"
    img.filepath = "/fake/image.tif"
    img.no_data_value = None
    img.x_size = size
    img.y_size = size
    return img


def test_radial_error_plot_survives_a_perfect_match(tmp_path):
    """A perfect match (e.g. an image matched against itself) has zero
    radial error everywhere. With shift_auto_axes_limit, the color scale's
    vmin/vcenter/vmax would then all collapse to 0, which matplotlib's
    TwoSlopeNorm rejects as not strictly ascending - this must be guarded
    against rather than crash report generation."""
    config = OverviewPlotConfiguration(
        fig_size=6,
        shift_colormap="bone_r",
        shift_auto_axes_limit=True,
        shift_axes_limit=2.0,
        theta_colormap="twilight_shifted",
    )
    points = DataFrame(
        {
            "x0": [1, 2, 3],
            "y0": [1, 2, 3],
            "dx": [0.0, 0.0, 0.0],
            "dy": [0.0, 0.0, 0.0],
            "radial error": [0.0, 0.0, 0.0],
            "angle": [0.0, 0.0, 0.0],
        }
    )

    plot = OverviewPlot(config, _mock_image(), _mock_image(), points, prefix=None)
    output_file = tmp_path / "overview.png"
    plot.plot(output_file)

    assert output_file.exists()
    assert output_file.stat().st_size > 0


def _overview_config(**kwargs):
    return OverviewPlotConfiguration(
        fig_size=6,
        shift_colormap="bone_r",
        shift_auto_axes_limit=True,
        shift_axes_limit=2.0,
        theta_colormap="twilight_shifted",
        **kwargs,
    )


def _scatter_limits(config):
    points = DataFrame(
        {
            "x0": [1, 2, 3],
            "y0": [1, 2, 3],
            "radial error": [0.5, 1.0, 1.5],
            "angle": [-90.0, 0.0, 90.0],
        }
    )
    plot = OverviewPlot(config, _mock_image(), _mock_image(), points, prefix=None)
    plot._plot()  # pylint: disable=protected-access
    # axes: header, monitored, radial error, reference, theta error, then colorbars
    axes = plot._figure.axes  # pylint: disable=protected-access
    radial = axes[2].collections[0].get_clim()
    theta = axes[4].collections[0].get_clim()
    plt.close(plot._figure)  # pylint: disable=protected-access
    return radial, theta


def test_default_value_ranges():
    radial, theta = _scatter_limits(_overview_config())
    assert radial[0] == 0
    assert radial[1] == pytest.approx(1.0 + 3 * 0.5)  # mean + 3 std
    assert theta == (-180, 180)


def test_configured_value_ranges():
    radial, theta = _scatter_limits(
        _overview_config(shift_vmin=0.2, shift_vmax=3.0, theta_vmin=-45, theta_vmax=45)
    )
    assert radial == (0.2, 3.0)
    assert theta == (-45, 45)


def test_shift_vmin_above_computed_max_keeps_ascending_range():
    radial, _ = _scatter_limits(_overview_config(shift_vmin=10.0))
    assert radial[0] == 10.0
    assert radial[1] > radial[0]


def test_reduce_for_display_keeps_an_image_that_fits():
    array = np.arange(64, dtype=np.uint8).reshape(8, 8)
    invalid = array < 4

    assert reduce_for_display(array, None, 8) is array
    shown = reduce_for_display(array, invalid, 8)
    assert np.array_equal(shown.data, array)
    assert np.array_equal(shown.mask, invalid)


def test_reduce_for_display_area_averages_to_the_size_given():
    array = np.zeros((100, 60), dtype=np.uint8)
    array[:, 30:] = 200

    shown = reduce_for_display(array, None, 10)

    assert shown.shape == (10, 6)
    assert np.array_equal(shown[:, :3], np.zeros((10, 3)))
    assert np.array_equal(shown[:, 3:], np.full((10, 3), 200))


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float64])
def test_reduce_for_display_hides_a_block_with_one_invalid_pixel(dtype):
    """One invalid pixel among the 1000 x 1000 a displayed pixel covers still hides it."""
    array = np.full((2000, 2000), 7, dtype=dtype)
    invalid = np.zeros(array.shape, dtype=bool)
    invalid[1500, 400] = True

    shown = reduce_for_display(array, invalid, 2)

    assert np.array_equal(shown.mask, [[False, False], [True, False]])
    assert np.array_equal(shown.data, np.full((2, 2), 7))


def test_overview_draws_a_reduced_image_in_full_resolution_coordinates():
    """The image drawn is reduced, but the axes still span the full-resolution pixels."""
    points = DataFrame(
        {"x0": [1, 2], "y0": [1, 2], "radial error": [0.5, 1.0], "angle": [0.0, 90.0]}
    )
    plot = OverviewPlot(
        _overview_config(), _mock_image(4000), _mock_image(4000), points, prefix=None
    )
    plot._plot()  # pylint: disable=protected-access

    # axes: header, monitored, radial error, reference, theta error, then colorbars
    for axes in plot._figure.axes[1], plot._figure.axes[3]:  # pylint: disable=protected-access
        image = axes.images[0]
        assert max(image.get_array().shape) < 4000
        assert list(image.get_extent()) == [-0.5, 3999.5, 3999.5, -0.5]
    plt.close(plot._figure)  # pylint: disable=protected-access


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_display_range_is_the_cut_of_the_valid_nonzero_pixels(dtype):
    """0.5 - 99.5 % of the finite, non-zero pixels not invalid, whatever the way it is computed."""
    rng = np.random.default_rng(3)
    img = _mock_image()
    img.array = rng.integers(0, 1000, (64, 64)).astype(dtype)
    invalid = rng.random((64, 64)) < 0.2
    valid = img.array[(img.array != 0) & ~invalid]

    assert display_range(img, invalid) == (np.percentile(valid, 0.5), np.percentile(valid, 99.5))
    assert display_range(img) == tuple(np.percentile(img.array[img.array != 0], [0.5, 99.5]))


def test_display_range_without_valid_pixels_is_the_min_max():
    img = _mock_image()
    img.array = np.zeros((8, 8), dtype=np.uint8)
    img.array[0, 0] = 9

    assert display_range(img, img.array != 0) == (0, 9)
