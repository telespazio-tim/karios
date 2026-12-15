#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the circular error plot: axes limits, density colors, CE levels."""

from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib import pyplot as plt

from karios.accuracy_analysis.accuracy_statistics import GeometricStat
from karios.core.configuration import CEPlotConfiguration
from karios.core.image import GdalRasterImage
from karios.report.circular_error_plot import CircularErrorPlot


def _scatter_limits(**conf_kwargs):
    rng = np.random.default_rng(0)
    stats = Mock(spec=GeometricStat)
    stats.v_x_th = rng.normal(0, 1, 200)
    stats.v_y_th = rng.normal(0, 1, 200)
    stats.compute_ce.return_value = {90.0: 1.5, 95.0: 1.8}

    conf = CEPlotConfiguration(fig_size=4, ce_scatter_colormap="jet", **conf_kwargs)
    plot = CircularErrorPlot(
        conf, Mock(spec=GdalRasterImage), Mock(spec=GdalRasterImage), stats, None, None
    )
    axes = plot._figure.add_subplot()  # pylint: disable=protected-access
    plot._ce_scatter(axes)  # pylint: disable=protected-access
    limits = axes.get_xlim(), axes.get_ylim()
    plt.close(plot._figure)  # pylint: disable=protected-access
    return limits, max(np.abs(stats.v_x_th).max(), np.abs(stats.v_y_th).max())


def test_default_axes_limits_are_symmetric_on_data():
    (xlim, ylim), data_limit = _scatter_limits()
    assert xlim == pytest.approx((-data_limit, data_limit))
    assert ylim == pytest.approx((-data_limit, data_limit))


def test_configured_axes_limit_is_centered():
    (xlim, ylim), _ = _scatter_limits(ce_scatter_limit=2.0)
    assert xlim == (-2.0, 2.0)
    assert ylim == (-2.0, 2.0)


def test_every_key_point_gets_a_non_negative_density_color():
    """Every key point is drawn, with a color that is a key point count.

    A dense core with sparse outliers: out of the grid cell centers the
    interpolation gives NaN (undrawn key point), and near sparse cells the
    spline undershoots below 0.
    """
    rng = np.random.default_rng(0)
    stats = Mock(spec=GeometricStat)
    stats.v_x_th = np.concatenate([rng.normal(0, 0.3, 2000), rng.uniform(-6, 6, 20)])
    stats.v_y_th = np.concatenate([rng.normal(0, 0.3, 2000), rng.uniform(-6, 6, 20)])
    stats.compute_ce.return_value = {90.0: 0.5, 95.0: 0.6}

    conf = CEPlotConfiguration(fig_size=4, ce_scatter_colormap="jet")
    plot = CircularErrorPlot(
        conf, Mock(spec=GdalRasterImage), Mock(spec=GdalRasterImage), stats, None, None
    )
    axes = plot._figure.add_subplot()  # pylint: disable=protected-access
    scatter = plot._ce_scatter(axes)  # pylint: disable=protected-access
    plt.close(plot._figure)  # pylint: disable=protected-access
    colors = np.ma.filled(scatter.get_array(), np.nan)
    assert np.isfinite(colors).all()
    assert (colors >= 0).all()


def _ce_plot(ce):
    rng = np.random.default_rng(0)
    stats = Mock(spec=GeometricStat)
    stats.v_x_th = rng.normal(0, 1, 500)
    stats.v_y_th = rng.normal(0, 1, 500)
    stats.compute_ce.return_value = ce
    conf = CEPlotConfiguration(fig_size=4, ce_scatter_colormap="jet")
    return CircularErrorPlot(
        conf, Mock(spec=GdalRasterImage), Mock(spec=GdalRasterImage), stats, None, None
    )


@pytest.mark.parametrize(
    "ce",
    [
        {90.0: 1.5},
        {90.0: 1.5, 95.0: 1.8},
        {90.0: 1.5, 95.0: 1.8, 99.7: 2.9},
    ],
)
def test_scatter_draws_a_labelled_circle_per_ce_level(ce):
    plot = _ce_plot(ce)
    axes = plot._figure.add_subplot()  # pylint: disable=protected-access
    plot._ce_scatter(axes)  # pylint: disable=protected-access
    plt.close(plot._figure)  # pylint: disable=protected-access

    circles = axes.get_lines()
    assert len(circles) == len(ce)
    for circle, radius in zip(circles, ce.values()):
        x, y = circle.get_data()
        assert np.hypot(x, y) == pytest.approx(radius)
    labels = [text.get_text() for text in axes.get_legend().get_texts()]
    assert labels == [f"CE{level:g} : {radius:.2f} px" for level, radius in ce.items()]
    assert axes.get_title() == "Circular Error Plot @ " + ", ".join(f"CE{level:g}" for level in ce)


def test_radial_error_plot_marks_each_ce_level():
    ce = {90.0: 1.5, 95.0: 1.8, 99.7: 2.9}
    plot = _ce_plot(ce)
    axes = plot._figure.add_subplot()  # pylint: disable=protected-access
    plot._radial_error_plot(axes)  # pylint: disable=protected-access
    plt.close(plot._figure)  # pylint: disable=protected-access

    # the radial error curve, then a marker per level at (level, CE)
    markers = axes.get_lines()[1:]
    assert [tuple(np.ravel(line.get_data())) for line in markers] == list(ce.items())
    assert len({line.get_marker() for line in markers}) == len(ce)
    assert len({line.get_color() for line in markers}) == len(ce)
    labels = [text.get_text() for text in axes.get_legend().get_texts()]
    assert labels[1:] == ["ce 90 : 1.50 px", "ce 95 : 1.80 px", "ce 99.7 : 2.90 px"]


def test_each_ce_level_has_the_same_color_on_both_plots():
    plot = _ce_plot({90.0: 1.5, 95.0: 1.8, 99.7: 2.9})
    scatter_axes = plot._figure.add_subplot(1, 2, 1)  # pylint: disable=protected-access
    radial_axes = plot._figure.add_subplot(1, 2, 2)  # pylint: disable=protected-access
    plot._ce_scatter(scatter_axes)  # pylint: disable=protected-access
    plot._radial_error_plot(radial_axes)  # pylint: disable=protected-access
    plt.close(plot._figure)  # pylint: disable=protected-access

    circles = [line.get_color() for line in scatter_axes.get_lines()]
    curve, *markers = radial_axes.get_lines()
    assert circles == [line.get_color() for line in markers]
    assert curve.get_color() not in circles


def test_text_box_lists_each_ce_level():
    plot = _ce_plot({90.0: 1.5, 95.0: 1.8, 99.7: 2.9})
    stats = plot._stats  # pylint: disable=protected-access
    for name in ("mean_x", "mean_y", "std_x", "std_y", "min_x", "max_x", "min_y", "max_y"):
        setattr(stats, name, 0.5)
    stats.sample_pixel = 500
    stats.confidence = 0.4
    stats.zncc_threshold = None
    stats.percentage_of_pixel = 50.0
    plot._mon_img.get_epsg.return_value = None  # pylint: disable=protected-access
    axes = plot._figure.add_subplot()  # pylint: disable=protected-access
    plot._text_box(axes)  # pylint: disable=protected-access
    plt.close(plot._figure)  # pylint: disable=protected-access

    text = axes.texts[0].get_text()
    assert "CE @90 percentile : 1.50 px" in text
    assert "CE @95 percentile : 1.80 px" in text
    assert "CE @99.7 percentile : 2.90 px" in text
